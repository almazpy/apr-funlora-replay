"""Audit the two transfer experiments without mixing them with the original seeds."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from .fun_audit import audit, samples
from .fun_classifier import cache_protocol, load_pool
from .summarize import check, write_csv

APR_COMMIT = "32053f6b56c36b5b3588b5bab0ce12c2638a55f5"


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def counts(rows, tasks):
    group_size = 10000 // tasks
    check(len(rows) == tasks, "all incremental evaluations required")
    for t, row in enumerate(rows, 1):
        check(
            len(row) == t and all(type(x) is int and 0 <= x <= group_size for x in row),
            "invalid counts",
        )
    return sum(rows[-1])


def check_snapshot(path, run, task):
    record = read(path.with_suffix(".json"))
    check(digest(path) == record["sha256"], "trained snapshot")
    check(
        record["task"] == task and record["commit"] == run["commit"] == APR_COMMIT,
        "snapshot source",
    )
    check(
        all(record[k] == run[k] for k in ("seed", "order", "dataset", "backbone")),
        "snapshot identity",
    )
    check(record["hits"] == {k: v[:task] for k, v in run["hits"].items()}, "snapshot counts")


def check_fresh(run, tasks):
    metrics = run["metrics"]
    hits = run["hits"]
    check(metrics["n"] == 10000 and sum(hits) == metrics["correct"], "fresh count")
    check(
        len(hits) == tasks and [round(p * (100 / tasks)) for p in metrics["by_task"]] == hits,
        "fresh task counts",
    )
    check(
        [(e["epoch"], e["updates"]) for e in run["history"]]
        == [(e, e * 5000) for e in range(1, 31)],
        "fresh history",
    )


def collect(root, pool):
    augmented = read(root / "apr_rk4/metrics.json")
    dataset = augmented["dataset"]
    backbone = augmented["backbone"]
    seed = augmented["seed"]
    check(
        (dataset, backbone)
        in {
            ("tinyimagenet", "resnet18"),
            ("cifar100", "vit"),
            ("cifar10", "resnet18"),
            ("cifar100", "resnet34"),
        },
        "transfer setup",
    )
    classes, width = {"cifar10": (10, 2), "cifar100": (100, 10), "tinyimagenet": (200, 20)}[dataset]
    tiny = dataset == "tinyimagenet"
    total = 100000 if tiny else 50000
    tasks = classes // width
    order = np.random.RandomState(seed + 1993).permutation(classes).tolist()
    initial = digest(root / "initial.pt")
    check(digest(pool / "metadata.json") == augmented["pool"], "APR generator metadata")
    cfg, training = audit(pool.parent, seed)
    sample_rows = list(samples(pool.parent, cfg, "rk4"))
    for sample in sample_rows:
        sample["source_class"] = sample.pop("cifar_class")
    meta = read(pool / "metadata.json")
    check(pool.name == "rk4" and meta["order"] == order, "wrong cache")
    count = 500000 // classes
    images, pixels = load_pool(
        pool,
        count,
        "cpu",
        classes=classes,
        image_size=64 if tiny else 32,
        checksums=[r["sha256"] for r in sample_rows],
    )
    del images
    rows = []
    rng = []
    train_examples = total // tasks
    first = math.ceil(train_examples / 64) * 200
    later = math.ceil(train_examples / (64 if tiny else 32)) * 100
    info = {"dataset": dataset, "backbone": backbone, "seed": seed, "tasks": tasks}

    def record(arm, head, hits, updates):
        check(
            len(hits) == tasks and all(type(h) is int and 0 <= h <= 10000 // tasks for h in hits),
            "counts",
        )
        rows.append(
            {
                **info,
                "arm": arm,
                "head": head,
                "updates": updates,
                "correct": sum(hits),
                "top1_pct": sum(hits) / 100,
                **{f"hits_t{i}": h for i, h in enumerate(hits, 1)},
            }
        )

    for arm, run in (("apr", read(root / "apr/metrics.json")), ("apr_rk4", augmented)):
        check(
            (run["seed"], run["order"], run["dataset"], run["backbone"], run["arm"], run["init"])
            == (seed, order, dataset, backbone, arm, initial),
            "unpaired run",
        )
        check(len(run["tasks"]) == tasks and run["tasks"][0]["updates"] == first, "initial task")
        check_snapshot(root / "initial.pt", run, 1)
        for t, r in enumerate(run["tasks"][1:], 2):
            expected = train_examples * 100 if arm == "apr_rk4" else 0
            check(
                (r["task"], r["real"], r["generated"], r["pseudo"], r["updates"])
                == (t, train_examples * 100, expected, later * 64, later),
                "incremental budget",
            )
            if arm == "apr_rk4":
                rng.append({"task": t, "cpu": r["rng_match"]["cpu"], "gpu": r["rng_match"]["gpu"]})
            check_snapshot(root / arm / f"T{t:02}.pt", run, t)
        for h in ("Linear", "Mahalanobis", "NCM"):
            hits = run["hits"][h]
            counts(hits, tasks)
            check(hits[0] == augmented["hits"][h][0], "different initial score")
            record(arm, h, hits[-1], first + (tasks - 1) * later)
    fresh = read(root / "resample/result.json")
    expected = cache_protocol(meta, seed, order, 1, dataset, backbone)
    check(all(fresh["config"][k] == v for k, v in expected.items()), "fresh protocol")
    check(fresh["config"]["sha256_uint8"] == pixels, "different fresh images")
    check(
        (fresh["updates"], fresh["real_train_examples"], fresh["synthetic_train_examples"])
        == (150000, 0, 15000000),
        "fresh schedule",
    )
    check_fresh(fresh, tasks)
    record("resample", "Linear", fresh["hits"], fresh["updates"])
    joint_path = root / "joint" / f"seed{seed}.json"
    joint = read(joint_path)
    check(digest(joint_path.with_suffix(".pt")) == joint["sha256"], "joint snapshot")
    check(
        (joint["seed"], joint["order"], joint["dataset"], joint["backbone"], joint["updates"])
        == (seed, order, dataset, backbone, math.ceil(total / 64) * 200),
        "offline protocol",
    )
    check(
        (joint["commit"], joint["epochs"], joint["batch_size"], joint["train"], joint["test"])
        == (APR_COMMIT, 200, 64, total, 10000),
        "joint setup",
    )
    check(
        len(joint["hits"]) == classes
        and sum(joint["hits"]) == joint["correct"]
        and all(type(n) is int and 0 <= n <= 10000 // classes for n in joint["hits"]),
        "joint count",
    )
    record(
        "joint",
        "Linear",
        [sum(joint["hits"][i : i + width]) for i in range(0, classes, width)],
        joint["updates"],
    )
    return {"scores": rows, "generator": training, "samples": sample_rows, "rng": rng}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "pool", "out"):
        parser.add_argument("--" + k, type=Path, required=True)
    args = parser.parse_args()
    results = collect(args.source, args.pool)
    args.out.mkdir(exist_ok=True, parents=True)
    for name, rows in results.items():
        write_csv(args.out / f"{name}.csv", rows)
    for row in results["scores"]:
        print(row["arm"], row["head"], row["top1_pct"])


if __name__ == "__main__":
    main()
