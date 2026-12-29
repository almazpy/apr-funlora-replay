"""Check the offline control against the same class permutations and export counts."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
COMMIT = "32053f6b56c36b5b3588b5bab0ce12c2638a55f5"
SEEDS = (0, 1000, 2000)


def read(path):
    with path.open(newline="", encoding="utf8") as stream:
        return list(csv.DictReader(stream))


def summarize(run, order, scores):
    seed = run["seed"]
    if (
        seed not in SEEDS
        or run["class_seed"] != seed + 1993
        or run["order"] != order
        or sorted(order) != list(range(100))
    ):
        raise ValueError("unmatched seed or class order")
    if run["commit"] != COMMIT or run["head"] != "Linear":
        raise ValueError("unexpected APR source or readout")
    if tuple(run[k] for k in ("train", "test", "epochs", "batch_size", "updates")) != (
        50000,
        10000,
        200,
        64,
        156400,
    ):
        raise ValueError("joint protocol")
    hits = run["hits"]
    if (
        len(hits) != 100
        or any(type(x) is not int or not 0 <= x <= 100 for x in hits)
        or sum(hits) != run["correct"]
    ):
        raise ValueError("joint counts")

    def gap(method, head):
        return (sum(hits) - scores[method, head]) / 100

    return dict(
        seed=seed,
        class_seed=run["class_seed"],
        updates=run["updates"],
        correct=sum(hits),
        final_pct=sum(hits) / 100,
        minus_apr_maha=gap("apr", "Mahalanobis"),
        minus_resample=gap("resample", "Linear"),
        minus_apr_resample_cosine=gap("apr_rk4", "Linear"),
        **{f"hits_t{i + 1}": sum(hits[i * 10 : i * 10 + 10]) for i in range(10)},
        checkpoint_sha256=run["sha256"],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "artifacts/joint")
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    args = parser.parse_args()
    samples = read(args.results / "samples.csv")
    tasks = read(args.results / "tasks.csv")
    out = []
    for s in SEEDS:
        rows = [r for r in samples if int(r["seed"]) == s and r["solver"] == "rk4"]
        order = [int(r["cifar_class"]) for r in sorted(rows, key=lambda r: int(r["label"]))]
        scores = {
            (r["trial"], r["head"]): int(r["correct"])
            for r in tasks
            if int(r["seed"]) == s and r["task"] == "10"
        }
        path = args.source / f"seed{s}.json"
        run = json.loads(path.read_text())
        if (
            run["seed"] != s
            or hashlib.sha256(path.with_suffix(".pt").read_bytes()).hexdigest() != run["sha256"]
        ):
            raise ValueError(f"joint checkpoint mismatch for seed {s}")
        out.append(summarize(run, order, scores))
    with (args.results / "joint.csv").open("w", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(out[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)
    for key in ("final_pct", "minus_apr_maha", "minus_resample", "minus_apr_resample_cosine"):
        values = [row[key] for row in out]
        print(key, values, mean(values), stdev(values))


if __name__ == "__main__":
    main()
