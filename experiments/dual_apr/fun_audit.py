"""Audit acquired FunLoRA weights and the per-class sampling records on CPU."""

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from .fun_official import (
    COEFFICIENTS,
    COMMIT,
    DATASETS,
    PARAMETERS,
    TINY,
    TINY_PRESET,
    pool_size,
)
from .summarize import check, write_csv


def changes(previous, current, task, dataset="cifar100"):
    """Check that only newly acquired rows changed at task boundaries."""
    split = DATASETS[dataset]
    width = split.increment
    stages = split.classes - width + 1
    check(current.keys() == previous.keys(), "state keys")
    totals = {"embedding": 0, "coefficient": 0}
    for name, w in current.items():
        old = previous[name]
        check(w.shape == old.shape and torch.isfinite(w).all(), name)
        if torch.equal(old, w):
            continue
        emb = name == "label_emb.weight"
        start = width * (task - 1) - (0 if emb else width - 1)
        check(w.ndim == 2 and len(w) == (split.classes if emb else stages), f"shared tensor {name}")
        diff = w != old
        check(
            torch.equal(diff.any(dim=1).nonzero().flatten(), torch.arange(start, start + width)),
            f"unexpected rows in {name}",
        )
        totals["embedding" if emb else "coefficient"] += int(diff.sum())
    return totals


def audit(source, seed):
    run = json.loads((source / "train.json").read_text())
    cfg = run["config"]
    dataset = cfg.get("dataset", "cifar100")
    check(dataset in DATASETS, "generator dataset")
    split = DATASETS[dataset]
    width = split.increment
    check(cfg["commit"] == COMMIT and cfg["seed"] == seed, "generator source")
    check(
        cfg["order"] == np.random.RandomState(seed + 1993).permutation(split.classes).tolist(),
        "order",
    )
    check(cfg["parameters"] == PARAMETERS[dataset] and cfg["precision"] == 32, "network size")
    if dataset == TINY:
        check(
            cfg["microbatch"] in (16, 32)
            and cfg["effective_batch"] == 128
            and cfg["image_size"] == 64
            and cfg["preset"] == TINY_PRESET,
            "Tiny ImageNet configuration",
        )
    stages = run["stages"]
    check(
        [s["stage"] for s in stages] == list(range(split.classes - width + 1)), "complete training"
    )
    for i, s in enumerate(stages):
        examples = split.train_per_class * (1 if i else width)
        epochs = (250, 200) if dataset == TINY else (500, 300)
        check(s["updates"] == epochs[int(i > 0)] * math.ceil(examples / 128), "schedule")
        check(s["epochs"] == epochs[int(i > 0)], "epochs")
        check(s["ema_start"] == (100 if i or dataset == TINY else 200), "EMA start")
        check(s["ema_decay"] == (0.995 if i else 0.9995), "EMA decay")
        check(math.isfinite(s["last_loss"]), "training loss")
    previous = None
    rows = []
    for task in range(1, split.classes // width + 1):
        path = source / f"task{task:02d}.pt"
        saved = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        end = width * (task - 1) + 1
        check(saved["config"] == cfg and saved["stages"] == stages[:end], "acquisition")
        current = saved["model"]
        diff = {} if previous is None else changes(previous, current, task, dataset)
        if task > 1:
            check(
                0 < diff["coefficient"] <= width * COEFFICIENTS[dataset]
                and 0 < diff["embedding"] <= width * 512,
                "updates",
            )
        parts = stages[max(0, end - width) : end]
        rows.append(
            {
                "seed": seed,
                "task": task,
                "updates": sum(r["updates"] for r in parts),
                "changed_embedding_values": diff.get("embedding", ""),
                "changed_coefficient_values": diff.get("coefficient", ""),
                "mean_last_loss": sum(r["last_loss"] for r in parts) / len(parts),
            }
        )
        previous = current
    return cfg, rows


def samples(folder, cfg, solver):
    meta = json.loads((folder / solver / "metadata.json").read_text())
    dataset = cfg.get("dataset", "cifar100")
    check(dataset in DATASETS and meta.get("dataset", "cifar100") == dataset, "sampling dataset")
    split = DATASETS[dataset]
    check(all(meta[k] == v for k, v in cfg.items()), "sampling checkpoint")
    check((meta["solver"], meta["atol"], meta["rtol"]) == (solver, 1e-4, 1e-4), "solver")
    if solver == "rk4":
        check(meta["extra_seed"] == cfg["seed"] + 1_000_000 and meta["step_size"] == 0.2, "RK4")
    count, batch = pool_size(dataset, solver)
    if dataset == TINY:
        check(meta["sample_batch"] == batch, "Tiny ImageNet sampling batch")
    check(len(meta["classes"]) == split.classes and meta["per_class"] == count, "complete pool")
    for c, r in enumerate(meta["classes"]):
        check((r["label"], r["task"]) == (c, c // split.increment + 1), "arrival")
        path = folder / solver / f"class_{c:03d}.pt"
        check(hashlib.sha256(path.read_bytes()).hexdigest() == r["sha256"], f"checksum {path}")
        if solver == "rk4":
            check(r["calls"] == (count // batch) * 20, "RK4 evaluations")
        yield {
            "seed": cfg["seed"],
            "solver": solver,
            "task": r["task"],
            "label": c,
            "cifar_class": cfg["order"][c],
            "images": count,
            "calls": r["calls"],
            "sha256": r["sha256"],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("artifacts"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/report"))
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument(
        "--solvers", nargs="*", choices=["dopri5", "rk4"], default=["dopri5", "rk4"]
    )
    args = parser.parse_args()
    training, sampling = [], []
    for seed in args.seeds:
        folder = args.source / f"fun_s{seed}"
        cfg, rows = audit(folder, seed)
        training.extend(rows)
        for solver in args.solvers:
            sampling.extend(samples(folder, cfg, solver))
    args.out.mkdir(exist_ok=True, parents=True)
    write_csv(args.out / "generator.csv", training)
    if sampling:
        write_csv(args.out / "samples.csv", sampling)


if __name__ == "__main__":
    main()
