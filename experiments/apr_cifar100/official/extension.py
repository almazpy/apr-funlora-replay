"""Paired transfer tests, independent of the original three-seed study.

Run inside the unmodified APR checkout. Only the T1 model is shared between
training conditions. Subsequent baseline checkpoints are used for RNG audits.
"""

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
from libs.learners.apr import APR
from libs.utils.logger import build_logger

from experiments.dual_apr.fun_official import COMMIT as FUN_COMMIT
from experiments.dual_apr.official_replay import Replay, learner_type, official_pool

from . import reproduce as runner
from . import steps
from .extension_models import make_dataset, make_net
from .joint import train_joint
from .transfer_config import learner, options


def inspect_pool(path, order, seed, width):
    meta = json.loads((path / "metadata.json").read_text())
    total = len(order)
    expected = 500000 // total
    if (
        meta.get("dataset", "cifar100"),
        meta["order"],
        meta["solver"],
        meta["seed"],
        meta["commit"],
        meta["per_class"],
    ) != (
        {10: "cifar10", 100: "cifar100", 200: "tinyimagenet"}[total],
        order,
        "rk4",
        seed,
        FUN_COMMIT,
        expected,
    ):
        raise ValueError("wrong sampling protocol")
    if len(meta["classes"]) != total or any(
        (r["label"], r["task"]) != (i, 1 + i // width) for i, r in enumerate(meta["classes"])
    ):
        raise ValueError("pool not in acquisition order")
    return meta


def run(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    logger = build_logger("CL", str(out / f"{args.arm}.log"))
    identity = {
        "seed": args.seed,
        "backbone": args.backbone,
        "dataset": args.dataset,
        "commit": runner.COMMIT,
    }
    cfg, width, tasks, total = options(args.dataset, args.backbone)
    order = np.random.RandomState(1993 + args.seed).permutation(width * tasks).tolist()
    train_examples = total // tasks
    group = 10000 // tasks
    if args.arm == "joint":
        dest = out / "joint"
        dest.mkdir(exist_ok=True)
        path = dest / f"seed{args.seed}.json"
        if not path.exists():
            train_joint(
                args.seed,
                dest,
                logger,
                dataset=args.dataset,
                backbone=args.backbone,
                data_root=args.data,
            )
        result = runner.read_info(path.with_suffix(".pt"))
        if result["order"] != order or any(result[k] != v for k, v in identity.items()):
            raise ValueError("inconsistent joint result")
        return
    identity.update(arm=args.arm)
    data = make_dataset(cfg, logger, args.seed, args.dataset, args.data)
    if data.class_order != order:
        raise ValueError("wrong class permutation")
    net = make_net(cfg, args.backbone, args.seed)
    initial = out / "initial.pt"
    is_replay = args.arm == "apr_rk4"
    if not initial.with_suffix(".json").exists():
        if is_replay:
            raise FileNotFoundError("Run the matched APR control first")
        started = time.monotonic()
        model = learner(APR, args.backbone)(cfg, net, data, logger, None, "cuda")
        model._run_task(0, width)
        torch.cuda.synchronize()
        runner.save_state(
            model,
            initial,
            args.seed,
            1,
            time.monotonic() - started,
            group_size=group,
            extra={"backbone": args.backbone, "dataset": args.dataset},
        )
        del model
        net = make_net(cfg, args.backbone, args.seed)
    info = runner.read_info(initial)
    identity.update(init=info["sha256"], idle_ms=args.idle_ms)
    if is_replay:
        meta = inspect_pool(args.pool, order, args.seed, width)
        identity["pool"] = runner.digest(args.pool / "metadata.json")
        baseline = json.loads((out / "apr" / "metrics.json").read_text())
        if baseline["init"] != identity["init"] or len(baseline["tasks"]) != tasks:
            raise ValueError("missing paired APR control")
    dest = out / args.arm
    dest.mkdir(exist_ok=True)
    cls = learner_type(steps) if is_replay else steps.ScheduledAPR
    model = learner(cls, args.backbone)(cfg, net, data, logger, None, "cuda")
    model.capture = False
    model.idle = args.idle_ms / 1000
    model.train_examples = train_examples
    path = initial
    for t in range(2, tasks + 1):
        candidate = dest / f"T{t:02d}.pt"
        if not candidate.with_suffix(".json").exists():
            break
        runner.read_info(candidate)
        path = candidate
    state = runner.load_state(model, path, args.seed, width=width, group_size=group)
    completed = state["task"]
    if completed == 1:
        if state["extra"] != {"backbone": args.backbone, "dataset": args.dataset}:
            raise ValueError("unmatched initial task")
        history = [
            {
                "task": 1,
                "updates": math.ceil(train_examples / 64) * 200,
                "real": train_examples * 200,
                "generated": 0,
                "pseudo": 0,
                "seconds": state["seconds"],
            }
        ]
    else:
        if state["extra"]["identity"] != identity:
            raise ValueError("experiment changed on resume")
        history = state["extra"]["tasks"]

    def publish(hits):
        payload = dict(**identity, order=order, tasks=history, hits=hits)
        runner.write_atomic(dest / "metrics.json", json.dumps(payload, allow_nan=False) + "\n")

    publish(state["hits"])
    del state
    for t in range(completed + 1, tasks + 1):
        runner.check_space(dest)
        start = time.monotonic()
        if is_replay:
            x, y = official_pool(args.pool, meta, t, width=width)
            model.replay = Replay(x, y, args.seed + 1000 * (t - 1) + 1, data.means, data.stds)
            del x, y
        model._run_task(t - 1, width)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        matched = None
        draws = 0
        if is_replay:
            ref = out / "apr" / f"T{t:02d}.pt"
            runner.read_info(ref)
            base = torch.load(ref, map_location="cpu", mmap=True, weights_only=True)
            now = runner.rng()
            matched = {k: torch.equal(now[k], base["rng"][k]) for k in ("cpu", "gpu")}
            draws = model.replay.draws
            del base, model.replay
        history.append(
            {
                "task": t,
                "updates": model.updates,
                "real": train_examples * 100,
                "generated": draws,
                "pseudo": model.updates * 64,
                "seconds": elapsed,
                "rng_match": matched,
                "losses": model.history,
            }
        )
        saved = runner.save_state(
            model,
            dest / f"T{t:02d}.pt",
            args.seed,
            t,
            elapsed,
            extra={"identity": identity, "tasks": history},
            group_size=group,
        )
        publish(saved["hits"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["cifar10", "cifar100", "tinyimagenet"])
    parser.add_argument("--backbone", required=True, choices=["resnet18", "resnet34", "vit"])
    parser.add_argument("--arm", required=True, choices=["apr", "apr_rk4", "joint"])
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--pool", type=Path)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--idle-ms", type=float, default=6)
    args = parser.parse_args()
    if args.arm == "apr_rk4" and not args.pool:
        parser.error("--pool required for replay")
    if (args.dataset, args.backbone) not in {
        ("tinyimagenet", "resnet18"),
        ("cifar100", "vit"),
        ("cifar10", "resnet18"),
        ("cifar100", "resnet34"),
    }:
        parser.error("unsupported transfer pair")
    runner.check_repo()
    run(args)


if __name__ == "__main__":
    main()
