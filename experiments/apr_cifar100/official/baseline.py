"""Continue each APR-only run from the shared T1 checkpoint through T10."""

import json
import time

import torch
from libs.datasets.build import build_dataset
from libs.nets.build_net import build_net
from libs.utils.logger import build_logger
from libs.utils.misc import seed_everything

from . import reproduce
from .steps import ScheduledAPR


def run(args, seed, logger):
    out = args.root / "apr" / f"seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    checkpoint = args.root / "initial" / f"seed{seed}.pt"
    initial = reproduce.read_info(checkpoint)
    if initial["task"] != 1 or initial["features"] != 512 or initial["seed"] != seed:
        raise ValueError("invalid initial APR checkpoint")
    cfg = reproduce.config()
    dataset = build_dataset(cfg, logger=logger, clsseed=1993 + seed)
    seed_everything(seed)
    model = ScheduledAPR(cfg, build_net(cfg), dataset, logger, None, "cuda")
    model.capture = not args.eager
    identity = {"mode": "apr", "init": initial["sha256"], "capture": model.capture}
    for task in range(2, 11):
        candidate = out / f"T{task:02}.pt"
        if not candidate.with_suffix(".json").exists():
            break
        reproduce.read_info(candidate)
        checkpoint = candidate
    state = reproduce.load_state(model, checkpoint, seed)
    completed = state["task"]
    if completed == 1:
        tasks = [{"task": 1, "seconds": initial["seconds"], "updates": 15800}]
    else:
        if state["extra"]["identity"] != identity:
            raise ValueError("initial checkpoint or execution mode changed on resume")
        tasks = state["extra"]["tasks"]

    def report(hits):
        record = {
            **identity,
            "seed": seed,
            "clsseed": seed + 1993,
            "order": dataset.class_order,
            "hits": hits,
            "tasks": tasks,
        }
        reproduce.write_atomic(out / "metrics.json", json.dumps(record, allow_nan=False) + "\n")

    report(state["hits"])
    del state
    for task in range(completed + 1, args.stop + 1):
        reproduce.check_space(out)
        start = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        model._run_task(task - 1, 10)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        tasks.append(
            {
                "task": task,
                "seconds": elapsed,
                "updates": model.updates,
                "peak_bytes": torch.cuda.max_memory_allocated(),
                "losses": model.history,
            }
        )
        saved = reproduce.save_state(
            model,
            out / f"T{task:02}.pt",
            seed,
            task,
            elapsed,
            extra={"identity": identity, "tasks": tasks},
        )
        report(saved["hits"])


if __name__ == "__main__":
    parser = reproduce.args_parser()
    parser.add_argument("--stop", type=int, choices=range(2, 11), default=10)
    parser.add_argument("--eager", action="store_true", help="disable CUDA graph capture")
    args = parser.parse_args()
    reproduce.check_repo()
    log = build_logger("apr", str(args.root / "apr.log"))
    for seed in args.seeds:
        run(args, seed, log)
