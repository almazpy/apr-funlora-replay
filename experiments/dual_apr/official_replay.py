"""Add class-balanced synthetic cross entropy to the paired APR baseline.

Use the shared first task and refer to the APR-only task checkpoints for RNG diagnostics.
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import torch
from torch.nn import functional as F

from .classifier import augment, grouped
from .fun_official import COMMIT as FUN_COMMIT


class Replay:
    """Use class-balanced replay and a private RNG for all its draws."""

    def __init__(self, x, y, seed, means, stds):
        self.x, self.y = x, y
        self.groups = grouped(y, 0)
        self.rng = torch.Generator(device=x.device).manual_seed(seed)
        self.tiny = x.shape[-1] == 64 and x.dtype == torch.uint8
        self.mean = torch.tensor(means, device=x.device, dtype=torch.float32)[None, :, None, None]
        self.std = torch.tensor(stds, device=x.device, dtype=torch.float32)[None, :, None, None]
        self.draws = 0

    def draw(self, n):
        classes, per_class = self.groups.shape
        ranks = torch.randperm(classes, device=self.x.device, generator=self.rng)
        ranks = ranks.repeat(math.ceil(n / classes))[:n]
        columns = torch.randint(per_class, (n,), device=self.x.device, generator=self.rng)
        ids = self.groups[ranks, columns]
        if self.tiny:
            images = augment(
                self.x[ids].float().div_(255), self.rng, padding="constant", crop_size=32
            )
        else:
            images = augment(self.x[ids], self.rng)
        self.draws += n
        return (images - self.mean) / self.std, self.y[ids]


def losses(logits, teacher, real_y, replay_y, kd_loss):
    """Preserve APR's real-only CE and real+pseudo KD. Synthetic labels use all classes."""
    k = teacher.size(1)
    ce = F.cross_entropy(logits[: len(real_y), k:].contiguous(), real_y - k)
    kd = 10 * kd_loss(logits[: len(teacher), :k], teacher)
    replay_ce = F.cross_entropy(logits[len(teacher) :], replay_y)
    return ce, kd, replay_ce


def step_type(steps):
    # Reuse the baseline's gradient buffer management, graph capture and 4-step attack.
    class ReplayStep(steps.Step):
        def core(self, real, y, px, py, noise, generated, labels):
            goal = self.mu[py] + noise * self.radius
            if getattr(self, "loops", 4) == 4:
                pseudo, dist = steps.four_steps(self.old, px, goal)
            else:
                pseudo, dist = steps.perturb(self.old, px, goal, self.loops)
            current = torch.cat((real, pseudo))
            with torch.no_grad():
                teacher = self.old(current)["logits"]
            logits = self.net(torch.cat((current, generated)))["logits"]
            terms = losses(logits, teacher, y, labels, self.model._kd_loss)
            sum(terms).backward()
            return torch.stack([t.detach() for t in terms] + [dist]), pseudo

    return ReplayStep


def learner_type(steps):
    class ReplayAPR(steps.ScheduledAPR):
        step_class = step_type(steps)

        def extra_batch(self, size):
            return self.replay.draw(size)

        def _train_task(self, *args, **kwargs):
            super()._train_task(*args, **kwargs)
            if self.replay.draws != self.train_examples * 100:
                raise ValueError("unmatched synthetic example count")

    return ReplayAPR


def validate_inputs(reference, init, generator, seed):
    if (
        reference["mode"] != "apr"
        or reference["init"] != init["sha256"]
        or init["task"] != 1
        or reference["seed"] != seed
        or init["seed"] != seed
        or reference["clsseed"] != seed + 1993
        or init["order"] != reference["order"]
        or [t["updates"] for t in reference["tasks"]] != [15800] + [15700] * 9
    ):
        raise ValueError("expected complete and matched APR reference")
    count = generator["per_class"]
    if (
        generator["commit"] != FUN_COMMIT
        or generator["seed"] != seed
        or generator["order"] != init["order"]
        or (generator["solver"], count) not in (("dopri5", 500), ("rk4", 5000))
        or len(generator["classes"]) != 100
        or any(
            r["label"] != i or r["task"] != 1 + i // 10 for i, r in enumerate(generator["classes"])
        )
    ):
        raise ValueError("unmatched official FunLoRA cache")


def official_pool(folder, meta, task, device="cuda", *, width=10):
    # These class caches were sampled at acquisition and never updated. Only
    # load classes available now; labels are in order of arrival.
    n = meta["per_class"]
    tiny = meta.get("dataset") == "tinyimagenet"
    size = 64 if tiny else 32
    images = torch.empty(
        (task * width, n, 3, size, size),
        device=device,
        dtype=torch.uint8 if tiny else torch.float32,
    )
    for i, block in enumerate(images):
        path = folder / f"class_{i:03d}.pt"
        if hashlib.sha256(path.read_bytes()).hexdigest() != meta["classes"][i]["sha256"]:
            raise ValueError(f"cache checksum mismatch: {path}")
        x = torch.load(path, map_location="cpu", weights_only=True)
        if x.dtype != torch.uint8 or x.shape != block.shape:
            raise ValueError("expected official uint8 cache")
        block.copy_(x)
    flat = images.flatten(0, 1)
    if not tiny:
        flat.div_(255)
    return flat, torch.arange(task * width, device=device).repeat_interleave(n)


def run(args, runner, steps):
    from libs.datasets.build import build_dataset
    from libs.nets.build_net import build_net
    from libs.utils.logger import build_logger
    from libs.utils.misc import seed_everything
    from omegaconf import OmegaConf

    seed = args.seed
    ref_dir = args.reference / "apr" / f"seed{seed}"
    ref = json.loads((ref_dir / "metrics.json").read_text())
    initial = args.reference / "initial" / f"seed{seed}.pt"
    init = runner.read_info(initial)
    generator = args.samples / "metadata.json"
    meta = json.loads(generator.read_text())
    validate_inputs(ref, init, meta, seed)
    count = meta["per_class"]
    cfg = runner.config()
    if (
        init["config"] != OmegaConf.to_container(cfg, resolve=True)
        or init["commit"] != runner.COMMIT
    ):
        raise ValueError("reference used a different APR version or configuration")
    for t in range(2, args.stop + 1):
        files = [ref_dir / f"T{t:02}.pt"]
        files.extend(args.samples / f"class_{c:03d}.pt" for c in range(10 * t))
        for path in files:
            if not path.is_file():
                raise FileNotFoundError(path)
    if args.check:
        print("Verified initial checkpoint digest, generator metadata and reference protocol")
        return

    runner.check_repo()
    dest = args.out / f"seed{seed}"
    if dest.resolve() == ref_dir.resolve():
        raise ValueError("use a separate directory for replay results")
    dest.mkdir(exist_ok=True, parents=True)
    log = build_logger("official_replay", str(dest / "train.log"))
    data = build_dataset(cfg, logger=log, clsseed=seed + 1993)
    seed_everything(seed)
    model = learner_type(steps)(cfg, build_net(cfg), data, log, None, "cuda")
    model.idle = args.idle_ms / 1000
    model.capture = not args.eager
    identity = {
        "arm": "frozen_apr_official",
        "generator": meta["solver"],
        "per_class": count,
        "seed": seed,
        "init": init["sha256"],
        "generator_sha256": runner.digest(generator),
        "order": init["order"],
        "apr_commit": runner.COMMIT,
        "replay_ce": 1,
        "replay_per_real": 1,
    }
    tasks = [{"task": 1, "updates": 15800, "seconds": init["seconds"], "replay_examples": 0}]
    previous = initial
    for t in range(2, 11):
        candidate = dest / f"T{t:02}.pt"
        if not candidate.with_suffix(".json").exists():
            break
        runner.read_info(candidate)
        previous = candidate
    state = runner.load_state(model, previous, seed)
    completed = state["task"]
    if completed > 1:
        if state["extra"]["identity"] != identity:
            raise ValueError("reference or generator changed on resume")
        tasks = state["extra"]["tasks"]

    def write_metrics(hits):
        report = dict(
            **identity,
            tasks=tasks,
            hits=hits,
            reference_hits={k: ref["hits"][k] for k in hits},
            loss_columns=["ce", "kd", "replay_ce", "apr_distance_sum"],
        )
        runner.write_atomic(dest / "metrics.json", json.dumps(report, allow_nan=False) + "\n")

    write_metrics(state["hits"])
    del state
    for t in range(completed + 1, args.stop + 1):
        runner.check_space(dest)
        start = time.monotonic()
        torch.cuda.reset_peak_memory_stats()
        x, y = official_pool(args.samples, meta, t)
        if x.shape != (count * 10 * t, 3, 32, 32) or not (x.min() >= 0 and x.max() <= 1):
            raise ValueError("invalid frozen replay images")
        replay_seed = seed + 1000 * (t - 1) + 1
        model.replay = Replay(x, y, replay_seed, data.means, data.stds)
        del x, y
        model._run_task(t - 1, 10)
        torch.cuda.synchronize()
        elapsed = time.monotonic() - start
        # A changed replay loss can change ADC's accepted samples. Record any
        # RNG divergence instead of forcing the model back onto the reference.
        base = torch.load(ref_dir / f"T{t:02}.pt", map_location="cpu", mmap=True, weights_only=True)
        current = runner.rng()
        matched = {k: torch.equal(current[k], base["rng"][k]) for k in ("cpu", "gpu")}
        del base
        tasks.append(
            {
                "task": t,
                "completed_utc": datetime.now(UTC).isoformat(),
                "seconds": elapsed,
                "idle_ms": args.idle_ms,
                "capture": model.capture,
                "updates": model.updates,
                "replay_examples": model.replay.draws,
                "replay_seed": replay_seed,
                "real_examples": 500000,
                "pseudo_examples": 64 * model.updates,
                "rng_match": matched,
                "peak_bytes": torch.cuda.max_memory_allocated(),
                "losses": model.history,
            }
        )
        del model.replay
        saved = runner.save_state(
            model,
            dest / f"T{t:02}.pt",
            seed,
            t,
            elapsed,
            extra={"identity": identity, "tasks": tasks},
        )
        write_metrics(saved["hits"])
        print(
            "RESULT",
            seed,
            t,
            "APR",
            sum(ref["hits"]["Mahalanobis"][t - 1]) / (t * 10),
            "APR+frozen",
            sum(saved["hits"]["Mahalanobis"][-1]) / (t * 10),
            "rng_match",
            matched,
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("official", "reference", "samples", "out"):
        parser.add_argument(
            "--" + name, type=lambda s: Path(s).expanduser().resolve(), required=True
        )
    parser.add_argument("--eager", action="store_true", help="disable CUDA graph capture")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--idle-ms", type=float, default=5)
    parser.add_argument("--stop", type=int, choices=range(2, 11), default=10)
    parser.add_argument("--check", action="store_true", help="check prerequisites without training")
    args = parser.parse_args()
    if not __debug__ or not 0 <= args.idle_ms < math.inf:
        parser.error("enable Python assertions and specify a finite nonnegative idle time")
    os.chdir(args.official)
    sys.path.insert(0, str(args.official))
    from experiments.apr_cifar100.official import reproduce, steps

    run(args, reproduce, steps)


if __name__ == "__main__":
    main()
