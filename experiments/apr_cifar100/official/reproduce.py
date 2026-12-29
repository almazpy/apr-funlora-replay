"""Run APR-EFCIL at the authors' CIFAR-100 settings, with resumable task boundaries."""

import argparse
import hashlib
import json
import os
import random
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from libs.datasets.build import build_dataset
from libs.learners.apr import APR
from libs.nets.build_net import build_net
from libs.utils.logger import build_logger
from libs.utils.misc import seed_everything
from omegaconf import OmegaConf

COMMIT = "32053f6b56c36b5b3588b5bab0ce12c2638a55f5"
SEEDS = [0, 1000, 2000]


def check_space(folder):
    # The virtual filesystem can have room even when the backing drive does not.
    paths = [Path(folder)]
    if Path("/mnt/c").is_mount():
        paths.append(Path("/mnt/c"))
    for path in paths:
        free = shutil.disk_usage(path).free
        if free < (1024 + 320) * 2**20:
            raise OSError(
                f"Insufficient checkpoint headroom on {path}: {free / 2**20:.0f} MiB free"
            )


def write_atomic(target, text):
    tmp = target.with_suffix(target.suffix + ".part")
    with tmp.open("w", encoding="utf8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(target)


def config(dataset="cifar100"):
    assert dataset in ("tinyimagenet", "cifar100")
    merged = OmegaConf.merge(
        OmegaConf.load("configs/default.yaml"),
        OmegaConf.load(f"configs/{dataset}/apr.yaml"),
    )
    name = "config_tiny.json" if dataset == "tinyimagenet" else "config.json"
    expected = json.loads(Path(__file__).with_name(name).read_text())
    if OmegaConf.to_container(merged, resolve=True) != expected:
        raise ValueError("APR configuration differs from the recorded experiment")
    return merged


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_info(path):
    meta = json.loads(path.with_suffix(".json").read_text())
    if digest(path) != meta["sha256"] or meta["commit"] != COMMIT:
        raise ValueError(f"checkpoint digest or APR revision mismatch: {path}")
    return meta


def rng():
    key, keys, pos, has_g, cached = np.random.get_state()
    return {
        "py": random.getstate(),
        "np": (key, keys.tolist(), pos, has_g, cached),
        "cpu": torch.random.get_rng_state(),
        "gpu": torch.cuda.get_rng_state(),
    }


def restore_rnd(state):
    random.setstate(state["py"])
    key, keys, pos, has_g, cached = state["np"]
    np.random.set_state((key, np.array(keys, dtype=np.uint32), pos, has_g, cached))
    torch.random.set_rng_state(state["cpu"].cpu())
    torch.cuda.set_rng_state(state["gpu"].cpu())


def load_state(model, file, seed, *, width=10, group_size=1000):
    state = torch.load(file, map_location="cpu", weights_only=True)
    assert (
        state["seed"] == seed
        and state["clsseed"] == seed + 1993
        and state["order"] == model._dataset.class_order
    )
    assert state["config"] == OmegaConf.to_container(model._cfg, resolve=True)
    t = state["task"]
    for i in range(t):
        model._net.update_fc((i + 1) * width, i)
    model._net.load_state_dict(state["encoder"], strict=True)
    model._net.to(model._device).eval()
    model._known_classes = model._cur_total_classes = t * width
    model._prototypes = [
        {k: (v.to(model._device) if torch.is_tensor(v) else v) for k, v in p.items()}
        for p in state["prototypes"]
    ]
    for metric, rows in state["hits"].items():
        for j, row in enumerate(rows):
            model._acc_matrix[metric][j, : j + 1] = np.array(row) / group_size
            model._acc_list[metric][j] = sum(row) / ((j + 1) * group_size)
    restore_rnd(state["rng"])
    return state


def save_state(model, dest, seed, t, seconds, extra=None, *, group_size=1000):
    check_space(dest.parent)
    cfg = model._cfg
    info = {
        "seed": seed,
        "clsseed": seed + 1993,
        "task": t,
        "order": model._dataset.class_order,
        "commit": COMMIT,
        "config": OmegaConf.to_container(cfg, resolve=True),
        "torch": str(torch.__version__),
        "gpu": torch.cuda.get_device_name(),
        "seconds": seconds,
        "features": model._net.net.out_dim,
    }
    if extra:
        identity = extra.get("identity", extra)
        if "dataset" in identity and "backbone" in identity:
            info["dataset"] = identity["dataset"]
            info["backbone"] = identity["backbone"]
    info["hits"] = {}
    for k, m in model._acc_matrix.items():
        info["hits"][k] = [
            np.rint(row[: i + 1] * group_size).astype(int).tolist() for i, row in enumerate(m[:t])
        ]
        assert all(
            abs(sum(r) / ((i + 1) * group_size) - model._acc_list[k][i]) < 1e-6
            for i, r in enumerate(info["hits"][k])
        )
    temp = dest.with_suffix(".tmp")
    torch.save(
        dict(
            **info,
            encoder=model._net.state_dict(),
            prototypes=model._prototypes,
            rng=rng(),
            extra=extra,
        ),
        temp,
    )
    with temp.open("rb") as f:
        os.fsync(f.fileno())
    temp.replace(dest)
    info["sha256"] = digest(dest)
    write_atomic(dest.with_suffix(".json"), json.dumps(info, allow_nan=False))
    print(
        "COMPLETED",
        dest,
        {k: 100 * sum(v[-1]) / (t * group_size) for k, v in info["hits"].items()},
        round(seconds, 1),
        flush=True,
    )
    return info


def initial(args):
    out = args.root / "initial"
    out.mkdir(parents=True, exist_ok=True)
    log = build_logger("CL", str(out / "train.log"))
    for seed in args.seeds:
        path = out / f"seed{seed}.pt"
        if path.exists() and path.with_suffix(".json").exists():
            read_info(path)
            continue
        check_space(out)
        cfg = config()
        data = build_dataset(cfg, logger=log, clsseed=1993 + seed)
        log.info(f"APR official first task, seed {seed}, class seed {seed + 1993}")
        start = time.monotonic()
        seed_everything(seed)
        model = APR(cfg, build_net(cfg), data, log, None, "cuda")
        model._run_task(0, 10)
        torch.cuda.synchronize()
        save_state(model, path, seed, 1, time.monotonic() - start)
        del model, data


def args_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--root", type=Path, default=Path("official_runs"))
    return parser


def check_repo():
    if not __debug__:
        raise RuntimeError("run without Python optimization to enable assertions")
    assert subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() == COMMIT
    subprocess.run(
        ["git", "diff", "--exit-code", "HEAD", "--", "configs", "libs", "tools"],
        check=True,
    )
    assert torch.cuda.is_available()


if __name__ == "__main__":
    args = args_parser().parse_args()
    check_repo()
    initial(args)
