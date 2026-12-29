"""Run the pinned FunLoRA network on the same class order as the APR trials."""

import argparse
import contextlib
import hashlib
import io
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import torch
import yaml

from .classifier import pause, sync
from .data import CIFAR, CIFAR10, TinyImageNet

COMMIT = "bb15792d6445fc971d56a6d9c78153e1f16b2ff2"


TINY = "tinyimagenet"
TINY_PRESET = "imagenet100_blurred_64"
DATASETS = {"cifar100": CIFAR, "cifar10": CIFAR10, TINY: TinyImageNet}
PARAMETERS = {"cifar100": 36710055, "cifar10": 35841679, TINY: 92109031}
COEFFICIENTS = {"cifar100": 10028, "cifar10": 10028, TINY: 13652}
SAMPLE_BATCH = 500


def build(root, seed, device, dataset="cifar100"):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()

    if git("rev-parse", "HEAD") != COMMIT or git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("expected clean, pinned FunLoRA checkout")
    sys.path.insert(0, str(root.resolve()))
    from torchcfm.conditional_flow_matching import ConditionalFlowMatcher
    from torchcfm.models.unet.my_unet_class import MyUNetModelClassWrapper

    conf = root / "___configs"
    split = DATASETS[dataset]
    width = split.increment
    stages = split.classes - width + 1
    tiny = dataset == TINY
    side = split.image_size
    preset = TINY_PRESET if tiny else dataset
    cfg = yaml.safe_load((conf / f"{preset}_incremental.yaml").read_text())
    spec = conf / "dataset" / f"{preset}_incremental_{width}_{width}.yaml"
    ds = cfg["dataset"] = yaml.safe_load(spec.read_text())
    if tiny:
        # Reuse the 64px architecture and optimizer, never ImageNet-100 weights.
        if (ds["name"], ds["num_classes"], ds["kept_classes"]) != (preset, 100, 100):
            raise ValueError("unexpected ImageNet-100 preset")
        ds.update(
            name=dataset,
            num_classes=split.classes,
            kept_classes=split.classes,
            train_size=split.classes * split.train_per_class,
            test_size=split.classes * split.test_per_class,
        )
        cfg.update(load_pretrained_model=0, resume_first_task_ckpt=0)
    if (
        ds["name"] != dataset
        or (ds["ch"], ds["h"], ds["w"]) != (3, side, side)
        or ds["first_task_num_classes"] != width
        or ds["class_incr"] != width
        or ds["following_task_num_classes"] != 1
        or ds["kept_classes"] != ds["num_classes"]
        or ds["num_classes"] != split.classes
        or ds["train_size"] != split.classes * split.train_per_class
        or (cfg["batch_size"], cfg["batch_size_second"]) != (128, 128)
    ):
        raise ValueError("unexpected FunLoRA incremental protocol")
    cfg.update(num_classes_for_params=stages, ch=3, h=side, w=side, dim=3 * side * side, seed=seed)
    # unet_fit.py:get_model overrides YAML depth and width for the 64px network.
    # Build on the target device. The author layers also construct plain tensor
    # attributes that a subsequent .to(device) would leave on the CPU.
    torch.manual_seed(seed)
    with torch.device(device), contextlib.redirect_stdout(io.StringIO()):
        net = MyUNetModelClassWrapper(
            dim=(3, side, side),
            num_channels=128,
            num_res_blocks=2,
            channel_mult=[1, 2, 3, 4] if tiny else [1, 2, 2, 2],
            num_heads=4,
            num_head_channels=64,
            attention_resolutions="32,16,8" if tiny else "16",
            dropout=0.1,
            class_cond=1,
            num_tasks=stages,
            num_classes=split.classes,
            num_classes_for_params=stages,
            cfg=cfg,
        )
        net.set_last_label_in_first_task(width - 1)
    if (
        sum(p.numel() for p in net.parameters()) != PARAMETERS[dataset]
        or net.params_per_class_count != COEFFICIENTS[dataset]
    ):
        raise ValueError("unexpected official generator size")
    return net.to(memory_format=torch.channels_last), ConditionalFlowMatcher(), cfg


def atomic_save(data, path):
    temp = path.with_suffix(".tmp")
    torch.save(data, temp)
    temp.replace(path)


def atomic_json(data, path):
    temp = path.with_suffix(".part")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def block(ds, stage):
    """The first task is trained jointly. Each later class has its own optimizer."""
    if not stage:
        x, y = ds.train(1)
    else:
        width = getattr(ds, "increment", CIFAR.increment)
        c = stage + width - 1
        if hasattr(ds, "train_class"):
            x, y = ds.train_class(c)
        else:
            x, y = ds.train(1 + c // width)
            x, y = x[y == c], y[y == c]
    return x * 2 - 1, y


def ema_views(model, stage):
    # Retain the acquired rows exactly. The only trainable tensors after T1
    # are class embeddings and cosine coefficients.
    classes = len(model.label_emb.weight)
    split = next(split for split in DATASETS.values() if split.classes == classes)
    stages = split.classes - split.increment + 1
    views = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if not stage:
            views.append(p.detach())
        else:
            i = stage + split.increment - 1 if name == "label_emb.weight" else stage
            if p.ndim != 2 or p.shape[0] != (
                split.classes if name == "label_emb.weight" else stages
            ):
                raise ValueError(f"unexpected unfrozen shared parameter {name}")
            views.append(p.detach()[i])
    return views


def epoch_step(
    net,
    fm,
    x,
    y,
    rng,
    params,
    views,
    averages,
    decay,
    optimizer,
    scheduler,
    idle,
    *,
    microbatch=128,
):
    total = x.new_zeros(())
    for ids in torch.randperm(len(y), device=x.device, generator=rng).split(128):
        real = x[ids]
        flip = torch.rand(len(ids), 1, 1, 1, device=x.device, generator=rng) < 0.5
        real = torch.where(flip, real.flip(3), real).contiguous(memory_format=torch.channels_last)
        t, xt, ut = fm.sample_location_and_conditional_flow(torch.randn_like(real), real)
        optimizer.zero_grad(set_to_none=True)
        if len(ids) <= microbatch:
            loss = (net(t, xt, y=y[ids]) - ut).square().mean()
            pause(real, idle / 2)
            loss.backward()
        else:
            # Draw one flow target per image before splitting. The 116-image
            # class tail has unequal chunks, so weight by their true lengths.
            loss = real.new_zeros(())
            for start in range(0, len(ids), microbatch):
                idx = slice(start, start + microbatch)
                n = len(ids[idx])
                residual = net(t[idx], xt[idx], y=y[ids[idx]]) - ut[idx]
                part = residual.square().mean() * (n / len(ids))
                if start + n == len(ids):
                    pause(real, idle / 2)
                part.backward()
                loss += part.detach()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        scheduler.step()
        if averages:
            torch._foreach_mul_(averages, decay)
            torch._foreach_add_(averages, views, alpha=1 - decay)
        total += loss.detach() * len(ids)
        pause(real, idle / 2)
    return total.item() / len(y)


def train(args, ds, model, fm, cfg, identity):
    path = args.out / "resume.pt"
    progress = args.out / "train.json"
    history = []
    first = 0
    resume = None
    if path.exists():
        resume = torch.load(path, weights_only=True, map_location="cpu")
        if resume["config"] != identity:
            raise ValueError("generator checkpoint mismatch")
        model.load_state_dict(resume.pop("model"))
        history = resume["stages"]
        first = len(history)
    elif progress.exists():
        raise FileExistsError("Missing resume.pt in existing output directory")
    if first:
        model.update_parameters_after_first_task()
    for stage in range(first, cfg["num_classes_for_params"]):
        model.train()
        model.set_task_idx_of_all_modules(stage)
        x, y = block(ds, stage)
        epochs = cfg["epochs_second" if stage else "epochs"]
        ema_start = cfg["ema_epoch_start_second" if stage else "ema_epoch_start"]
        decay = cfg["ema_decay_task2" if stage else "ema_decay_task0"]
        lr = float(cfg["lr_second" if stage else "lr"])
        rng = torch.Generator(device=x.device).manual_seed(args.seed + stage + 101)
        torch.manual_seed(args.seed + stage)
        params = [p for p in model.get_parameters(stage) if p.requires_grad]
        views = ema_views(model, stage)
        optimizer = torch.optim.Adam(params, lr=lr, fused=x.is_cuda)
        scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda s: min(1, s / cfg["warmup_steps"])
        )
        averages = []
        done = 0
        elapsed = 0.0
        if resume is not None and "partial" in resume:
            partial = resume.pop("partial")
            optimizer.load_state_dict(partial["opt"])
            scheduler.load_state_dict(partial["lr"])
            rng.set_state(partial["rng"])
            torch.cuda.set_rng_state(partial["cuda"])
            torch.set_rng_state(partial["cpu"])
            averages = [v.to(x.device) for v in partial["averages"]]
            done = partial["epoch"]
            elapsed = partial["seconds"]
            del partial
        resume = None
        start = sync(x.device)
        for epoch in range(done + 1, epochs + 1):
            if epoch == ema_start:
                averages = [v.clone() for v in views]
            loss = epoch_step(
                model,
                fm,
                x,
                y,
                rng,
                params,
                views,
                averages,
                decay,
                optimizer,
                scheduler,
                args.idle_ms / 1000,
                microbatch=identity.get("microbatch", 128),
            )
            if not math.isfinite(loss):
                raise FloatingPointError("invalid flow loss")
            seconds = elapsed + sync(x.device) - start
            if epoch in (1, 2, 5) or epoch % (10 if stage == 0 else 50) == 0:
                print(stage, epoch, round(loss, 6), round(seconds, 1), flush=True)
            if not stage and epoch % 25 == 0 and epoch != epochs:
                partial = {
                    "opt": optimizer.state_dict(),
                    "lr": scheduler.state_dict(),
                    "rng": rng.get_state(),
                    "cuda": torch.cuda.get_rng_state(),
                    "cpu": torch.get_rng_state(),
                    "averages": averages,
                    "epoch": epoch,
                    "seconds": seconds,
                }
                atomic_save(
                    {
                        "model": model.state_dict(),
                        "config": identity,
                        "stages": history,
                        "partial": partial,
                    },
                    path,
                )
                del partial
        for p, avg in zip(views, averages, strict=True):
            p.copy_(avg)
        history.append(
            {
                "stage": stage,
                "epochs": epochs,
                "updates": epochs * math.ceil(len(y) / 128),
                "seconds": seconds,
                "last_loss": loss,
                "ema_start": ema_start,
                "ema_decay": decay,
            }
        )
        state = {"config": identity, "stages": history, "model": model.state_dict()}
        if stage % ds.increment == 0:
            atomic_save(state, args.out / f"task{1 + stage // ds.increment:02}.pt")
        atomic_json({"config": identity, "stages": history}, progress)
        atomic_save(state, path)
        if not stage:
            model.update_parameters_after_first_task()


def quantize(x):
    return ((x.clamp(-1, 1) * 0.5 + 0.5) * 256).clamp(0, 255).round().to(torch.uint8)


def pool_size(dataset, method):
    """Return the class size and the number of images per ODE integration."""
    factor = 5 if dataset == TINY else 10
    count = DATASETS[dataset].train_per_class * (factor if method == "rk4" else 1)
    return count, 50 if dataset == TINY else SAMPLE_BATCH


def sampling_noise(seed, batches, classes=100, size=SAMPLE_BATCH, primary_batches=1, side=32):
    """Keep the ordinary pool per class identical across solvers, even on resume."""
    primary = torch.Generator().manual_seed(seed)
    extra = torch.Generator().manual_seed(seed + 1_000_000)
    for _ in range(classes):
        for i in range(batches):
            yield torch.randn(
                size, 3, side, side, generator=extra if i >= primary_batches else primary
            )


@torch.no_grad()
def generate(args, model, identity):
    import torchdiffeq

    method = args.generate
    dataset = identity.get("dataset", "cifar100")
    split = DATASETS[dataset]
    width = split.increment
    count, batch = pool_size(dataset, method)
    batches = count // batch
    folder = args.out / method
    folder.mkdir(exist_ok=True)
    meta = folder / "metadata.json"
    info = dict(
        **identity,
        per_class=count,
        solver=method,
        atol=1e-4,
        rtol=1e-4,
        step_size=None if method == "dopri5" else 0.2,
        classes=[],
    )
    if dataset == TINY:
        info["sample_batch"] = batch
    if method == "rk4":
        info["extra_seed"] = args.seed + 1_000_000
    if meta.exists():
        prior = json.loads(meta.read_text())
        if {**prior, "classes": []} != info:
            raise ValueError("sampling setup changed")
        info = prior
    # Draw noise on CPU and integrate only one such batch on the GPU.
    noises = sampling_noise(
        args.seed,
        batches,
        classes=split.classes,
        primary_batches=split.train_per_class // batch,
        **({"size": batch, "side": split.image_size} if dataset == TINY else {}),
    )
    model.eval()
    device = next(model.parameters()).device
    times = torch.linspace(0, 1, 2, device=device)
    for task in range(1, split.classes // width + 1):
        # Select only the snapshot already available at each class's arrival.
        saved = torch.load(args.out / f"task{task:02}.pt", map_location="cpu", weights_only=True)
        if saved["config"] != identity or len(saved["stages"]) != 1 + (task - 1) * width:
            raise ValueError("invalid acquisition checkpoint")
        model.load_state_dict(saved["model"])
        model.set_task_idx_of_all_modules(width * (task - 1))
        for c in range((task - 1) * width, task * width):
            path = folder / f"class_{c:03d}.pt"
            blocks = []
            calls = 0
            y = torch.full((batch,), c, device=device)

            def velocity(t, x, y=y):
                nonlocal calls
                calls += 1
                z = model(t, x, y=y)
                if calls % 2 == 0:
                    pause(x, args.idle_ms / 1000)
                return z

            start = sync(device)
            for _ in range(batches):
                noise = next(noises)
                if c < len(info["classes"]):
                    continue
                traj = torchdiffeq.odeint(
                    velocity,
                    noise.to(device).contiguous(memory_format=torch.channels_last),
                    times,
                    atol=1e-4,
                    rtol=1e-4,
                    method=method,
                    options={"step_size": 0.2} if method == "rk4" else None,
                )
                if not traj[-1].isfinite().all():
                    raise FloatingPointError("invalid ODE output")
                blocks.append(quantize(traj[-1]).cpu())
            if c < len(info["classes"]):
                if hashlib.sha256(path.read_bytes()).hexdigest() != info["classes"][c]["sha256"]:
                    raise ValueError("invalid class cache")
                continue
            atomic_save(torch.cat(blocks), path)
            info["classes"].append(
                {
                    "label": c,
                    "task": task,
                    "calls": calls,
                    "seconds": sync(device) - start,
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                }
            )
            atomic_json(info, meta)
            print("sampled", method, c, calls, round(info["classes"][-1]["seconds"], 1), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DATASETS, default="cifar100")
    parser.add_argument(
        "--microbatch", type=int, choices=(16, 32), help="Tiny ImageNet only (default 32)"
    )
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--idle-ms", type=float, default=10)
    parser.add_argument("--data", default="external/APR-EFCIL/data")
    parser.add_argument("--generate", choices=("dopri5", "rk4"))
    args = parser.parse_args()
    if args.microbatch is not None and args.dataset != TINY:
        parser.error("--microbatch applies only to Tiny ImageNet")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise ValueError("set CUBLAS_WORKSPACE_CONFIG=:4096:8 before startup")
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    ds = DATASETS[args.dataset](args.data, args.seed)
    model, fm, cfg = build(args.official, args.seed, "cuda", args.dataset)
    args.out.mkdir(parents=True, exist_ok=True)
    identity = {
        "seed": args.seed,
        "order": ds.order,
        "commit": COMMIT,
        "precision": 32,
        "parameters": sum(p.numel() for p in model.parameters()),
        "idle_ms": args.idle_ms,
    }
    if args.dataset != "cifar100":
        identity["dataset"] = args.dataset
    if args.dataset == TINY:
        identity.update(
            microbatch=args.microbatch or 32, effective_batch=128, image_size=64, preset=TINY_PRESET
        )
    if args.generate:
        generate(args, model, identity)
    else:
        train(args, ds, model, fm, cfg, identity)


if __name__ == "__main__":
    main()
