"""Train the FunLoRA final classifier on the complete synthetic cache.

Classifier protocol from vic-ene/funlora, commit bb15792d6445fc971d56a6d9c78153e1f16b2ff2,
classifier/pl_classifier.py and ___configs/cifar100_incremental.yaml. Independent
crops and flips run on device. The Tiny ImageNet split and the CIFAR-100 ViT
with AdamW are additional transfer tests.
"""

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from .classifier import augment, pause, report
from .data import CIFAR, CIFAR10, TinyImageNet

EPOCHS = 30
BATCH = 100
DATASETS = {"cifar100": CIFAR, "cifar10": CIFAR10, "tinyimagenet": TinyImageNet}
VIT_SCHEDULE = {"max_lr": 3e-4, "pct_start": 0.1, "cycle_momentum": False}
VIT_DECAY = 0.05


def new_classifier(seed, backbone="resnet18", classes=100):
    from torchvision.models import resnet18, resnet34

    # Replacing these layers *after* standard initialization preserves the
    # reference RNG draws, including the original 1,000-output classifier.
    torch.manual_seed(seed)
    if backbone == "vit":
        from experiments.apr_cifar100.official.vit import make_vit

        return make_vit(num_classes=classes)
    model = {"resnet18": resnet18, "resnet34": resnet34}[backbone](weights=None)
    model.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
    model.maxpool = nn.Identity()
    model.fc = nn.Linear(model.fc.in_features, classes)
    return model


def protocol(meta, seed, order, repeat, *, dataset="cifar100", backbone="resnet18"):
    classes = DATASETS[dataset].classes
    if meta.get("dataset", "cifar100") != dataset or len(order) != classes:
        raise ValueError("generator dataset mismatch")
    count = meta["per_class"]
    if meta["seed"] != seed or meta["order"] != order:
        raise ValueError("generator seed or class order mismatch")
    if dataset == "cifar10":
        if (count, repeat) != (50000, 1):
            raise ValueError("expected 50000 resampled images/class for CIFAR-10")
    elif dataset == "tinyimagenet":
        if (count, repeat) != (2500, 1):
            raise ValueError("expected 2500 resampled images/class for Tiny ImageNet")
    elif (count, repeat) not in ((500, 1), (5000, 1), (500, 10)):
        raise ValueError("expected 500 or 5000 images/class, or ten copies of 500")
    cfg = {
        "seed": seed,
        "order": order,
        "per_class": count,
        "repeat": repeat,
        "epochs": EPOCHS,
        "batch": BATCH,
        "steps_per_epoch": classes * count * repeat // BATCH,
        "training_images": classes * count,
        "examples_per_epoch": classes * count * repeat,
        "max_lr": 0.1,
        "momentum": 0.9,
        "weight_decay": 0.0005,
    }
    # Leave the original protocol unchanged for old checkpoints and reports.
    if dataset != "cifar100" or backbone != "resnet18":
        cfg.update(dataset=dataset, backbone=backbone)
    if dataset == "tinyimagenet":
        if meta.get("image_size", 64) != 64:
            raise ValueError("expected 64px Tiny ImageNet cache")
        cfg.update(image_size=64, train_crop=32, test_resize=64, test_crop=56)
    if backbone == "vit":
        if dataset != "cifar100":
            raise ValueError("ViT requires CIFAR-100 inputs")
        del cfg["momentum"]
        cfg.update(optimizer="AdamW", weight_decay=VIT_DECAY, **VIT_SCHEDULE)
    return cfg


def cache_protocol(meta, seed, order, repeat, dataset, backbone):
    split = DATASETS[dataset]
    allowed = {("rk4", 500000 // split.classes)}
    if dataset == "cifar100":
        allowed.add(("dopri5", 500))
    if (meta["solver"], meta["per_class"]) not in allowed:
        raise ValueError("expected a FunLoRA cache with matching solver and size")
    entries = meta["classes"]
    if [c["label"] for c in entries] != list(range(split.classes)):
        raise ValueError("expected a complete class cache")
    if any(c["task"] != 1 + i // split.increment for i, c in enumerate(entries)):
        raise ValueError("unexpected class acquisition task")
    # The CIFAR-100 RK4 repeat control uses only the first 500 images per class.
    count = 500 if repeat == 10 else meta["per_class"]
    cfg = protocol(
        {**meta, "per_class": count}, seed, order, repeat, dataset=dataset, backbone=backbone
    )
    cfg["solver"] = meta["solver"]
    return cfg


def load_pool(
    samples, count, device, *, source_count=None, checksums=None, classes=100, image_size=32
):
    # Keep uint8 as saved by FunLoRA (1.43 GiB at 32px or 5.72 GiB at 64px).
    if source_count is None:
        source_count = count
    if not 0 < count <= source_count:
        raise ValueError("invalid number of images requested")
    shape = (3, image_size, image_size)
    images = torch.empty((classes, count, *shape), dtype=torch.uint8, device=device)
    digest = hashlib.sha256()
    for c, block in enumerate(images):
        path = samples / f"class_{c:03d}.pt"
        if checksums is not None and hashlib.sha256(path.read_bytes()).hexdigest() != checksums[c]:
            raise ValueError(f"checksum mismatch for {path}")
        x = torch.load(path, weights_only=True, map_location="cpu")
        if (
            not isinstance(x, torch.Tensor)
            or x.shape != (source_count, *shape)
            or x.dtype != torch.uint8
        ):
            raise ValueError(f"expected {source_count} uint8 images of shape {shape} in {path}")
        x = x[:count]
        digest.update(memoryview(x.contiguous().numpy()))
        block.copy_(x)
    return images.flatten(0, 1), digest.hexdigest()


def draws(count, repeat, seed, device, *, classes=100):
    # Sample the expanded dataset without replacement, indexing virtual copies
    # within each class. Repeated 50k and fresh 500k have identical label order.
    rng = torch.Generator().manual_seed(seed)
    slots = torch.randperm(count * repeat * classes, generator=rng).to(device)
    labels = slots // (count * repeat)
    return labels * count + slots % count, labels


def configure(model, steps, epochs, *, backbone="resnet18"):
    if backbone == "vit":
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=VIT_SCHEDULE["max_lr"], weight_decay=VIT_DECAY
        )
        policy = VIT_SCHEDULE
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=0.0005)
        policy = {"max_lr": 0.1}
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, epochs=epochs, steps_per_epoch=steps, **policy
    )
    return optimizer, schedule


def transform_batch(images, rng):
    # Cropping and flipping commute with the lossless RGB PIL round trip.
    return augment(images, rng, "constant", crop_size=32).float().div_(255).mul_(2).sub_(1)


def train(model, images, cfg, out, idle, resume):
    file = out / "resume.pt"
    optimizer, schedule = configure(
        model, cfg["steps_per_epoch"], cfg["epochs"], backbone=cfg.get("backbone", "resnet18")
    )
    history = []
    if resume:
        saved = torch.load(file, map_location="cpu", weights_only=True)
        if saved["config"] != cfg:
            raise ValueError("classifier or sample cache changed on resume")
        model.load_state_dict(saved["model"])
        optimizer.load_state_dict(saved["optimizer"])
        schedule.load_state_dict(saved["schedule"])
        history = saved["history"]
        if len(history) * cfg["steps_per_epoch"] != schedule.last_epoch:
            raise ValueError("incomplete classifier checkpoint")
        del saved
    elif file.exists():
        raise FileExistsError("Use --resume or a new directory")
    classes = DATASETS[cfg.get("dataset", "cifar100")].classes
    if len(images) != classes * cfg["per_class"]:
        raise ValueError("image pool does not match the classifier protocol")
    model.train()
    for epoch in range(len(history), cfg["epochs"]):
        start = time.monotonic()
        seed = cfg["seed"] + epoch
        ids, labels = draws(cfg["per_class"], cfg["repeat"], seed, images.device, classes=classes)
        rng = torch.Generator(device=images.device).manual_seed(seed + 10000)
        total = images.new_zeros((), dtype=torch.float32)
        for batch, y in zip(ids.split(BATCH), labels.split(BATCH), strict=True):
            x = transform_batch(images[batch], rng).contiguous()
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(x), y)
            pause(x, idle / 2)
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.detach()
            pause(x, idle / 2)
        avg = total.item() / cfg["steps_per_epoch"]
        if not math.isfinite(avg):
            raise FloatingPointError("nonfinite training CE")
        row = {
            "epoch": epoch + 1,
            "updates": schedule.last_epoch,
            "loss": avg,
            "seconds": time.monotonic() - start,
        }
        history.append(row)
        tmp = file.with_suffix(".tmp")
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "schedule": schedule.state_dict(),
                "config": cfg,
                "history": history,
            },
            tmp,
        )
        tmp.replace(file)
        print(row, flush=True)
    return history


@torch.no_grad()
def evaluate(model, x, y, idle, *, dataset="cifar100"):
    model.eval()
    if dataset == "tinyimagenet":
        # JPEG decoding enforces 64 × 64, so APR's Resize(64) is the identity.
        if x.shape[-2:] != (64, 64):
            raise ValueError("expected 64px Tiny ImageNet images")
        x = x[..., 4:-4, 4:-4]  # CenterCrop(56)
    predictions = []
    for batch in x.split(BATCH):
        predictions.append(model(batch * 2 - 1).argmax(1))
        pause(x, idle)
    pred = torch.cat(predictions)
    split = DATASETS[dataset]
    hits = torch.bincount(
        y[pred == y] // split.increment, minlength=split.classes // split.increment
    )
    return report(pred, y, split.classes, split.increment), hits.tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dataset", choices=DATASETS, default="cifar100")
    parser.add_argument("--backbone", choices=("resnet18", "resnet34", "vit"), default="resnet18")
    parser.add_argument(
        "--data",
        help="Defaults to ~/data for CIFAR-10 and external/APR-EFCIL/data otherwise. "
        "Tiny ImageNet also accepts CIFAR_DATA.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repeat", type=int, choices=(1, 10), default=1)
    parser.add_argument("--idle-ms", type=float, default=10)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.idle_ms < math.inf:
        parser.error("expected a finite nonnegative idle time")
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)
    from torchvision import __version__ as tv_version

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "result.json"
    if path.exists():
        raise FileExistsError("classifier already evaluated")
    root = args.data or ("~/data" if args.dataset == "cifar10" else "external/APR-EFCIL/data")
    if args.dataset == "tinyimagenet" and args.data is None:
        root = os.environ.get("CIFAR_DATA", root)
    ds = DATASETS[args.dataset](root, args.seed)
    meta = json.loads((args.samples / "metadata.json").read_text())
    cfg = cache_protocol(meta, args.seed, ds.order, args.repeat, args.dataset, args.backbone)
    images, digest = load_pool(
        args.samples,
        cfg["per_class"],
        "cuda",
        source_count=meta["per_class"],
        checksums=[c["sha256"] for c in meta["classes"]],
        classes=ds.classes,
        image_size=ds.image_size,
    )
    cfg.update(
        sha256_uint8=digest,
        layout="NCHW",
        torch=str(torch.__version__),
        torchvision=str(tv_version),
        gpu=torch.cuda.get_device_name(),
    )
    model = new_classifier(args.seed, args.backbone, ds.classes).to(device="cuda")
    idle = args.idle_ms / 1000
    history = train(model, images, cfg, args.out, idle, args.resume)
    del images
    metrics, hits = evaluate(
        model, *ds.test(ds.classes // ds.increment), idle, dataset=args.dataset
    )
    result = {
        "config": cfg,
        "history": history,
        "metrics": metrics,
        "hits": hits,
        "idle_ms": args.idle_ms,
        "updates": history[-1]["updates"],
        "real_train_examples": 0,
        "synthetic_train_examples": history[-1]["updates"] * BATCH,
    }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
    print(metrics, flush=True)


if __name__ == "__main__":
    main()
