"""Shared minibatch operations and test metrics."""

import time

import torch
from torch.nn import functional as F


def augment(x, rng, padding="reflect", *, crop_size=None):
    """Independent random crops and horizontal flips directly on the device."""
    n = len(x)
    if crop_size is None:
        crop_size = x.size(-1)
    if x.shape[-2] != x.shape[-1] or not 0 < crop_size <= x.size(-1) + 8:
        raise ValueError("invalid crop size or non-square input")
    src = F.pad(x, (4,) * 4, mode=padding).permute(0, 2, 3, 1)
    positions = x.size(-1) + 8 - crop_size + 1
    row, col = torch.randint(positions, (2, n, 1, 1), device=x.device, generator=rng)
    flip = torch.rand(n, 1, 1, device=x.device, generator=rng) < 0.5
    grid = torch.arange(crop_size, device=x.device)
    ids = torch.arange(n, device=x.device)[:, None, None]
    view = src[ids, row + grid[:, None], col + torch.where(flip, crop_size - 1 - grid, grid)]
    return view.permute(0, 3, 1, 2)


def pause(x, seconds):
    if x.is_cuda and seconds:
        torch.cuda.synchronize(x.device)
        time.sleep(seconds)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def grouped(y, start):
    counts = torch.bincount(y - start)
    if not len(counts) or counts.min() < 2 or counts.min() != counts.max():
        raise ValueError("expected contiguous balanced classes with >=2 samples each")
    return y.argsort().reshape(len(counts), -1)


def report(pred, labels, seen, increment=10):
    old = labels < seen - increment
    correct = pred == labels
    by_task = torch.bincount(labels[correct] // increment, minlength=seen // increment)
    total = torch.bincount(labels // increment, minlength=seen // increment)

    def rate(mask, group):
        return (100 * (mask & group).sum() / group.sum().clamp_min(1)).item()

    return {
        "correct": int(correct.sum()),
        "n": len(labels),
        "top1": 100 * int(correct.sum()) / len(labels),
        "old": rate(correct, old),
        "new": rate(correct, ~old),
        "old_to_new": rate(pred >= seen - increment, old),
        "new_to_old": rate(pred < seen - increment, ~old),
        "by_task": (100 * by_task / total.clamp_min(1)).tolist(),
    }
