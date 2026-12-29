"""Exercise the data and optimizers used for the extra experiments without a GPU."""

import hashlib
import json
import logging
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from experiments.dual_apr.official_replay import Replay, official_pool


@pytest.fixture
def upstream(monkeypatch):
    root = Path(os.getenv("APR_ROOT", "external/APR-EFCIL")).expanduser().resolve()
    if not (root / "libs/datasets/tinyimagenet.py").exists():
        pytest.skip("APR checkout absent")
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.chdir(root)
    return root


def test_six_steps_and_crop(upstream, tmp_path):
    from experiments.apr_cifar100.official import extension, steps
    from experiments.apr_cifar100.official.transfer_config import options

    cfg, width, tasks, n = options("tinyimagenet", "resnet18")
    assert (width, tasks, n) == (20, 10, 100000)
    assert cfg.data.type == "TinyImageNet" and cfg.apr.loops == 6
    steps.validate_cfg(cfg)
    order = np.random.RandomState(1993).permutation(200).tolist()
    meta = {
        "dataset": "tinyimagenet",
        "seed": 0,
        "order": order,
        "solver": "rk4",
        "per_class": 2500,
        "commit": extension.FUN_COMMIT,
        "classes": [{"label": i, "task": 1 + i // 20} for i in range(200)],
    }
    path = tmp_path / "metadata.json"
    path.write_text(json.dumps(meta))
    assert extension.inspect_pool(tmp_path, order, 0, width) == meta
    meta["classes"][-1]["task"] = 9
    path.write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="acquisition"):
        extension.inspect_pool(tmp_path, order, 0, width)

    meta.update(per_class=3)
    for i in range(2):
        src = tmp_path / f"class_{i:03d}.pt"
        torch.save(torch.full((3, 3, 64, 64), i * 255, dtype=torch.uint8), src)
        meta["classes"][i]["sha256"] = hashlib.sha256(src.read_bytes()).hexdigest()
    x, y = official_pool(tmp_path, meta, 1, "cpu", width=2)
    assert x.dtype == torch.uint8
    sampler = Replay(x, y, 1001, [0.5] * 3, [0.25] * 3)
    images, labels = sampler.draw(64)
    assert images.shape == (64, 3, 32, 32)
    assert images.dtype == torch.float32
    assert sampler.draws == 64 and labels.sum() == 32
    assert torch.all(images[labels == 0] == -2) and torch.all(
        images[labels == 1, :, 5:27, 5:27] == 2
    )
    calls = []

    def features(x):
        calls.append(x.shape)
        return {"features": x}

    src = torch.ones(3, 4)
    perturbed, _ = steps.perturb(features, src, torch.zeros_like(src), cfg.apr.loops)
    assert len(calls) == 6 and perturbed.isfinite().all()


def test_vit_optimizer(upstream):
    from experiments.apr_cifar100.official import steps
    from experiments.apr_cifar100.official.transfer_config import learner, options

    cfg, width, tasks, n = options("cifar100", "vit")
    assert (width, tasks, n) == (10, 10, 50000)
    steps.validate_cfg(cfg)
    cls = learner(steps.ScheduledAPR, "vit")
    policy = object.__new__(cls)
    policy._net = torch.nn.Linear(4, 3)
    for name, peak in [("init", 3e-4), ("incremental", 1e-4)]:
        schedule = cfg[name + "_scheduler"]
        opt, decay = policy._configure_optimizer(cfg[name + "_optimizer"], schedule)
        assert isinstance(opt, torch.optim.AdamW)
        assert opt.param_groups[0]["weight_decay"] == 0.05
        lr = []
        for _ in range(schedule.total_epochs):
            lr.append(opt.param_groups[0]["lr"])
            opt.step()
            decay.step()
        assert lr[0] == pytest.approx(peak / 10)
        assert max(lr) == pytest.approx(peak)
        assert lr[5] == max(lr)
        assert opt.param_groups[0]["lr"] == pytest.approx(0)


def test_tiny_apr_data(upstream):
    from experiments.apr_cifar100.official.extension_models import make_dataset
    from experiments.apr_cifar100.official.transfer_config import options

    if not (upstream / "data/tiny-imagenet-200/val/val_annotations.txt").exists():
        pytest.skip("Tiny ImageNet absent")
    cfg, width, tasks, total = options("tinyimagenet", "resnet18")
    data = make_dataset(cfg, logging.getLogger("tiny"), 0, "tinyimagenet", upstream / "data")
    assert data.class_order == np.random.RandomState(1993).permutation(200).tolist()
    for t in (0, 1, 9):
        train = data.draw_dataset(t * width, width, "train")
        train.check_old_data(t * width)
        assert len(train) == total // tasks and train[0][0].shape == (3, 32, 32)
        val = data.draw_dataset((t + 1) * width, 0, "test")
        assert len(val) == 1000 * (t + 1) and val[0][0].shape == (3, 56, 56)
