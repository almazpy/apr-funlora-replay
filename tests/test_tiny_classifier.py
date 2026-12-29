import hashlib

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn

from experiments.dual_apr import fun_classifier as fresh
from experiments.dual_apr.classifier import augment
from experiments.dual_apr.data import TinyImageNet


def test_tiny_arrival_order_uses_imagefolder_and_validation_annotations(tmp_path):
    pytest.importorskip("torchvision")

    class Small(TinyImageNet):
        classes = 4
        increment = 2
        train_per_class = test_per_class = 2

    folder = tmp_path / "tiny-imagenet-200"
    val = folder / "val"
    (val / "images").mkdir(parents=True)
    annotations = []
    for c in reversed(range(4)):
        name = f"n{c}"
        root = folder / "train" / name / "images"
        root.mkdir(parents=True)
        for i in (2, 10):
            # Lexical train order is 10 then 2. Validation keeps annotation order.
            path = f"{name}_{i}.JPEG"
            img = Image.new("L", (64, 64), 40 * c + i)
            img.save(root / path)
            img.save(val / "images" / path)
            annotations.append(f"{path}\t{name}\t0\t0\t63\t63\n")
    (val / "val_annotations.txt").write_text("".join(annotations))
    ds = Small(tmp_path, seed=1000, device="cpu")
    assert ds.order == np.random.RandomState(2993).permutation(4).tolist()
    train, labels = ds.train(2)
    assert labels.tolist() == [2, 2, 3, 3]
    assert train.shape == (4, 3, 64, 64)
    assert torch.equal(train[:, 0], train[:, 1])
    assert (train[:, 0, 0, 0] * 255).round().tolist() == [
        40 * c + i for c in ds.order[2:] for i in (10, 2)
    ]
    images, y = ds.train_class(3)
    assert torch.equal(images, train[2:]) and torch.equal(y, labels[2:])
    with pytest.raises(ValueError, match="class"):
        ds.train_class(4)
    test, labels = ds.test(2)
    assert labels.tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    assert (test[:, 0, 0, 0] * 255).round().tolist() == [
        40 * c + i for c in ds.order for i in (2, 10)
    ]
    (val / "val_annotations.txt").write_text("".join(annotations[:-1]))
    with pytest.raises(ValueError, match="class counts"):
        Small(tmp_path, device="cpu")


def test_tiny_train_crop_matches_apr_with_zero_padding():
    functional = pytest.importorskip("torchvision").transforms.functional
    images = torch.randint(256, (32, 3, 64, 64), dtype=torch.uint8)
    actual = fresh.transform_batch(images, torch.Generator().manual_seed(9))
    rng = torch.Generator().manual_seed(9)
    rows, cols = torch.randint(41, (2, len(images)), generator=rng)
    flips = torch.rand(len(images), generator=rng) < 0.5
    expected = []
    for img, i, j, flip in zip(images, rows, cols, flips):
        padded = functional.pad(functional.to_pil_image(img), 4)
        crop = functional.crop(padded, int(i), int(j), 32, 32)
        expected.append(functional.to_tensor(functional.hflip(crop) if flip else crop))
    expected = torch.stack(expected)
    replay = augment(
        images.float() / 255, torch.Generator().manual_seed(9), padding="constant", crop_size=32
    )
    torch.testing.assert_close(replay, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual, expected * 2 - 1, rtol=0, atol=0)


def test_tiny_test_preprocessing_and_task_counts():
    transforms = pytest.importorskip("torchvision").transforms
    test = transforms.Compose(
        [transforms.Resize(64), transforms.CenterCrop(56), transforms.ToTensor()]
    )
    raw = torch.randint(256, (3, 64, 64), dtype=torch.uint8)
    expected = test(transforms.functional.to_pil_image(raw)) * 2 - 1

    class Readout(nn.Module):
        def __init__(self):
            super().__init__()
            self.start = 0

        def forward(self, x):
            assert x.shape[1:] == (3, 56, 56)
            assert torch.equal(x[0], expected)
            idx = torch.arange(self.start, self.start + len(x))
            self.start += len(x)
            return torch.eye(200)[idx]

    x = (raw.float() / 255).expand(200, -1, -1, -1)
    result, hits = fresh.evaluate(Readout(), x, torch.arange(200), 0, dataset="tinyimagenet")
    assert hits == [20] * 10 and result["top1"] == 100


def metadata(dataset):
    split = fresh.DATASETS[dataset]
    return {
        "dataset": dataset,
        "order": list(range(split.classes)),
        "seed": 0,
        "solver": "rk4",
        "per_class": 500000 // split.classes,
        "classes": [{"label": i, "task": 1 + i // split.increment} for i in range(split.classes)],
    }


def test_tiny_pool_and_budget(tmp_path):
    meta = metadata("tinyimagenet")
    args = (0, meta["order"], 1, "tinyimagenet", "resnet18")
    cfg = fresh.cache_protocol(meta, *args)
    assert cfg["per_class"] == 2500 and cfg["training_images"] == 500000
    assert cfg["epochs"] * cfg["steps_per_epoch"] == 150000
    assert (cfg["image_size"], cfg["train_crop"], cfg["test_crop"]) == (64, 32, 56)
    with pytest.raises(ValueError, match="solver"):
        fresh.cache_protocol({**meta, "solver": "dopri5"}, *args)
    with pytest.raises(ValueError, match="size"):
        fresh.cache_protocol({**meta, "per_class": 5000}, *args)
    with pytest.raises(ValueError, match="64px"):
        fresh.cache_protocol({**meta, "image_size": 32}, *args)
    with pytest.raises(ValueError, match="2500"):
        fresh.cache_protocol(meta, 0, meta["order"], 10, "tinyimagenet", "resnet18")

    x = torch.randint(256, (2, 2, 3, 64, 64), dtype=torch.uint8)
    for c, block in enumerate(x):
        torch.save(block.clone(), tmp_path / f"class_{c:03d}.pt")
    pool, digest = fresh.load_pool(tmp_path, 2, "cpu", classes=2, image_size=64)
    assert torch.equal(pool, x.flatten(0, 1))
    assert digest == hashlib.sha256(x.numpy().tobytes()).hexdigest()
    with pytest.raises(ValueError, match="shape"):
        fresh.load_pool(tmp_path, 2, "cpu", classes=2, image_size=32)


def test_vit_fresh_classifier_and_adamw_schedule():
    pytest.importorskip("torchvision")
    meta = metadata("cifar100")
    cfg = fresh.cache_protocol(meta, 0, meta["order"], 1, "cifar100", "vit")
    assert (cfg["epochs"], cfg["batch"], cfg["max_lr"]) == (30, 100, 3e-4)
    assert cfg["optimizer"] == "AdamW" and cfg["weight_decay"] == 0.05
    assert cfg["pct_start"] == 0.1 and cfg["cycle_momentum"] is False
    assert "momentum" not in cfg
    model = fresh.new_classifier(0, backbone="vit")
    with torch.no_grad():
        assert model(torch.zeros(2, 3, 32, 32)).shape == (2, 100)
    optimizer, schedule = fresh.configure(model, 20, 2, backbone="vit")
    assert isinstance(optimizer, torch.optim.AdamW)
    group = optimizer.param_groups[0]
    assert group["weight_decay"] == 0.05 and schedule.total_steps == 40
    initial = group["betas"]
    rates = []
    for _ in range(40):
        rates.append(group["lr"])
        optimizer.step()
        schedule.step()
        assert group["betas"] == initial
    assert rates.index(max(rates)) == 3
    assert max(rates) == pytest.approx(3e-4)
