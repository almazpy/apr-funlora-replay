import copy
import hashlib

import pytest
import torch
from torch import nn

from experiments.dual_apr.fun_classifier import (
    configure,
    draws,
    evaluate,
    load_pool,
    new_classifier,
    protocol,
    train,
    transform_batch,
)


def test_ordinary_resample_and_repeated_have_expected_budgets():
    order = list(range(100))
    meta = {"seed": 0, "order": order, "per_class": 500}
    for count, repeat, updates in ((500, 1, 15000), (5000, 1, 150000), (500, 10, 150000)):
        cfg = protocol({**meta, "per_class": count}, 0, order, repeat)
        assert cfg["steps_per_epoch"] * cfg["epochs"] == updates
        assert cfg["training_images"] == count * 100
        assert cfg["examples_per_epoch"] == updates // 30 * 100
    with pytest.raises(ValueError, match="copies"):
        protocol({**meta, "per_class": 5000}, 0, order, 10)
    with pytest.raises(ValueError, match="class order"):
        protocol(meta, 0, list(reversed(order)), 1)
    with pytest.raises(ValueError, match="seed"):
        protocol(meta, 1000, order, 1)


def test_repeat_matches_resampled_label_sequence_without_new_images():
    ids, labels = draws(5, 10, 71, "cpu")
    resampled, other = draws(50, 1, 71, "cpu")
    assert torch.equal(labels, other)
    assert torch.equal(ids // 5, labels)
    assert torch.equal(resampled // 50, labels)
    assert (torch.bincount(ids) == 10).all()
    assert (torch.bincount(resampled) == 1).all()


def test_class_cache_roundtrips_uint8_and_rejects_float(tmp_path):
    x = torch.randint(256, (100, 1, 3, 32, 32), dtype=torch.uint8)
    for c in range(100):
        torch.save(x[c].clone(), tmp_path / f"class_{c:03d}.pt")
    images, digest = load_pool(tmp_path, 1, "cpu")
    assert torch.equal(images, x.flatten(0, 1))
    assert digest == hashlib.sha256(x.numpy().tobytes()).hexdigest()
    torch.save(x[0].float(), tmp_path / "class_000.pt")
    with pytest.raises(ValueError, match="uint8"):
        load_pool(tmp_path, 1, "cpu")


def test_classifier_resume_restores_weights_optimizer_and_onecycle(tmp_path, monkeypatch):
    images = torch.randint(256, (200, 3, 32, 32), dtype=torch.uint8)
    cfg = {"epochs": 3, "steps_per_epoch": 2, "per_class": 2, "repeat": 1, "seed": 3}
    model = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 100))
    clone = copy.deepcopy(model)
    optimizer, schedule = configure(model, 500, 30)
    assert optimizer.defaults["lr"] == 0.05 and schedule.total_steps == 15000
    ref = tmp_path / "full"
    ref.mkdir()
    history = train(model, images, cfg, ref, 0, False)
    assert history[-1]["updates"] == 6
    assert not torch.equal(model[-1].weight, clone[-1].weight)

    original = torch.save

    def interrupt(*args):
        if args[0]["history"][-1]["epoch"] == 2:
            raise RuntimeError("interrupted")
        original(*args)

    with monkeypatch.context() as patch:
        patch.setattr(torch, "save", interrupt)
        with pytest.raises(RuntimeError, match="interrupted"):
            train(clone, images, cfg, tmp_path, 0, False)
    with pytest.raises(ValueError, match="changed"):
        train(clone, images, {**cfg, "seed": 6}, tmp_path, 0, True)
    resumed = train(clone, images, cfg, tmp_path, 0, True)
    torch.testing.assert_close(model.state_dict(), clone.state_dict(), rtol=0, atol=0)
    assert [r["loss"] for r in resumed] == [r["loss"] for r in history]


def test_real_evaluation_classifies_all_hundred_at_once():
    net = nn.Identity()
    inputs = torch.eye(100)
    inputs[2] = inputs[97]
    metrics, hits = evaluate(net, inputs, torch.arange(100), 0)
    assert metrics["top1"] == 99
    assert hits == [9] + [10] * 9
    assert not net.training


def test_official_torchvision_initialization_when_installed():
    tv = pytest.importorskip("torchvision")
    torch.manual_seed(3)
    reference = tv.models.resnet18(weights=None)
    reference.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False)
    reference.maxpool = nn.Identity()
    reference.fc = nn.Linear(512, 100)
    model = new_classifier(3)
    torch.testing.assert_close(model.state_dict(), reference.state_dict(), rtol=0, atol=0)
    assert isinstance(model.maxpool, nn.Identity)


def test_vectorized_transforms_equal_torchvision_for_matched_crop_and_flip():
    tv = pytest.importorskip("torchvision")
    functional = tv.transforms.functional
    rng = torch.Generator().manual_seed(7)
    images = torch.randint(256, (20, 3, 32, 32), dtype=torch.uint8)
    transformed = transform_batch(images, torch.Generator().manual_seed(7))
    rows, cols = torch.randint(9, (2, len(images)), generator=rng)
    flips = torch.rand(len(images), generator=rng) < 0.5
    expected = []
    for i, x in enumerate(images):
        img = functional.crop(functional.pad(x, 4), int(rows[i]), int(cols[i]), 32, 32)
        if flips[i]:
            img = functional.hflip(img)
        rgb = functional.to_tensor(functional.to_pil_image(img))
        expected.append(functional.normalize(rgb, [0.5] * 3, [0.5] * 3))
    torch.testing.assert_close(transformed, torch.stack(expected), rtol=0, atol=0)


def test_rk4_repeat_subsets_each_class_and_checks_source_digest(tmp_path):
    checksums = []
    for c in range(100):
        path = tmp_path / f"class_{c:03d}.pt"
        block = torch.full((2, 3, 32, 32), c, dtype=torch.uint8)
        block[1].fill_(255)
        torch.save(block, path)
        checksums.append(hashlib.sha256(path.read_bytes()).hexdigest())
    images, _ = load_pool(tmp_path, 1, "cpu", source_count=2, checksums=checksums)
    assert images[:, 0, 0, 0].tolist() == list(range(100))
    checksums[0] = "invalid"
    with pytest.raises(ValueError, match="checksum"):
        load_pool(tmp_path, 1, "cpu", source_count=2, checksums=checksums)
