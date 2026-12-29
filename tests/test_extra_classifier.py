import hashlib

import pytest
import torch
from torch import nn

from experiments.dual_apr import fun_classifier as fc


def metadata(classes, increment, per_class):
    return {
        "seed": 0,
        "order": list(range(classes)),
        "solver": "rk4",
        "per_class": per_class,
        "classes": [{"label": i, "task": 1 + i // increment} for i in range(classes)],
    }


def test_cifar10_resample_requires_all_ten_acquisition_caches():
    meta = {**metadata(10, 2, 50000), "dataset": "cifar10"}

    def setup(repeat=1, **options):
        return fc.cache_protocol(
            {**meta, **options}, 0, meta["order"], repeat, "cifar10", "resnet18"
        )

    cfg = setup()
    assert cfg["dataset"] == "cifar10" and cfg["backbone"] == "resnet18"
    assert cfg["training_images"] == cfg["examples_per_epoch"] == 500000
    assert cfg["steps_per_epoch"] * cfg["epochs"] == 150000
    with pytest.raises(ValueError, match="solver"):
        setup(solver="dopri5")
    with pytest.raises(ValueError, match="size"):
        setup(per_class=5000)
    with pytest.raises(ValueError, match="50000"):
        setup(repeat=10)
    with pytest.raises(ValueError, match="complete"):
        setup(classes=meta["classes"][:-1])
    with pytest.raises(ValueError, match="class order"):
        setup(order=list(reversed(meta["order"])))
    with pytest.raises(ValueError, match="dataset"):
        setup(dataset="cifar100")
    meta["classes"][-1]["task"] = 4
    with pytest.raises(ValueError, match="acquisition"):
        setup()


def test_same_rk4_cache_and_schedule_for_resnet34():
    meta = metadata(100, 10, 5000)
    args = (meta, 0, meta["order"], 1, "cifar100")
    original = fc.cache_protocol(*args, "resnet18")
    deeper = fc.cache_protocol(*args, "resnet34")
    assert "dataset" not in original and "backbone" not in original
    assert deeper == {**original, "dataset": "cifar100", "backbone": "resnet34"}
    assert deeper["steps_per_epoch"] == 5000
    assert deeper["training_images"] == 500000
    assert deeper["solver"] == "rk4"


def test_ten_class_pool_and_epoch_draws(tmp_path):
    images = torch.randint(256, (10, 20, 3, 32, 32), dtype=torch.uint8)
    hashes = []
    for i, block in enumerate(images):
        path = tmp_path / f"class_{i:03d}.pt"
        torch.save(block.clone(), path)
        hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())
    pool, digest = fc.load_pool(tmp_path, 20, "cpu", classes=10, checksums=hashes)
    assert torch.equal(pool, images.flatten(0, 1))
    assert digest == hashlib.sha256(images.numpy().tobytes()).hexdigest()
    ids, labels = fc.draws(50000, 1, 0, "cpu", classes=10)
    assert torch.equal(labels, ids // 50000)
    assert torch.bincount(labels).tolist() == [50000] * 10
    assert torch.equal(torch.bincount(ids), torch.ones(500000, dtype=torch.long))

    model = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(3, 10))
    cfg = {
        "seed": 0,
        "dataset": "cifar10",
        "steps_per_epoch": 2,
        "per_class": 20,
        "repeat": 1,
        "epochs": 2,
    }
    history = fc.train(model, pool, cfg, tmp_path, 0, False)
    assert history[-1]["updates"] == 4
    with pytest.raises(ValueError, match="changed"):
        fc.train(model, pool, {**cfg, "backbone": "resnet34"}, tmp_path, 0, True)


def test_five_task_test_counts_and_old_new_confusions():
    labels = torch.arange(10).repeat_interleave(1000)
    pred = labels.clone()
    pred[:100] = 8
    pred[-200:] = 7
    pred[4000:4500] = 5
    scores, hits = fc.evaluate(nn.Identity(), torch.eye(10)[pred], labels, 0, dataset="cifar10")
    assert hits == [1900, 2000, 1500, 2000, 1800]
    assert scores["by_task"] == [95, 100, 75, 100, 90]
    assert scores["old_to_new"] == 1.25 and scores["new_to_old"] == 10
    assert scores["old"] == 92.5 and scores["new"] == 90
    assert scores["n"] == 10000 and scores["top1"] == 92


@pytest.mark.parametrize(
    "name, classes, blocks",
    [
        ("resnet18", 10, [2, 2, 2, 2]),
        ("resnet34", 100, [3, 4, 6, 3]),
    ],
)
def test_classifier_uses_cifar_stem_and_requested_depth(name, classes, blocks):
    pytest.importorskip("torchvision")
    net = fc.new_classifier(0, backbone=name, classes=classes).eval()
    assert net.conv1.kernel_size == (3, 3) and net.conv1.stride == (1, 1)
    assert isinstance(net.maxpool, nn.Identity)
    assert [len(getattr(net, f"layer{i}")) for i in range(1, 5)] == blocks
    with torch.no_grad():
        assert net(torch.zeros(2, 3, 32, 32)).shape == (2, classes)
