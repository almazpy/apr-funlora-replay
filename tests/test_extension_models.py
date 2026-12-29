"""CPU integration tests with the optional APR checkout and local CIFAR-10 data."""

import logging
import os
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture
def apr(monkeypatch):
    root = Path(os.getenv("APR_ROOT", "external/APR-EFCIL")).expanduser().resolve()
    if not (root / "libs/datasets/icifar100.py").is_file():
        pytest.skip("APR-EFCIL has not been checked out")
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.chdir(root)
    from experiments.apr_cifar100.official import extension_models, reproduce

    cfg = reproduce.config()
    cfg.incremental.init_cls = cfg.incremental.increment = 2
    return extension_models, cfg


def test_cifar10_task_access_and_transforms(apr):
    models, cfg = apr
    root = Path(os.getenv("CIFAR10_ROOT", "~/data")).expanduser()
    if not (root / "cifar-10-batches-py/data_batch_1").is_file():
        pytest.skip("CIFAR-10 has not been extracted")
    from libs.learners.apr import APR

    logger = logging.getLogger("test_cifar10")
    data = models.make_dataset(cfg, logger, 1000, "cifar10", root)
    assert data.class_order == np.random.RandomState(2993).permutation(10).tolist()
    original = models.CIFAR10(root, train=False, download=False)
    np.testing.assert_array_equal(np.asarray(data.class_order)[data.test_targets], original.targets)
    assert data.means == (0.4914, 0.4822, 0.4465)
    assert data.stds == (0.2470, 0.2435, 0.2616)
    learner = APR(cfg, models.make_net(cfg, "resnet18", 1000), data, logger, None, "cpu")
    assert learner.increments == [2] * 5
    for old in range(0, 10, 2):
        train = data.draw_dataset(old, 2, "train")
        train.check_old_data(old)
        np.testing.assert_array_equal(
            train.labels[train.indices], np.arange(old, old + 2).repeat(5000)
        )
        test = data.draw_dataset(old + 2, 0, "test")
        np.testing.assert_array_equal(test.labels[test.indices], np.arange(old + 2).repeat(1000))

    # Test preprocessing must use CIFAR-10 statistics, including after remapping.
    img, label, _ = test[0]
    raw = torch.from_numpy(data.test_data[test.indices[0]]).permute(2, 0, 1).float() / 255
    mean = torch.tensor(data.means)[:, None, None]
    expected = (raw - mean) / torch.tensor(data.stds)[:, None, None]
    torch.testing.assert_close(img, expected)
    assert label == 0
    for mode in ("train", "apr", "adcapr", "replay"):
        subset = data.draw_dataset(2, 2, mode)
        subset.check_old_data(2)
        img, label, params = subset[0]
        assert img.shape == (3, 32, 32) and torch.isfinite(img).all()
        assert label == 2
        assert bool(params) == (mode in ("apr", "adcapr"))


def test_cifar100_delegates_to_upstream(apr, monkeypatch):
    models, cfg = apr
    cfg.incremental.init_cls = cfg.incremental.increment = 10
    log = logging.getLogger("test_cifar100")
    monkeypatch.setattr(
        models, "build_dataset", lambda cfg, logger, clsseed: (cfg, logger, clsseed)
    )
    assert models.make_dataset(cfg, log, 2000, "cifar100", None) == (cfg, log, 3993)
    with pytest.raises(ValueError, match="dataset"):
        models.make_dataset(cfg, log, 0, "unknown", None)


@pytest.mark.parametrize("name,depths", [("resnet18", [2, 2, 2, 2]), ("resnet34", [3, 4, 6, 3])])
def test_seeded_backbone_and_split_cosine_head(apr, name, depths):
    from libs.nets.cos_net import SplitCosNet

    models, cfg = apr
    net = models.make_net(cfg, name, 7)
    assert isinstance(net, SplitCosNet) and net.fc is None
    assert [len(stage) for stage in net.net.stages] == depths
    assert net.net.out_dim == 512 and all(p.device.type == "cpu" for p in net.parameters())
    stem = net.net.stem.weight.detach().clone()
    net.update_fc(2, 0)
    first = net.fc.weight.detach().clone()
    net.update_fc(4, 1)
    torch.testing.assert_close(net.fc.fc1.weight, first)
    out = net.eval()(torch.randn(2, 3, 32, 32))
    assert out["features"].shape == (2, 512)
    assert out["logits"].shape == (2, 4)
    out["logits"].sum().backward()
    assert net.net.stem.weight.grad.abs().sum() > 0
    torch.testing.assert_close(models.make_net(cfg, name, 7).net.stem.weight, stem)
    assert not torch.equal(models.make_net(cfg, name, 8).net.stem.weight, stem)
    with pytest.raises(ValueError, match="backbone"):
        models.make_net(cfg, "unknown", 7)
