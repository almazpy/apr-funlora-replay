"""CPU checks for the CIFAR ViT and the optional APR integration."""

import logging
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

pytest.importorskip("torchvision")


def test_standalone_vit():
    from experiments.apr_cifar100.official.vit import make_vit

    model = make_vit()
    assert (model.image_size, model.patch_size, model.seq_length) == (32, 4, 65)
    assert model.class_token.shape == (1, 1, 384)
    assert len(model.encoder.layers) == 6
    assert all(block.self_attention.num_heads == 6 for block in model.encoder.layers)
    assert model.mlp_dim == 4 * model.hidden_dim == 1536
    assert model.attention_dropout == model.dropout == 0
    assert sum(p.numel() for p in model.parameters()) == 10_730_212
    assert isinstance(model.heads.head, nn.Linear)
    logits = model(torch.randn(2, 3, 32, 32))
    assert logits.shape == (2, 100)
    nn.functional.cross_entropy(logits, torch.tensor([2, 7])).backward()
    assert model.heads.head.weight.grad.abs().sum() > 0
    assert make_vit(num_classes=10).heads.head.out_features == 10


@pytest.fixture
def apr(monkeypatch):
    root = Path(os.getenv("APR_ROOT", "external/APR-EFCIL")).expanduser().resolve()
    if not (root / "libs/learners/apr.py").is_file():
        pytest.skip("APR-EFCIL has not been checked out")
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.chdir(root)
    from experiments.apr_cifar100.official import extension_models, reproduce

    return extension_models, reproduce.config()


def test_apr_vit_matches_standalone_encoder(apr):
    from libs.nets.cos_net import SplitCosNet

    from experiments.apr_cifar100.official.vit import make_vit

    models, cfg = apr
    cfg.net.backbone_type = "vit"
    net = models.make_net(cfg, "vit", seed=7)
    assert isinstance(net, SplitCosNet) and net.fc is None
    assert net.net.out_dim == 384 and isinstance(net.net.vit.heads, nn.Identity)
    torch.manual_seed(7)
    reference = make_vit()
    reference.heads = nn.Identity()
    images = torch.randn(3, 3, 32, 32)
    with torch.no_grad():
        features = net.net(images)["features"]
        assert features.shape == (3, 384)
        torch.testing.assert_close(features, reference(images))


def test_apr_vit_incremental_features_and_gradients(apr):
    from libs.learners.apr import APR

    models, cfg = apr
    net = models.make_net(cfg, "vit", seed=0)
    dataset = SimpleNamespace(num_classes=100)
    learner = APR(cfg, net, dataset, logging.getLogger("vit"), None, "cpu")
    learner._before_task(10, 0)
    old_weights = net.fc.weight.detach().clone()

    # Supply a tiny pseudo batch directly, bypassing dataset selection for T2.
    learner._known_classes = 10
    cfg.apr.do_apr = False
    learner._before_task(10, 1)
    cfg.apr.do_apr = True
    torch.testing.assert_close(net.fc.fc1.weight, old_weights)
    assert not any(p.requires_grad for p in learner._old_net.parameters())
    images = torch.randn(4, 3, 32, 32)
    labels = torch.zeros(4, dtype=torch.long)
    batches = DataLoader(TensorDataset(images, labels), batch_size=2)
    features = learner._adc_inference(batches, old_net=True)
    cov = learner._compute_cov(features)
    assert features.shape == (4, 384) and cov.shape == (384, 384)
    learner._prototypes = [{"proto": features.mean(0), "cov": cov}]
    learner._apr_x_min, learner._apr_x_max = images.min(), images.max()
    pseudo, _, _ = learner._perturb(images, labels)
    assert torch.isfinite(pseudo).all() and not torch.equal(pseudo, images)

    out = net.train()(pseudo)
    assert out["logits"].shape == (4, 20)
    nn.functional.cross_entropy(out["logits"], labels).backward()
    assert net.net.vit.conv_proj.weight.grad.abs().sum() > 0
    assert net.net.vit.class_token.grad.abs().sum() > 0


def test_tinyimagenet_uses_apr_dataset(apr, monkeypatch):
    models, cfg = apr
    cfg.data.type = "TinyImageNet"
    logger = logging.getLogger("tinyimagenet")
    monkeypatch.setattr(
        models, "build_dataset", lambda cfg, logger, clsseed: (cfg, logger, clsseed)
    )
    assert models.make_dataset(cfg, logger, 1000, "tinyimagenet", None) == (cfg, logger, 2993)
