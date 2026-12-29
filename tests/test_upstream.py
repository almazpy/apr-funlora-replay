"""CPU checks against the optional external author checkouts, without a dataset."""

import os
from pathlib import Path

import pytest
import torch
from torch import nn


def upstream(variable, name):
    root = Path(os.getenv(variable, f"external/{name}")).resolve()
    if not root.is_dir():
        pytest.skip(f"{name} has not been checked out")
    return root


def test_funlora_author_network_cpu():
    from experiments.dual_apr.fun_official import build

    model, _, _ = build(upstream("FUN_ROOT", "funlora"), 0, "cpu")
    assert model.params_per_class_count == 10028
    assert model.label_emb.weight.shape == (100, 512)


class TinyNet(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.head = nn.Linear(4, classes)

    def forward(self, x):
        return {"features": x, "logits": self.head(x)}


def test_apr_step_matches_upstream_loss_and_gradients(monkeypatch):
    root = upstream("APR_ROOT", "APR-EFCIL")
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.chdir(root)

    from experiments.apr_cifar100.official import reproduce, steps
    from experiments.dual_apr.official_replay import learner_type

    torch.manual_seed(0)
    cfg = reproduce.config()
    steps.validate_cfg(cfg)
    model = object.__new__(steps.ScheduledAPR)
    model._cfg = cfg
    model._known_classes = 10
    model._old_net = TinyNet(10).requires_grad_(False)
    model._net = TinyNet(20)
    model._prototypes = [{"proto": torch.randn(4), "cov": torch.eye(4)} for _ in range(10)]
    params = list(model._net.parameters())
    x, y = torch.randn(8, 4), torch.arange(8) + 10
    px, py, noise = torch.randn(64, 4), torch.arange(64) % 10, torch.randn(64, 4)

    step = model.step_class(model, params)
    values, pseudo = step([x, y, px, py, noise], capture=False)
    full = torch.cat((x, pseudo))
    terms = model._loss(full, torch.cat((y, py)), model._net(full), 1)
    torch.testing.assert_close(values[:2], torch.stack([terms["loss_cls"], terms["loss_kd"]]))
    grads = torch.autograd.grad(sum(terms.values()), params)
    for p, expected in zip(params, grads, strict=True):
        torch.testing.assert_close(p.grad, expected)
    generated = torch.randn_like(x)
    labels = torch.arange(8)
    replay = learner_type(steps).step_class(model, params)
    augmented, shared = replay([x, y, px, py, noise, generated, labels], capture=False)
    torch.testing.assert_close(pseudo, shared)
    torch.testing.assert_close(values[:2], augmented[:2])
    torch.testing.assert_close(
        augmented[2], nn.functional.cross_entropy(model._net(generated)["logits"], labels)
    )


def test_baseline_resume_preserves_task_records_and_rejects_corruption(monkeypatch, tmp_path):
    """Exercise checkpoint and metric I/O on CPU, replacing optimization with a fixed score."""
    import json
    import logging
    from types import SimpleNamespace

    root = upstream("APR_ROOT", "APR-EFCIL")
    monkeypatch.syspath_prepend(str(root))
    monkeypatch.chdir(root)
    from experiments.apr_cifar100.official import baseline, reproduce

    class TinyEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = SimpleNamespace(out_dim=512)
            self.layer = nn.Linear(2, 2)

        def update_fc(self, *_):
            pass

    seen = []

    class CPUReference(baseline.ScheduledAPR):
        def __init__(self, cfg, net, dataset, log, ckpt, device):
            super().__init__(cfg, net, dataset, log, ckpt, "cpu")

        def _run_task(self, i, count):
            assert self._known_classes == i * count
            seen.append(i + 1)
            self._known_classes += count
            self.updates, self.history = 15700, []
            for key in self._acc_matrix:
                self._acc_matrix[key][i, : i + 1] = 0.625
                self._acc_list[key][i] = 0.625

    dataset = SimpleNamespace(class_order=list(range(100)), num_classes=100)
    log = logging.getLogger("test_apr")
    monkeypatch.setattr(baseline, "ScheduledAPR", CPUReference)
    monkeypatch.setattr(baseline, "build_dataset", lambda *args, **kw: dataset)
    monkeypatch.setattr(baseline, "build_net", lambda cfg: TinyEncoder())
    monkeypatch.setattr(baseline, "seed_everything", lambda seed: None)
    monkeypatch.setattr(reproduce, "check_space", lambda folder: None)
    monkeypatch.setattr(reproduce, "rng", dict)
    monkeypatch.setattr(reproduce, "restore_rnd", lambda state: None)
    for method in (
        "reset_peak_memory_stats",
        "synchronize",
        "max_memory_allocated",
        "get_device_name",
    ):
        monkeypatch.setattr(torch.cuda, method, lambda: 0)

    initial = CPUReference(reproduce.config(), TinyEncoder(), dataset, log, None, "cpu")
    initial._run_task(0, 10)
    (tmp_path / "initial").mkdir()
    reproduce.save_state(initial, tmp_path / "initial/seed0.pt", 0, 1, 0)
    args = SimpleNamespace(root=tmp_path, stop=2, eager=False)
    baseline.run(args, 0, log)
    args.stop = 10
    baseline.run(args, 0, log)
    folder = tmp_path / "apr/seed0"
    metrics = json.loads((folder / "metrics.json").read_text())
    assert seen == list(range(1, 11))
    assert [t["updates"] for t in metrics["tasks"]] == [15800] + [15700] * 9
    assert metrics["hits"]["Linear"] == [[625] * i for i in seen]
    (folder / "T10.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        baseline.run(args, 0, log)
