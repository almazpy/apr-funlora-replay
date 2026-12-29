import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from experiments.dual_apr import fun_official as fun
from experiments.dual_apr.data import CIFAR10
from experiments.dual_apr.fun_audit import audit, samples


def test_arrival_order_and_single_class_training(monkeypatch):
    def read(root, split):
        labels = np.tile(np.arange(10), 3 if split == "train" else 2)
        images = np.broadcast_to(labels[:, None, None, None], (len(labels), 3, 32, 32))
        return images.astype(np.uint8), labels

    monkeypatch.setattr(CIFAR10, "_read", staticmethod(read))
    ds = CIFAR10(None, 0, "cpu")
    assert ds.order == [4, 2, 7, 6, 0, 3, 5, 8, 9, 1]
    assert CIFAR10(None, 1000, "cpu").order == np.random.RandomState(2993).permutation(10).tolist()
    for t in range(1, 6):
        x, y = ds.train(t)
        assert y.tolist() == [2 * t - 2] * 3 + [2 * t - 1] * 3
        assert (255 * x[:, 0, 0, 0]).round().long().tolist() == [ds.order[i] for i in y]
        assert ds.test(t)[1].bincount().tolist() == [2] * (2 * t)
    for stage in range(9):
        _, y = fun.block(ds, stage)
        assert y.tolist() == ([0] * 3 + [1] * 3 if stage == 0 else [stage + 1] * 3)
    with pytest.raises(ValueError, match="1..5"):
        ds.test(6)


def test_cifar10_files_verified_before_unpickling(tmp_path):
    folder = tmp_path / "cifar-10-batches-py"
    folder.mkdir()
    (folder / "data_batch_1").write_bytes(b"wrong data")
    with pytest.raises(ValueError, match="CIFAR-10 checksum"):
        CIFAR10(tmp_path, device="cpu")


def test_cifar10_noise_matches_ordinary_pool_across_solvers():
    primary = torch.Generator().manual_seed(19)
    extra = torch.Generator().manual_seed(1000019)
    stream = fun.sampling_noise(19, 100, classes=10, size=1, primary_batches=10)
    for _ in range(10):
        for batch in range(100):
            rng = primary if batch < 10 else extra
            assert torch.equal(next(stream), torch.randn(1, 3, 32, 32, generator=rng))
    assert next(stream, None) is None


def test_pinned_cifar10_network_and_ema():
    root = Path(os.getenv("FUN_ROOT", "external/funlora"))
    if not root.is_dir():
        pytest.skip("Optional FunLoRA checkout is missing")
    model, _, cfg = fun.build(root, 0, "cpu", "cifar10")
    assert cfg["num_classes_for_params"] == 9
    assert cfg["dataset"]["first_task_num_classes"] == cfg["dataset"]["class_incr"] == 2
    assert model.last_label_in_first_task == 1
    assert sum(p.numel() for p in model.parameters()) == 35_841_679
    assert (cfg["epochs"], cfg["epochs_second"], cfg["warmup_steps"]) == (500, 300, 300)
    model.update_parameters_after_first_task()
    for stage in (1, 8):
        views = fun.ema_views(model, stage)
        assert sum(v.numel() for v in views) == 10_028 + 512
        assert model.label_emb.weight[stage + 1].data_ptr() in {v.data_ptr() for v in views}


class TinyGenerator(nn.Module):
    def __init__(self):
        super().__init__()
        self.label_emb = nn.Embedding(10, 1)
        self.coefficients = nn.Embedding(9, 1)
        self.visited = []

    def set_task_idx_of_all_modules(self, stage):
        self.stage = stage
        self.visited.append(stage)

    def get_parameters(self, stage):
        return self.parameters()

    def update_parameters_after_first_task(self):
        pass

    def forward(self, t, x, y):
        if self.training:
            return self.label_emb(y)[:, :, None, None] + self.coefficients.weight[self.stage]
        assert int(y[0]) // 2 == self.stage // 2
        return x


def test_acquisition_and_sampling_resume(tmp_path, monkeypatch):
    args = SimpleNamespace(out=tmp_path, seed=0, idle_ms=0, generate="rk4")
    identity = {
        "dataset": "cifar10",
        "seed": 0,
        "order": np.random.RandomState(1993).permutation(10).tolist(),
    }
    model = TinyGenerator()
    cfg = {
        "epochs": 1,
        "epochs_second": 1,
        "num_classes_for_params": 9,
        "ema_epoch_start": 1,
        "ema_epoch_start_second": 1,
        "ema_decay_task0": 0.5,
        "ema_decay_task2": 0.5,
        "lr": 0.01,
        "lr_second": 0.01,
        "warmup_steps": 1,
    }
    ds = SimpleNamespace(
        increment=2,
        train=lambda t: (
            torch.rand(4, 3, 2, 2),
            torch.arange(t * 2 - 2, t * 2).repeat_interleave(2),
        ),
    )
    fm = SimpleNamespace(sample_location_and_conditional_flow=lambda noise, x: (None, x, noise))
    fun.train(args, ds, model, fm, cfg, identity)
    assert model.visited == list(range(9))
    for task in range(1, 6):
        snapshot = torch.load(tmp_path / f"task{task:02d}.pt", weights_only=True)
        assert len(snapshot["stages"]) == task * 2 - 1
    fun.train(args, ds, model, fm, cfg, identity)
    assert model.visited == list(range(9))

    # Retain the full number of calls and images. Use a one-pixel fixture for CPU tests.
    def noise(seed, batches, classes, primary_batches):
        assert (seed, batches, classes, primary_batches) == (0, 100, 10, 10)
        for i in range(classes * batches):
            yield torch.full((500, 1, 1, 1), (i % 100) / 100)

    def odeint(velocity, x, times, method, options, **kwargs):
        assert len(x) == 500 and method == "rk4" and options == {"step_size": 0.2}
        for _ in range(20):
            velocity(times[0], x)
        return (x,)

    monkeypatch.setattr(fun, "sampling_noise", noise)
    monkeypatch.setitem(sys.modules, "torchdiffeq", SimpleNamespace(odeint=odeint))
    fun.generate(args, model, identity)
    assert model.visited[-5:] == [0, 2, 4, 6, 8]
    folder = tmp_path / "rk4"
    meta = json.loads((folder / "metadata.json").read_text())
    assert meta["per_class"] == 50000
    assert [(row["label"], row["task"], row["calls"]) for row in meta["classes"]] == [
        (i, i // 2 + 1, 2000) for i in range(10)
    ]
    last = folder / "class_009.pt"
    expected = torch.load(last, weights_only=True)
    assert expected.dtype == torch.uint8 and len(expected) == 50000
    meta["classes"] = meta["classes"][:9]
    fun.atomic_json(meta, folder / "metadata.json")
    fun.generate(args, model, identity)
    assert torch.equal(torch.load(last, weights_only=True), expected)
    rows = list(samples(tmp_path, identity, "rk4"))
    assert [r["cifar_class"] for r in rows] == identity["order"]
    assert sum(r["images"] for r in rows) == 500000
    meta = json.loads((folder / "metadata.json").read_text())
    meta["classes"][9]["calls"] = 200
    fun.atomic_json(meta, folder / "metadata.json")
    with pytest.raises(ValueError, match="RK4 evaluations"):
        list(samples(tmp_path, identity, "rk4"))


def test_cifar10_training_audit_accepts_five_snapshots_and_rejects_old_rows(tmp_path):
    cfg = {
        "commit": fun.COMMIT,
        "dataset": "cifar10",
        "seed": 0,
        "order": np.random.RandomState(1993).permutation(10).tolist(),
        "parameters": 35841679,
        "precision": 32,
    }
    stages = [
        {
            "stage": i,
            "epochs": 300 if i else 500,
            "updates": 12000 if i else 39500,
            "ema_start": 100 if i else 200,
            "ema_decay": 0.995 if i else 0.9995,
            "last_loss": 1.0,
        }
        for i in range(9)
    ]
    fun.atomic_json({"config": cfg, "stages": stages}, tmp_path / "train.json")
    model = {"label_emb.weight": torch.zeros(10, 3), "coef": torch.zeros(9, 4)}
    for t in range(1, 6):
        model["label_emb.weight"][2 * t - 2 : 2 * t] = t
        model["coef"][max(0, 2 * t - 3) : 2 * t - 1] = t
        snapshot = {"config": cfg, "stages": stages[: 2 * t - 1], "model": model}
        torch.save(snapshot, tmp_path / f"task{t:02d}.pt")
    config, rows = audit(tmp_path, 0)
    assert config == cfg
    assert [r["updates"] for r in rows] == [39500] + [24000] * 4
    assert [r["changed_embedding_values"] for r in rows] == [""] + [6] * 4
    assert [r["changed_coefficient_values"] for r in rows] == [""] + [8] * 4
    model["coef"][1] = -1
    torch.save(snapshot, tmp_path / "task05.pt")
    with pytest.raises(ValueError, match="unexpected rows"):
        audit(tmp_path, 0)
