import hashlib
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
from experiments.dual_apr.fun_audit import audit, samples


def test_author_64px_network_scaled_to_200_classes():
    root = Path(os.getenv("FUN_ROOT", "external/funlora"))
    if not root.is_dir():
        pytest.skip("Optional FunLoRA checkout is missing")
    model, _, cfg = fun.build(root, 0, "cpu", "tinyimagenet")
    assert cfg["dataset"]["num_classes"] == 200
    assert cfg["num_classes_for_params"] == 181
    assert (cfg["h"], cfg["w"], cfg["dim"]) == (64, 64, 12288)
    assert (cfg["epochs"], cfg["epochs_second"], cfg["warmup_steps"]) == (250, 200, 300)
    assert cfg["load_pretrained_model"] == cfg["resume_first_task_ckpt"] == 0
    assert model.last_label_in_first_task == 19
    assert sum(p.numel() for p in model.parameters()) == 92_109_031
    model.update_parameters_after_first_task()
    for stage in (1, 180):
        views = fun.ema_views(model, stage)
        assert sum(v.numel() for v in views) == 13652 + 512
        assert model.label_emb.weight[stage + 19].data_ptr() in {v.data_ptr() for v in views}


class ToyFlow(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([1.7, -2.3], dtype=torch.float64))
        self.sizes = []

    def forward(self, t, x, y):
        self.sizes.append(len(y))
        return x * self.weight[0] + (t + y[:, None, None, None]) * self.weight[1]


def test_accumulation_matches_full_batch_including_116_image_tail(monkeypatch):
    clip = nn.utils.clip_grad_norm_
    clips = []

    def counted_clip(params, max_norm):
        clips.append(max_norm)
        return clip(params, max_norm)

    monkeypatch.setattr(nn.utils, "clip_grad_norm_", counted_clip)

    def run(microbatch):
        clips.clear()
        torch.manual_seed(1)
        model = ToyFlow()
        optimizer = torch.optim.Adam(model.parameters(), lr=0.1)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda i: 1 / (1 + i))
        averages = [model.weight.detach().clone()]
        x = torch.randn(500, 3, 2, 2, dtype=torch.float64)
        y = torch.arange(500) % 4
        fm = SimpleNamespace(
            sample_location_and_conditional_flow=lambda noise, x: (x[:, :1, :1, :1], noise, x)
        )
        loss = fun.epoch_step(
            model,
            fm,
            x,
            y,
            torch.Generator().manual_seed(5),
            list(model.parameters()),
            [model.weight.detach()],
            averages,
            0.995,
            optimizer,
            scheduler,
            0,
            microbatch=microbatch,
        )
        assert scheduler.last_epoch == 4
        assert optimizer.state[model.weight]["step"] == 4
        assert clips == [1.0] * 4
        assert sum(model.sizes) == 500 and max(model.sizes) == microbatch
        assert model.sizes[-1] == 116 % microbatch
        return (
            loss,
            model.weight,
            model.weight.grad,
            averages[0],
            optimizer.state[model.weight]["exp_avg"],
        )

    expected = run(128)
    for size in (16, 32):
        torch.testing.assert_close(run(size), expected, rtol=1e-11, atol=1e-12)


def test_tiny_noise_keeps_first_500_draws_per_class():
    assert fun.pool_size("tinyimagenet", "rk4") == (2500, 50)
    assert fun.pool_size("tinyimagenet", "dopri5") == (500, 50)
    ordinary = fun.sampling_noise(7, 10, classes=2, size=1, primary_batches=10, side=64)
    enlarged = fun.sampling_noise(7, 50, classes=2, size=1, primary_batches=10, side=64)
    for _ in range(2):
        for i in range(50):
            image = next(enlarged)
            assert image.shape == (1, 3, 64, 64)
            if i < 10:
                assert torch.equal(image, next(ordinary))


def identity():
    return {
        "seed": 0,
        "dataset": "tinyimagenet",
        "preset": "imagenet100_blurred_64",
        "commit": fun.COMMIT,
        "effective_batch": 128,
        "microbatch": 32,
        "image_size": 64,
        "precision": 32,
        "parameters": 92109031,
        "order": np.random.RandomState(1993).permutation(200).tolist(),
    }


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.label_emb = nn.Embedding(200, 2)
        self.coef = nn.Embedding(181, 2)

    def set_task_idx_of_all_modules(self, stage):
        self.stage = stage

    def update_parameters_after_first_task(self):
        pass

    def get_parameters(self, stage):
        return self.parameters()

    def forward(self, t, x, y):
        assert self.stage == 180 and (y == 199).all()
        if self.training:
            return self.label_emb(y)[:, 0, None, None, None] + self.coef.weight[self.stage, 0]
        return x


def test_resume_last_class_and_audit_all_acquisitions(tmp_path):
    cfg = identity()
    model = TinyModel()
    history = []
    for i in range(180):
        history.append(
            {
                "stage": i,
                "epochs": 200 if i else 250,
                "updates": 800 if i else 19750,
                "ema_start": 100,
                "ema_decay": 0.995 if i else 0.9995,
                "last_loss": 0.25,
            }
        )
        with torch.no_grad():
            model.label_emb.weight[i + 19] += 0.5
            model.coef.weight[i] += 0.5
        state = {"config": cfg, "stages": history, "model": model.state_dict()}
        if i % 20 == 0:
            torch.save(state, tmp_path / f"task{1 + i // 20:02d}.pt")
    torch.save(state, tmp_path / "resume.pt")

    def train_class(c):
        assert c == 199
        return torch.zeros(500, 3, 1, 1), torch.full((500,), c)

    ds = SimpleNamespace(increment=20, train_class=train_class)
    fm = SimpleNamespace(sample_location_and_conditional_flow=lambda z, x: (z[:, 0, 0, 0], z, x))
    args = SimpleNamespace(out=tmp_path, seed=0, idle_ms=0)
    schedule = {
        "num_classes_for_params": 181,
        "epochs_second": 200,
        "ema_epoch_start_second": 100,
        "ema_decay_task2": 0.995,
        "lr_second": 0.01,
        "warmup_steps": 300,
    }
    fun.train(args, ds, model, fm, schedule, cfg)
    _, rows = audit(tmp_path, 0)
    assert [r["updates"] for r in rows] == [19750] + [16000] * 9
    assert sum(r["updates"] for r in rows) == 163750
    with pytest.raises(ValueError, match="checkpoint mismatch"):
        fun.train(args, ds, model, fm, schedule, {**cfg, "microbatch": 16})


def test_rk4_resume_writes_2500_images_per_class_and_checks_call_count(tmp_path, monkeypatch):
    cfg = identity()
    model = TinyModel()
    for t in range(1, 11):
        torch.save(
            {"config": cfg, "model": model.state_dict(), "stages": [None] * (1 + 20 * (t - 1))},
            tmp_path / f"task{t:02d}.pt",
        )
    folder = tmp_path / "rk4"
    folder.mkdir()
    classes = []
    for i in range(199):
        payload = bytes([i])
        (folder / f"class_{i:03d}.pt").write_bytes(payload)
        classes.append(
            {
                "label": i,
                "task": i // 20 + 1,
                "calls": 1000,
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
    meta = {
        **cfg,
        "per_class": 2500,
        "sample_batch": 50,
        "solver": "rk4",
        "atol": 1e-4,
        "rtol": 1e-4,
        "step_size": 0.2,
        "extra_seed": 1000000,
        "classes": classes,
    }
    fun.atomic_json(meta, folder / "metadata.json")

    def noise(seed, batches, classes, primary_batches, size, side):
        assert (seed, batches, classes, primary_batches, size, side) == (0, 50, 200, 10, 50, 64)
        for _ in range(batches * classes):
            yield torch.zeros(1).expand(size, 3, side, side)

    def odeint(velocity, x, times, method, options, **kwargs):
        assert len(x) == 50 and method == "rk4" and options == {"step_size": 0.2}
        for _ in range(20):
            velocity(times[0], x)
        return (x,)

    monkeypatch.setattr(fun, "sampling_noise", noise)
    monkeypatch.setitem(sys.modules, "torchdiffeq", SimpleNamespace(odeint=odeint))
    fun.generate(SimpleNamespace(generate="rk4", seed=0, out=tmp_path, idle_ms=0), model, cfg)
    actual = torch.load(folder / "class_199.pt", weights_only=True)
    assert actual.shape == (2500, 3, 64, 64) and actual.dtype == torch.uint8
    rows = list(samples(tmp_path, cfg, "rk4"))
    assert len(rows) == 200 and rows[-1]["calls"] == 1000
    assert sum(r["images"] for r in rows) == 500000
    meta = json.loads((folder / "metadata.json").read_text())
    meta["classes"][-1]["calls"] -= 1
    fun.atomic_json(meta, folder / "metadata.json")
    with pytest.raises(ValueError, match="RK4 evaluations"):
        list(samples(tmp_path, cfg, "rk4"))
