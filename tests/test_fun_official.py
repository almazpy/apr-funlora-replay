import hashlib
import json

import pytest
import torch
from torch import nn

from experiments.dual_apr.fun_official import COMMIT, block, ema_views, quantize
from experiments.dual_apr.official_replay import official_pool, validate_inputs


class Dataset:
    def train(self, t):
        y = torch.arange((t - 1) * 10, t * 10).repeat_interleave(2)
        return y.float() / 100, y


def test_arrival_order_mapping_uses_one_new_class():
    ds = Dataset()
    assert torch.equal(block(ds, 0)[1], ds.train(1)[1])
    for stage in range(1, 91):
        x, y = block(ds, stage)
        assert y.tolist() == [stage + 9] * 2
        torch.testing.assert_close(x, y.float() / 50 - 1)


def test_ema_updates_only_current_embedding_and_adapter():
    model = nn.Module()
    model.label_emb = nn.Embedding(100, 2)
    model.lora = nn.Embedding(91, 3)
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(0)
    for p in ema_views(model, 90):
        p.add_(1)
    assert model.label_emb.weight.nonzero()[:, 0].tolist() == [99, 99]
    assert model.lora.weight.nonzero()[:, 0].tolist() == [90, 90, 90]
    model.unexpected = nn.Linear(3, 3)
    with pytest.raises(ValueError, match="unfrozen"):
        ema_views(model, 1)


def test_official_quantization_pool_at_arrival_only(tmp_path):
    assert quantize(torch.tensor([-1.0, 0.0, 1.0, 2.0])).tolist() == [0, 128, 255, 255]
    meta = {"per_class": 2, "classes": []}
    for c in range(10):
        path = tmp_path / f"class_{c:03d}.pt"
        torch.save(torch.full((2, 3, 32, 32), c, dtype=torch.uint8), path)
        meta["classes"].append({"sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
    x, y = official_pool(tmp_path, meta, 1, device="cpu")
    assert torch.equal(y, torch.arange(10).repeat_interleave(2))
    torch.testing.assert_close(x[:, 0, 0, 0], y.float() / 255)
    meta["classes"][0]["sha256"] = "mismatched"
    with pytest.raises(ValueError, match="checksum"):
        official_pool(tmp_path, meta, 1, device="cpu")


def test_reject_inconsistent_official_protocol():
    init = {"task": 1, "seed": 0, "order": list(range(100)), "sha256": "initial"}
    ref = {
        "mode": "apr",
        "init": "initial",
        "order": init["order"],
        "seed": 0,
        "clsseed": 1993,
        "tasks": [{"updates": n} for n in [15800] + [15700] * 9],
    }
    meta = {
        "seed": 0,
        "order": init["order"],
        "solver": "rk4",
        "per_class": 5000,
        "commit": COMMIT,
        "classes": [{"label": c, "task": 1 + c // 10} for c in range(100)],
    }
    validate_inputs(ref, init, meta, 0)
    with pytest.raises(ValueError, match="unmatched"):
        validate_inputs(ref, init, {**meta, "per_class": 500}, 0)
    meta["classes"][11]["task"] = 3
    with pytest.raises(ValueError, match="unmatched"):
        validate_inputs(ref, init, meta, 0)


def test_rk4_subset_has_identical_noise_to_ordinary_for_every_class():
    from experiments.dual_apr.fun_official import sampling_noise

    gen = torch.Generator().manual_seed(123)
    ordinary = list(sampling_noise(123, 1, classes=5, size=2))
    resample = list(sampling_noise(123, 10, classes=5, size=2))
    for c, batch in enumerate(ordinary):
        # Exact RNG consumption of the original sequential DOPRI5 implementation.
        assert torch.equal(batch, torch.randn(2, 3, 32, 32, generator=gen))
        assert torch.equal(batch, resample[10 * c])
    assert len({batch.numpy().tobytes() for batch in resample}) == 50


def test_acquisition_audit_rejects_drift_or_shared_updates():
    from experiments.dual_apr.fun_audit import changes

    previous = {
        "label_emb.weight": torch.zeros(100, 2),
        "adapter": torch.zeros(91, 3),
        "conv.weight": torch.zeros(4, 3, 3, 3),
    }
    current = {k: v.clone() for k, v in previous.items()}
    current["label_emb.weight"][90:] += 1
    current["adapter"][81:] += 1
    assert changes(previous, current, 10) == {"embedding": 20, "coefficient": 30}
    current["adapter"][80] += 1
    with pytest.raises(ValueError, match="unexpected rows"):
        changes(previous, current, 10)
    current["adapter"][80].zero_()
    current["conv.weight"].add_(1)
    with pytest.raises(ValueError, match="shared tensor"):
        changes(previous, current, 10)


def test_sampling_audit_rechecks_files_after_transfer(tmp_path):
    from experiments.dual_apr.fun_audit import samples

    cfg = {"seed": 2000, "order": list(range(100))}
    folder = tmp_path / "dopri5"
    folder.mkdir()
    classes = []
    for label in range(100):
        payload = bytes([label])
        (folder / f"class_{label:03d}.pt").write_bytes(payload)
        classes.append(
            {
                "label": label,
                "task": 1 + label // 10,
                "calls": 98,
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
    meta = dict(**cfg, per_class=500, solver="dopri5", atol=1e-4, rtol=1e-4, classes=classes)
    (folder / "metadata.json").write_text(json.dumps(meta))
    assert len(list(samples(tmp_path, cfg, "dopri5"))) == 100
    (folder / "class_094.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum .*class_094"):
        list(samples(tmp_path, cfg, "dopri5"))
