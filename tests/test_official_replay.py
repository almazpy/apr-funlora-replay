import pytest
import torch
from torch.nn import functional as F

from experiments.dual_apr.official_replay import Replay, losses


def test_replay_balances_and_preserves_global_rng_including_tail_batch():
    y = torch.arange(20).repeat_interleave(2)
    x = (y[:, None, None, None].float() / 20).expand(-1, 3, 32, 32).clone()
    before = torch.random.get_rng_state()
    runs = [Replay(x, y, 1001, [0.5] * 3, [0.25] * 3) for _ in range(2)]
    for size in (32, 8):
        views, labels = runs[0].draw(size)
        torch.testing.assert_close((views, labels), runs[1].draw(size))
        assert labels.bincount(minlength=20).max() - labels.bincount(minlength=20).min() == 1
        expected = (labels.float() / 20 - 0.5) / 0.25
        torch.testing.assert_close(views, expected[:, None, None, None].expand_as(views))
    assert runs[0].draws == 40
    assert torch.equal(before, torch.random.get_rng_state())


@pytest.mark.parametrize("size", [8, 32])
def test_official_apr_losses_preserve_real_and_pseudo_rows(size):
    logits = torch.randn(2 * size + 64, 20, requires_grad=True)
    teacher = torch.randn(size + 64, 10)
    y = torch.arange(size) % 10 + 10
    synthetic = torch.arange(size) % 20

    def kd(student, target):
        return -(F.log_softmax(student / 2, dim=1) * F.softmax(target / 2, dim=1)).sum() / len(
            target
        )

    ce, distilled, replay = losses(logits, teacher, y, synthetic, kd)
    torch.testing.assert_close(ce, F.cross_entropy(logits[:size, 10:], y - 10))
    torch.testing.assert_close(distilled, 10 * kd(logits[:-size, :10], teacher))
    torch.testing.assert_close(replay, F.cross_entropy(logits[-size:], synthetic))
    (ce + distilled + replay).backward()
    assert not logits.grad[size:-size, 10:].any()  # pseudo images supply only old-class KD
    torch.testing.assert_close(
        logits.grad[-size:], (logits.detach()[-size:].softmax(1) - F.one_hot(synthetic, 20)) / size
    )


def test_replay_step_keeps_teacher_and_attack_independent_of_generated_inputs():
    from types import SimpleNamespace

    from experiments.dual_apr.official_replay import step_type

    real = torch.randn(3, 4)
    px = torch.randn(5, 4)
    gen = torch.randn(3, 4)
    mu, noise = torch.randn(2, 4), torch.randn(5, 4)
    py = torch.tensor([1, 1, 0, 0, 1])
    student = torch.nn.Linear(4, 4)
    teacher = torch.nn.Linear(4, 2)
    pseudo = px + 0.5
    expected = torch.cat([real, pseudo])

    def old(x):
        assert not torch.is_grad_enabled()
        torch.testing.assert_close(x, expected)
        return {"logits": teacher(x)}

    def attack(model, x, targets):
        assert model is old
        torch.testing.assert_close(x, px)
        torch.testing.assert_close(targets, mu[py] + 2 * noise)
        return pseudo, torch.tensor(7.0)

    def current(x):
        torch.testing.assert_close(x, torch.cat([expected, gen]))
        return {"logits": student(x)}

    step = step_type(SimpleNamespace(Step=object, four_steps=attack))()
    step.old, step.net, step.mu, step.radius = old, current, mu, 2.0
    step.model = SimpleNamespace(_kd_loss=F.mse_loss)
    stats, inputs = step.core(
        real, torch.tensor([2, 3, 2]), px, py, noise, gen, torch.tensor([1, 0, 3])
    )
    assert not stats.requires_grad and stats[-1] == 7
    assert torch.equal(inputs, pseudo)
    assert student.weight.grad.norm() > 0
    assert teacher.weight.grad is None
