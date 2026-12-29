"""Checks for the two separate single-seed transfer tables."""

import json

import pytest

from experiments.dual_apr.transfer_report import (
    APR_COMMIT,
    check_fresh,
    check_snapshot,
    counts,
    digest,
)


@pytest.mark.parametrize("tasks", [5, 10])
def test_task_counts(tasks):
    size = 10000 // tasks
    rows = [[size - j for j in range(i + 1)] for i in range(tasks)]
    assert counts(rows, tasks) == 10000 - sum(range(tasks))
    with pytest.raises(ValueError):
        counts(rows[:-1], tasks)
    rows[-1][0] += 1
    with pytest.raises(ValueError):
        counts(rows, tasks)


@pytest.mark.parametrize("tasks", [5, 10])
def test_check_fresh(tasks):
    correct = list(range(800, 800 + tasks))
    fresh = {
        "history": [{"epoch": i, "updates": i * 5000} for i in range(1, 31)],
        "hits": correct.copy(),
        "metrics": {
            "n": 10000,
            "correct": sum(correct),
            "by_task": [c * tasks / 100 for c in correct],
        },
    }
    check_fresh(fresh, tasks)
    fresh["hits"].reverse()
    with pytest.raises(ValueError, match="task counts"):
        check_fresh(fresh, tasks)
    fresh["hits"].reverse()
    fresh["history"][3]["updates"] -= 1
    with pytest.raises(ValueError, match="history"):
        check_fresh(fresh, tasks)


def test_check_snapshot(tmp_path):
    path = tmp_path / "initial.pt"
    path.write_bytes(b"initial")
    run = {
        "commit": APR_COMMIT,
        "dataset": "cifar10",
        "backbone": "resnet18",
        "order": list(range(10)),
        "seed": 0,
        "hits": {"Linear": [[1750], [1754, 1840]]},
    }
    sidecar = dict(run, task=1, hits={"Linear": [[1750]]}, sha256=digest(path))
    path.with_suffix(".json").write_text(json.dumps(sidecar))
    check_snapshot(path, run, 1)
    with pytest.raises(ValueError, match="identity"):
        check_snapshot(path, {**run, "backbone": "resnet34"}, 1)
    run["hits"]["Linear"][0][0] += 1
    with pytest.raises(ValueError, match="counts"):
        check_snapshot(path, run, 1)
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="trained snapshot"):
        check_snapshot(path, run, 1)
