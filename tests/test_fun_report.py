import csv
import json

import numpy as np
import pytest

from experiments.dual_apr.fun_classifier import protocol
from experiments.dual_apr.fun_report import HEADS, publish


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def classifier(seed, rate, repeat=1, solver="dopri5"):
    count = 5000 if solver == "rk4" and repeat == 1 else 500
    order = np.random.RandomState(seed + 1993).permutation(100).tolist()
    meta = {"seed": seed, "order": order, "per_class": count}
    cfg = protocol(meta, seed, order, repeat)
    updates = 30 * count * repeat
    return {
        "config": dict(cfg, solver=solver, sha256_uint8="a" * 64),
        "history": [{"updates": i * count * repeat} for i in range(1, 31)],
        "real_train_examples": 0,
        "synthetic_train_examples": 100 * updates,
        "updates": updates,
        "hits": [rate * 10] * 10,
        "metrics": {
            "n": 10000,
            "by_task": [rate] * 10,
            "new": rate,
            "old": rate,
            "correct": rate * 100,
            "top1": rate,
        },
    }


def replay(solver="dopri5", stages=10):
    return {
        "generator": solver,
        "per_class": 500 if solver == "dopri5" else 5000,
        "seed": 0,
        "order": np.random.RandomState(1993).permutation(100).tolist(),
        "init": "shared",
        "generator_sha256": "generator",
        "apr_commit": "32053f6b56c36b5b3588b5bab0ce12c2638a55f5",
        "replay_ce": 1,
        "replay_per_real": 1,
        "reference_hits": {h: [[500] * i for i in range(1, 11)] for h in HEADS},
        "hits": {h: [[500]] + [[530] * i for i in range(2, stages + 1)] for h in HEADS},
        "tasks": [{"updates": 15800}]
        + [
            {
                "task": i,
                "replay_seed": (i - 1) * 1000 + 1,
                "rng_match": {"cpu": True, "gpu": True},
                "updates": 15700,
                "real_examples": 500000,
                "replay_examples": 500000,
                "pseudo_examples": 64 * 15700,
                "losses": [[]] * 100,
            }
            for i in range(2, stages + 1)
        ],
    }


def test_intersect_seeds_and_keep_t10_only_for_fresh_classifier(tmp_path):
    out = tmp_path / "reports"
    save(tmp_path / "fun_s0/ordinary/result.json", classifier(0, 42))
    save(tmp_path / "fun_s1000/ordinary/result.json", classifier(1000, 46))
    save(tmp_path / "fun_s1000/repeat/result.json", classifier(1000, 47, 10))
    save(tmp_path / "fun_s1000/resample/result.json", classifier(1000, 51, 1, "rk4"))
    save(tmp_path / "fun_s1000/rk4_repeat/result.json", classifier(1000, 48, 10, "rk4"))
    save(tmp_path / "fun_s2000/repeat/result.json", classifier(2000, 52, 10))
    summary = {(r["trial"], r["minus"]): r for r in publish(tmp_path, out)}
    a = summary["ordinary", ""]
    assert (a["n"], a["mean"], a["sample_sd"]) == (2, 44, 2.8284)
    b = summary["repeat", "ordinary"]
    assert (b["n"], b["mean"], b["sample_sd"], b["unit"]) == (1, 1, "", "pt")
    assert (b["seed_0"], b["seed_1000"], b["seed_2000"]) == ("", 1, "")
    assert summary["resample", "rk4_repeat"]["mean"] == 3
    assert summary["resample", "repeat"]["mean"] == 4
    tasks = read(out / "tasks.csv")
    assert len(tasks) == 6 and all(t["task"] == "10" for t in tasks)
    assert tasks[0]["hits_t10"] == "420"


def test_partial_replay_reports_reference_only_and_deduplicates_when_complete(tmp_path):
    out = tmp_path / "reports"
    p = tmp_path / "fun_s0/apr_dopri5/seed0/metrics.json"
    save(p, replay(stages=2))
    (tmp_path / "fun_s0/repeat").mkdir()
    publish(tmp_path, out, [0])
    status = {r["trial"]: r for r in read(out / "status.csv")}
    assert status["apr_dopri5"]["state"] == status["repeat"]["state"] == "partial"
    assert status["ordinary"]["state"] == "missing"
    assert status["apr_dopri5"]["tasks"] == "2"
    assert {r["trial"] for r in read(out / "summary.csv")} == {"apr"}
    save(p, replay())
    save(tmp_path / "fun_s0/apr_rk4/seed0/metrics.json", replay("rk4"))
    summary = publish(tmp_path, out, [0])
    assert len(read(out / "tasks.csv")) == 90
    audit = read(out / "replay.csv")
    assert len(audit) == 18
    assert sum(int(r["generated"]) for r in audit) == 9_000_000
    assert all(r["cpu_rng_match"] == r["gpu_rng_match"] == "True" for r in audit)
    vs_apr = [r for r in summary if r["minus"] == "apr"]
    assert [r["mean"] for r in vs_apr if r["head"] == r["minus_head"]] == [3] * 6
    assert [r["mean"] for r in vs_apr if r["head"] != r["minus_head"]] == [3] * 2
    assert [r["mean"] for r in summary if r["minus"] == "apr_dopri5"] == [0] * 3


def test_external_reference_and_embedded_counts_must_match(tmp_path):
    out = tmp_path / "reports"
    run = replay()
    ref = {k: run[k] for k in ("seed", "order", "tasks", "init")}
    save(tmp_path / "apr/seed0/metrics.json", dict(ref, mode="apr", hits=run["reference_hits"]))
    save(tmp_path / "fun_s0/ordinary/result.json", classifier(0, 49))
    summary = publish(tmp_path, out, [0], reference=tmp_path)
    (delta,) = [r for r in summary if r["minus"] == "apr"]
    assert (delta["mean"], delta["minus_head"]) == (-1, "Mahalanobis")
    save(tmp_path / "fun_s0/apr_dopri5/seed0/metrics.json", run)
    summary = publish(tmp_path, out, [0], reference=tmp_path)
    fresh = {r["head"]: (r["mean"], r["minus_head"]) for r in summary if r["minus"] == "ordinary"}
    assert fresh == {"Mahalanobis": (4, "Linear"), "Linear": (4, "Linear")}
    run["reference_hits"]["Linear"][-1][0] += 1
    save(tmp_path / "fun_s0/apr_dopri5/seed0/metrics.json", run)
    with pytest.raises(ValueError, match="baseline"):
        publish(tmp_path, out, [0], reference=tmp_path)


def test_reject_wrong_solver_counts_or_repeat_cache(tmp_path):
    p = tmp_path / "fun_s0/repeat/result.json"
    out = tmp_path / "reports"
    save(tmp_path / "fun_s0/ordinary/result.json", classifier(0, 40))
    save(p, classifier(0, 40, 10, "rk4"))
    with pytest.raises(ValueError, match="protocol"):
        publish(tmp_path, out)
    run = classifier(0, 40, 10)
    run["config"]["sha256_uint8"] = "b" * 64
    save(p, run)
    with pytest.raises(ValueError, match="repeated cache"):
        publish(tmp_path, out)
    run["hits"][-1] += 1
    save(p, run)
    with pytest.raises(ValueError, match="counts"):
        publish(tmp_path, out)


def test_no_completed_scores(tmp_path):
    out = tmp_path / "reports"
    assert publish(tmp_path, out) == []
    assert read(out / "tasks.csv") == read(out / "summary.csv") == []
    assert {r["state"] for r in read(out / "status.csv")} == {"missing"}
    assert "seed_2000" in (out / "summary.csv").read_text()


def test_learned_head_against_resample_and_both_apr_readouts(tmp_path):
    run = replay("rk4")
    run["hits"]["Linear"][-1] = [670] * 10
    run["reference_hits"]["Linear"][-1] = [510] * 10
    save(tmp_path / "fun_s0/apr_rk4/seed0/metrics.json", run)
    save(tmp_path / "fun_s0/resample/result.json", classifier(0, 65, 1, "rk4"))
    save(tmp_path / "fun_s1000/resample/result.json", classifier(1000, 60, 1, "rk4"))
    rows = publish(tmp_path, tmp_path / "out")
    deltas = {
        (r["minus"], r["minus_head"]): (r["n"], r["mean"], r["seed_1000"])
        for r in rows
        if r["trial"] == "apr_rk4" and r["head"] == "Linear" and r["minus"]
    }
    assert deltas == {
        ("resample", "Linear"): (1, 2, ""),
        ("apr", "Mahalanobis"): (1, 17, ""),
        ("apr", "Linear"): (1, 16, ""),
    }
