"""Checks for class-order and budget mismatches in the joint comparison."""

import pytest

from scripts.export_joint import COMMIT, summarize


def example():
    return {
        "seed": 0,
        "class_seed": 1993,
        "order": list(range(100)),
        "commit": COMMIT,
        "head": "Linear",
        "train": 50000,
        "test": 10000,
        "epochs": 200,
        "batch_size": 64,
        "updates": 156400,
        "hits": [77] * 100,
        "correct": 7700,
        "sha256": "a" * 64,
    }


SCORES = {("apr", "Mahalanobis"): 5900, ("resample", "Linear"): 6420, ("apr_rk4", "Linear"): 6601}


def test_matched_joint_contrast():
    row = summarize(example(), list(range(100)), SCORES)
    assert (row["hits_t1"], row["hits_t10"], row["correct"]) == (770, 770, 7700)
    assert (row["minus_apr_maha"], row["minus_resample"], row["minus_apr_resample_cosine"]) == (
        18,
        12.8,
        10.99,
    )


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("class_seed", 1994),
        ("order", list(reversed(range(100)))),
        ("head", "NCM"),
        ("test", 9000),
        ("updates", 157100),
        ("correct", 7699),
        ("hits", [110] * 70),
    ],
)
def test_bad_offline_reference_is_rejected(key, value):
    run = example()
    run[key] = value
    with pytest.raises(ValueError):
        summarize(run, list(range(100)), SCORES)
