"""Reconstruct the per-task correct counts and verify paired APR trials."""

from .summarize import check

SEEDS = (0, 1000, 2000)


def rows_for(seed, trial, head, matrix):
    check(len(matrix) == 10, "incomplete test matrix")
    rows = []
    for t, hits in enumerate(matrix, 1):
        check(len(hits) == t and all(isinstance(h, int) and 0 <= h <= 1000 for h in hits), "counts")
        rows.append(
            {
                "seed": seed,
                "trial": trial,
                "head": head,
                "task": t,
                "correct": sum(hits),
                "final_or_current_pct": round(sum(hits) / (10 * t), 6),
                "old_pct": "" if t == 1 else round(sum(hits[:-1]) / (10 * (t - 1)), 5),
                "latest_pct": hits[-1] / 10,
                **{f"hits_t{i}": n for i, n in enumerate(hits, 1)},
            }
        )
    last = matrix[-1]
    drop = sum(max(v[i] for v in matrix[i:-1]) - last[i] for i in range(9))
    rows[-1].update(
        forgetting_pt=round(drop / 90, 5), hits_t1_3=sum(last[:3]), hits_t4_9=sum(last[3:9])
    )
    return rows


def official(run, seed, order):
    check((run["seed"], run["order"]) == (seed, order), "official order")
    check(run["apr_commit"] == "32053f6b56c36b5b3588b5bab0ce12c2638a55f5", "APR version")
    check(run["replay_ce"] == run["replay_per_real"] == 1, "replay protocol")
    tasks = run["tasks"]
    check([t["updates"] for t in tasks] == [15800] + [15700] * 9, "official updates")
    for i, t in enumerate(tasks[1:], 2):
        check(
            t["task"] == i and t["real_examples"] == t["replay_examples"] == 500000, "data budget"
        )
        check(t["pseudo_examples"] == 64 * 15700 and len(t["losses"]) == 100, "pseudo budget")
    rows = []
    for head in ("Mahalanobis", "Linear", "NCM"):
        base = run["reference_hits"][head]
        replay = run["hits"][head]
        check(base[0] == replay[0], "shared initial task")
        for name, m in (("apr", base), ("frozen_apr", replay)):
            rows.extend(rows_for(seed, name, head, m))
    return rows
