"""Publish completed full-scale FunLoRA trials and paired differences, even mid-run."""

import argparse
import csv
import json
import statistics
from pathlib import Path

import numpy as np

from .fun_classifier import protocol
from .matched import SEEDS, official, rows_for
from .summarize import check, split_hits

# (unique images per class, copies per epoch)
FRESH = {"ordinary": (500, 1), "repeat": (500, 10), "resample": (5000, 1), "rk4_repeat": (500, 10)}
APR = {"apr_dopri5": ("dopri5", 500), "apr_rk4": ("rk4", 5000)}
HEADS = ("Mahalanobis", "Linear", "NCM")
PAIRS = (
    ("repeat", "ordinary"),
    ("resample", "ordinary"),
    ("resample", "repeat"),
    ("resample", "rk4_repeat"),
    ("rk4_repeat", "repeat"),
    ("apr_dopri5", "apr"),
    ("apr_rk4", "apr"),
    ("apr_rk4", "apr_dopri5"),
)


def fresh_row(run, arm, seed, order):
    count, repeat = FRESH[arm]
    cfg = run["config"]
    expected = protocol({"seed": seed, "per_class": count, "order": order}, seed, order, repeat)
    expected["solver"] = "rk4" if arm in ("resample", "rk4_repeat") else "dopri5"
    check(all(cfg[k] == v for k, v in expected.items()), f"{arm} protocol")
    steps = expected["steps_per_epoch"]
    check([r["updates"] for r in run["history"]] == [steps * i for i in range(1, 31)], "schedule")
    check(run["updates"] == 30 * steps and run["real_train_examples"] == 0, "classifier budget")
    check(run["synthetic_train_examples"] == 100 * run["updates"], "synthetic images")
    metrics, hits = run["metrics"], run["hits"]
    check(list(split_hits(metrics, 10).values()) == hits, "classifier counts")
    return {
        "seed": seed,
        "trial": arm,
        "head": "Linear",
        "task": 10,
        "correct": sum(hits),
        "final_or_current_pct": sum(hits) / 100,
        "old_pct": round(sum(hits[:-1]) / 90, 5),
        "latest_pct": hits[-1] / 10,
        "hits_t1_3": sum(hits[:3]),
        "hits_t4_9": sum(hits[3:9]),
        **{f"hits_t{i}": h for i, h in enumerate(hits, 1)},
    }


def collect(root, seed, reference):
    order = np.random.RandomState(seed + 1993).permutation(100).tolist()
    rows, status, hashes, replay = [], [], {}, []
    baseline = None
    if reference is not None:
        ref = json.loads((reference / "apr" / f"seed{seed}" / "metrics.json").read_text())
        check((ref["mode"], ref["seed"], ref["order"]) == ("apr", seed, order), "APR reference")
        check([t["updates"] for t in ref["tasks"]] == [15800] + [15700] * 9, "APR budget")
        baseline = (ref["init"], {h: ref["hits"][h] for h in HEADS})

    for arm in (*FRESH, *APR):
        folder = root / arm
        if arm in APR:
            folder /= f"seed{seed}"
        path = folder / ("result.json" if arm in FRESH else "metrics.json")
        state = {"seed": seed, "trial": arm, "state": "partial" if folder.exists() else "missing"}
        status.append(state)
        if not path.exists():
            continue
        run = json.loads(path.read_text())
        if arm in FRESH:
            rows.append(fresh_row(run, arm, seed, order))
            hashes[arm] = run["config"]["sha256_uint8"]
            state.update(updates=run["updates"], sha256_uint8=hashes[arm])
        else:
            check((run["seed"], run["order"]) == (seed, order), "APR pairing")
            check((run["generator"], run["per_class"]) == APR[arm], "APR generator")
            embedded = (run["init"], {h: run["reference_hits"][h] for h in HEADS})
            if baseline is None:
                baseline = embedded
            check(baseline == embedded, "inconsistent APR baseline")
            state.update(tasks=len(run["tasks"]), updates=sum(t["updates"] for t in run["tasks"]))
            if state["tasks"] < 10:
                continue
            for t in run["tasks"][1:]:
                replay.append(
                    {
                        "seed": seed,
                        "trial": arm,
                        "task": t["task"],
                        "updates": t["updates"],
                        "real": t["real_examples"],
                        "pseudo": t["pseudo_examples"],
                        "generated": t["replay_examples"],
                        "replay_seed": t["replay_seed"],
                        "cpu_rng_match": t["rng_match"]["cpu"],
                        "gpu_rng_match": t["rng_match"]["gpu"],
                        "initial_sha256": run["init"],
                        "metadata_sha256": run["generator_sha256"],
                    }
                )
            for row in official(run, seed, order):
                if row["trial"] == "frozen_apr":
                    rows.append({**row, "trial": arm})
        state["state"] = "complete"
    if "repeat" in hashes and "ordinary" in hashes:
        check(hashes["repeat"] == hashes["ordinary"], "repeated cache")
    if baseline is not None:
        for head, matrix in baseline[1].items():
            rows.extend(rows_for(seed, "apr", head, matrix))
    return rows, status, replay


def summarize(rows, seeds):
    scores = {}
    for r in rows:
        if r["task"] == 10:
            scores.setdefault((r["trial"], r["head"]), {})[r["seed"]] = r["correct"]
    summary = []

    def add(arm, head, ref="", ref_head=""):
        vals = scores[arm, head]
        paired = scores[ref, ref_head] if ref else {}
        changes = {
            f"seed_{s}": (vals[s] - paired.get(s, 0)) / 100
            for s in seeds
            if s in vals and (not ref or s in paired)
        }
        if changes:
            summary.append(
                {
                    "trial": arm,
                    "head": head,
                    "minus": ref,
                    "minus_head": ref_head,
                    "unit": "pt" if ref else "%",
                    "n": len(changes),
                    **{f"seed_{s}": changes.get(f"seed_{s}", "") for s in seeds},
                    "mean": round(statistics.mean(changes.values()), 4),
                    "sample_sd": round(statistics.stdev(changes.values()), 4)
                    if len(changes) > 1
                    else "",
                }
            )

    for arm, head in sorted(scores):
        add(arm, head)
        if arm in FRESH and ("apr", "Mahalanobis") in scores:
            add(arm, head, "apr", "Mahalanobis")
        if arm in APR and head in ("Mahalanobis", "Linear"):
            fresh = "ordinary" if arm == "apr_dopri5" else "resample"
            if (fresh, "Linear") in scores:
                add(arm, head, fresh, "Linear")
            # Compare the learned head against both APR readouts. The
            # same-head contrast is already covered by PAIRS below.
            if head == "Linear" and ("apr", "Mahalanobis") in scores:
                add(arm, head, "apr", "Mahalanobis")
        for a, b in PAIRS:
            if arm == a and (b, head) in scores:
                add(arm, head, b, head)
    return summary


def publish(source, out, seeds=SEEDS, reference=None):
    check(len(set(seeds)) == len(seeds) and seeds, "unique seeds")
    rows, status, replay = [], [], []
    for seed in seeds:
        part, states, trial_replay = collect(source / f"fun_s{seed}", seed, reference)
        rows.extend(part)
        status.extend(states)
        replay.extend(trial_replay)
    summary = summarize(rows, seeds)
    out.mkdir(exist_ok=True, parents=True)

    # Fixed headers also cover a run with no scores yet, or just a T10 classifier.
    def write(name, fields, data):
        with (out / name).open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fields.split(), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)

    columns = " ".join(f"seed_{s}" for s in seeds)
    write(
        "replay.csv",
        "seed trial task updates real pseudo generated replay_seed cpu_rng_match gpu_rng_match "
        "initial_sha256 metadata_sha256",
        replay,
    )
    write("status.csv", "seed trial state tasks updates sha256_uint8", status)
    write("summary.csv", f"trial head minus minus_head unit n {columns} mean sample_sd", summary)
    write(
        "tasks.csv",
        "seed trial head task correct final_or_current_pct old_pct latest_pct "
        + " ".join(f"hits_t{i}" for i in range(1, 11))
        + " forgetting_pt hits_t1_3 hits_t4_9",
        rows,
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("artifacts"))
    parser.add_argument("--out", type=Path, default=Path("artifacts/report"))
    parser.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    parser.add_argument("--reference", type=Path, help="optional APR official_runs directory")
    args = parser.parse_args()
    publish(args.source, args.out, args.seeds, args.reference)
    print((args.out / "summary.csv").read_text())
