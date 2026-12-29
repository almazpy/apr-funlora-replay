"""Derive the paper's numeric macros from complete paired trials."""

import csv
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
SEEDS = ("0", "1000", "2000")
METHODS = {
    "Base": ("apr", "Mahalanobis"),
    "Head": ("apr", "Linear"),
    "Near": ("apr", "NCM"),
    "Small": ("apr_dopri5", "Mahalanobis"),
    "SmallHead": ("apr_dopri5", "Linear"),
    "SmallNear": ("apr_dopri5", "NCM"),
    "Full": ("apr_rk4", "Mahalanobis"),
    "FullHead": ("apr_rk4", "Linear"),
    "FullNear": ("apr_rk4", "NCM"),
    "Ord": ("ordinary", "Linear"),
    "Res": ("resample", "Linear"),
    "Repeat": ("repeat", "Linear"),
    "Subset": ("rk4_repeat", "Linear"),
}
PAIRS = (
    ("FullHead", "Res"),
    ("FullHead", "Base"),
    ("FullHead", "Head"),
    ("SmallHead", "Head"),
    ("Small", "Base"),
    ("Full", "Base"),
    ("Full", "Small"),
    ("FullHead", "SmallHead"),
    ("Res", "Ord"),
    ("Repeat", "Ord"),
    ("Res", "Subset"),
    ("Subset", "Repeat"),
)


def read(name):
    with (ROOT / "results" / f"{name}.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def require(condition, msg):
    if not condition:
        raise ValueError(msg)


def delta(left, right):
    return [a - b for a, b in zip(left, right, strict=True)]


def validate(tables):
    for name, count in {
        "tasks": 282,
        "status": 18,
        "summary": 37,
        "replay": 54,
        "samples": 600,
        "generator": 30,
    }.items():
        require(len(tables[name]) == count, f"expected {count} rows in {name}")
    for seed in SEEDS:
        groups = {k: [r for r in rows if r.get("seed") == seed] for k, rows in tables.items()}
        status = groups["status"]
        require(
            len(status) == 6 and all(r["state"] == "complete" for r in status), "incomplete trial"
        )
        require(
            {r["trial"] for r in status} == {a for a, _ in METHODS.values() if a != "apr"}, "arms"
        )
        steps = groups["generator"]
        require(len(steps) == 10 and sum(int(r["updates"]) for r in steps) == 128000, "generator")
        require(
            len(groups["samples"]) == 200
            and sum(int(r["images"]) for r in groups["samples"]) == 550000,
            "pool",
        )
        for arm in ("apr_dopri5", "apr_rk4"):
            replay = [r for r in groups["replay"] if r["trial"] == arm]
            require(sorted(int(r["task"]) for r in replay) == list(range(2, 11)), "task pairing")
            for row in replay:
                require(row["cpu_rng_match"] == row["gpu_rng_match"] == "True", "random states")
                require(
                    tuple(int(row[k]) for k in ("real", "pseudo", "generated", "updates"))
                    == (500000, 1004800, 500000, 15700),
                    "incremental budget",
                )


def derive(tables):
    rows = tables["tasks"]
    lookup = {(r["seed"], r["trial"], r["head"], int(r["task"])): r for r in rows}
    require(len(lookup) == len(rows), "duplicate scores")
    values = {}
    data = {}

    def save(name, x):
        values[name] = f"{mean(x):.2f}"
        values[name + "SD"] = f"{stdev(x):.2f}"
        values[name + "Seeds"] = " & ".join(f"{v:.2f}" for v in x)

    for name, (arm, head) in METHODS.items():
        final = [lookup[s, arm, head, 10] for s in SEEDS]
        data[name] = [int(r["correct"]) / 100 for r in final]
        save(name, data[name])
        if arm.startswith("apr"):
            save(name + "Forget", [float(r["forgetting_pt"]) for r in final])
            save(name + "Early", [int(r["hits_t1_3"]) / 30 for r in final])
            save(name + "Late", [float(r["latest_pct"]) for r in final])
            save(
                name + "Inc",
                [
                    mean(int(lookup[s, arm, head, t]["correct"]) / (10 * t) for t in range(1, 11))
                    for s in SEEDS
                ],
            )
    joint = {r["seed"]: r for r in read("joint")}
    require(set(joint) == set(SEEDS), "joint seeds")
    data["Joint"] = [int(joint[s]["correct"]) / 100 for s in SEEDS]
    save("Joint", data["Joint"])
    for key, name in (
        ("minus_apr_maha", "Base"),
        ("minus_resample", "Res"),
        ("minus_apr_resample_cosine", "FullHead"),
    ):
        ds = delta(data["Joint"], data[name])
        require(
            all(abs(v - float(joint[s][key])) < 1e-7 for v, s in zip(ds, SEEDS, strict=True)),
            "joint comparison",
        )
        save("JointVs" + name, ds)
    for a, b in PAIRS:
        save(a + "Vs" + b, delta(data[a], data[b]))
    save(
        "Interaction",
        delta(delta(data["FullHead"], data["Head"]), delta(data["Full"], data["Base"])),
    )
    calls = [int(r["calls"]) for r in tables["samples"] if r["solver"] == "dopri5"]
    values["Calls"] = f"{mean(calls):.1f}"
    for head, name in (("Linear", "Cosine"), ("Mahalanobis", "Maha")):
        save(
            name + "First",
            [
                (
                    int(lookup[s, "apr_rk4", head, 10]["hits_t1"])
                    - int(lookup[s, "apr", head, 10]["hits_t1"])
                )
                / 10
                for s in SEEDS
            ],
        )
    for row in tables["summary"]:
        require(int(row["n"]) == 3, "unpaired summary")
        for seed in SEEDS:
            score = int(lookup[seed, row["trial"], row["head"], 10]["correct"])
            if row["minus"]:
                score -= int(lookup[seed, row["minus"], row["minus_head"], 10]["correct"])
            require(score / 100 == float(row[f"seed_{seed}"]), "inconsistent summary")
    return values


def main():
    tables = {k: read(k) for k in ("status", "tasks", "summary", "replay", "generator", "samples")}
    validate(tables)
    values = derive(tables)
    lines = ["% Generated by scripts/paper_numbers.py from the paired CSV files."]
    lines.extend(r"\newcommand{\Score" + k + "}{" + v + "}" for k, v in values.items())
    (ROOT / "paper/numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
