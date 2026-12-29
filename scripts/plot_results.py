"""Plot the matched three-seed APR and APR + FunLoRA + Resample readouts."""

import csv
from itertools import product
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator

ROOT = Path(__file__).resolve().parents[1]
TRIALS = ("apr", "apr_rk4")
SEEDS = (0, 1000, 2000)
TASKS = tuple(range(1, 11))
TEST_PER_TASK = 1000
HEADS = {
    "Mahalanobis": ("Mahalanobis", "#1769A3", "o"),
    "Linear": ("Cosine head", "#C44C13", "s"),
}


def read_scores(path):
    """Return seen-class accuracy and final accuracy by acquisition task, in %."""
    rows = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            trial, head = row["trial"], row["head"]
            if trial not in TRIALS or head not in HEADS:
                continue
            task = int(row["task"])
            key = trial, head, int(row["seed"]), task
            if task not in TASKS:
                raise ValueError(f"Unexpected task: {key}")
            if key in rows:
                raise ValueError(f"Duplicate measurement: {key}")
            hits = [int(row[f"hits_t{i}"]) for i in TASKS if i <= task]
            if any(row[f"hits_t{i}"] for i in TASKS if i > task):
                raise ValueError(f"Unseen task appears in hit counts: {key}")
            if any(not 0 <= h <= TEST_PER_TASK for h in hits) or sum(hits) != int(row["correct"]):
                raise ValueError(f"Inconsistent hit counts: {key}")
            accuracy = 100 * sum(hits) / (len(hits) * TEST_PER_TASK)
            if not np.isclose(accuracy, float(row["final_or_current_pct"]), rtol=0, atol=1e-6):
                raise ValueError(f"Inconsistent accuracy: {key}")
            rows[key] = (accuracy, hits)

    expected = set(product(TRIALS, HEADS, SEEDS, TASKS))
    if rows.keys() != expected:
        raise ValueError(f"Unmatched seeds or tasks: {sorted(expected ^ rows.keys())}")
    for head, seed in product(HEADS, SEEDS):
        if rows["apr", head, seed, 1] != rows["apr_rk4", head, seed, 1]:
            raise ValueError(f"Different initial accuracy: {head}, seed {seed}")

    scores = {}
    for trial, head in product(TRIALS, HEADS):
        seen = [[rows[trial, head, seed, t][0] for t in TASKS] for seed in SEEDS]
        final = [rows[trial, head, seed, TASKS[-1]][1] for seed in SEEDS]
        scores[trial, head] = np.array(seen), np.array(final) * 100 / TEST_PER_TASK
    return scores


def plot(scores):
    fig, (left, right) = plt.subplots(1, 2, figsize=(6.5, 2.70))
    fig.subplots_adjust(left=0.083, right=0.99, bottom=0.278, top=0.87, wspace=0.30)
    titles = ("(a)   Accuracy on seen classes", "(b)   Replay effect after task 10")
    for ax, title in zip((left, right), titles):
        ax.set_title(title, loc="left", fontsize=9, weight="bold", pad=7)
        ax.set_xticks(TASKS)
        ax.yaxis.set_major_locator(MultipleLocator(10))
        ax.tick_params(length=0, pad=4, labelsize=7.5)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#DCE2E7", linewidth=0.55)
        ax.spines[:].set_visible(False)
        ax.spines["bottom"].set_visible(True)
        ax.spines["bottom"].set_color("#9CA9B4")
        ax.spines["bottom"].set_linewidth(0.6)
        ax.margins(y=0.10)
    left.set(xlabel="Tasks learned", ylabel="Accuracy (%)", xlim=(0.65, 10.35))
    right.set(xlabel="Class acquisition task", ylabel="Accuracy change (pp)", xlim=(0.45, 10.55))
    right.axhline(0, color="#4E5F6D", lw=0.8)
    dash = (0, (3, 1.75))

    for (head, (_, color, marker)), offset in zip(HEADS.items(), (-0.2, 0.2)):
        base, base_final = scores["apr", head]
        replay, replay_final = scores["apr_rk4", head]
        for data, style, face in [(base, dash, "white"), (replay, "-", color)]:
            left.plot(
                TASKS,
                data.mean(axis=0),
                color=color,
                linestyle=style,
                lw=1.3,
                marker=marker,
                ms=3.5,
                markerfacecolor=face,
                markeredgewidth=0.9,
            )

        # Subtract within seed so each comparison uses the same class order.
        change = replay_final - base_final
        centers = np.array(TASKS) + offset
        right.bar(centers, change.mean(axis=0), width=0.36, color=color)
        for delta, jitter in zip(change, (-0.115, 0, 0.115)):
            right.scatter(
                centers + jitter,
                delta,
                s=5.25,
                edgecolor="#172331",
                linewidth=0.45,
                facecolor="white",
                zorder=3,
            )

    handles = [Patch(color=c, label=name) for name, c, _ in HEADS.values()]
    handles.extend(
        [
            Line2D([], [], color="#27323C", ls=dash, lw=1.4, label="APR alone"),
            Line2D([], [], color="#27323C", lw=1.4, label="APR + FunLoRA + Resample"),
            Line2D(
                [],
                [],
                color="#172331",
                ls="none",
                marker="o",
                markerfacecolor="white",
                markeredgewidth=0.55,
                markersize=2.7,
                label="Single seed",
            ),
        ]
    )
    fig.legend(
        handles=handles,
        loc="lower center",
        ncols=len(handles),
        fontsize=7.4,
        frameon=False,
        columnspacing=1.3,
        handletextpad=0.5,
        handlelength=1.65,
    )
    return fig


def main():
    scores = read_scores(ROOT / "results" / "tasks.csv")
    out = ROOT / "paper" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.size": 8.5, "pdf.fonttype": 42, "text.color": "#172331"}):
        fig = plot(scores)
        fig.savefig(out / "readouts.pdf", metadata={"CreationDate": None})
        fig.savefig(out / "readouts.png", dpi=300)
        plt.close(fig)


if __name__ == "__main__":
    main()
