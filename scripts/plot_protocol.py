"""Draw the training diagram in Figure 1 using only Matplotlib."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
INK, BLUE, TEAL = "#172D42", "#315F97", "#006F61"


def draw():
    plt.rcParams.update({"pdf.fonttype": 42, "font.family": "DejaVu Sans"})
    fig = plt.figure(figsize=(6.50, 2.31))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, 650), ylim=(0, 231))
    ax.axis("off")

    def block(x, y, width, height, title, caption, color, fill):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                width,
                height,
                boxstyle="round,pad=0,rounding_size=6",
                facecolor=fill,
                edgecolor=color,
                linewidth=0.75,
            )
        )
        ax.text(
            x + width / 2,
            y + height / 2 + 8,
            title,
            fontsize=8.35,
            ha="center",
            va="center",
            color=color,
            weight="bold",
        )
        ax.text(
            x + width / 2,
            y + height / 2 - 9,
            caption,
            fontsize=7.55,
            ha="center",
            va="center",
            color=INK,
        )

    def arrow(x, y, u, v, color):
        ax.annotate(
            "",
            xy=(u, v),
            xytext=(x, y),
            arrowprops={
                "arrowstyle": "-|>",
                "shrinkA": 1.2,
                "shrinkB": 1.2,
                "color": color,
                "lw": 1,
                "mutation_scale": 8,
            },
        )

    for x, text in [(2, "TRAINING INPUTS"), (242, "ONE FORWARD PASS"), (417, "LOSS TERMS")]:
        ax.text(x, 217, text, color=INK, weight="bold", va="center", fontsize=7.45)
    for y, title, caption, loss, scope, color, fill in [
        (
            145,
            "Current real images",
            "New classes only",
            "Cross-entropy",
            "Real images · new logits",
            BLUE,
            "#EFF5FC",
        ),
        (
            76,
            "APR perturbations",
            "From current real images",
            "Distillation × 10",
            "Real + perturbed · old logits",
            BLUE,
            "#EFF5FC",
        ),
        (
            7,
            "FunLoRA samples",
            "Old and new classes",
            "Cross-entropy",
            "Generated · all seen logits",
            TEAL,
            "#E9F7F3",
        ),
    ]:
        block(2, y, 205, 55, title, caption, color, fill)
        block(417, y, 231, 55, loss, scope, color, fill)
        arrow(207, y + 27.5, 240, y + 27.5, color)
        arrow(384, y + 27.5, 417, y + 27.5, color)
    ax.add_patch(
        FancyBboxPatch(
            (240, 7), 144, 193, boxstyle="round,pad=0,rounding_size=6", facecolor=INK, linewidth=0
        )
    )
    for y, text, weight in [
        (171, "Mixed batch", "normal"),
        (117, "ResNet-18", "bold"),
        (100, "+ cosine head", "bold"),
        (37, "All seen classes", "normal"),
    ]:
        ax.text(312, y, text, ha="center", va="center", color="white", fontsize=8.1, weight=weight)
    for y in [144, 71]:
        ax.plot([260, 364], [y, y], color="#8CA1AF", lw=0.55)
    OUT.mkdir(exist_ok=True, parents=True)
    fig.savefig(OUT / "comparison.pdf", metadata={"CreationDate": None})
    plt.close(fig)


if __name__ == "__main__":
    draw()
