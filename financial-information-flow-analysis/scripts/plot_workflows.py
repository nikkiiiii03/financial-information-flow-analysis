"""Render the research and sample construction diagrams."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch


ASSETS = Path(__file__).resolve().parents[1] / "assets"
INK = "#162A3A"
MUTED = "#405565"
TEAL = "#146C74"
ORANGE = "#A9501D"
CENTER = 4.45
LEFT = 2.34
RIGHT = 6.56


def diagram(title):
    fig, ax = plt.subplots(figsize=(8.9, 5.8))
    fig.subplots_adjust(left=0, right=1, bottom=0, top=1)
    ax.set(xlim=(0, 8.9), ylim=(0, 5.8))
    ax.set_axis_off()
    ax.text(0.55, 5.46, title, color=INK, fontsize=22, fontweight="bold", va="center")
    return fig, ax


def box(ax, x, y, width, height, title, detail="", *, tone=INK, fill="#F1F5F7"):
    ax.add_patch(
        FancyBboxPatch(
            (x - width / 2, y - height / 2), width, height,
            boxstyle="round,pad=0,rounding_size=0.09",
            linewidth=1, edgecolor=tone, facecolor=fill, zorder=2,
        )
    )
    multiline = "\n" in detail
    title_y = y + (0.21 if multiline else 0.15) if detail else y
    ax.text(
        x, title_y, title, color=tone,
        fontsize=16, fontweight="bold", ha="center", va="center", zorder=3,
    )
    if detail:
        ax.text(
            x, y - (0.18 if multiline else 0.13), detail, color=MUTED,
            fontsize=12.5, ha="center", va="center", zorder=3,
        )


def arrow(ax, x, start_y, end_y):
    ax.add_patch(
        FancyArrowPatch(
            (x, start_y), (x, end_y),
            arrowstyle="-|>", mutation_scale=12, shrinkA=0, shrinkB=0,
            linewidth=1.25, color=MUTED, zorder=1,
        )
    )


def junction(ax, start_y, joint_y, end_y, *, split):
    sources, targets = ([CENTER], [LEFT, RIGHT]) if split else ([LEFT, RIGHT], [CENTER])
    ax.plot([LEFT, RIGHT], [joint_y, joint_y], color=MUTED, lw=1.25)
    for x in sources:
        ax.plot([x, x], [start_y, joint_y], color=MUTED, lw=1.25)
    for x in targets:
        arrow(ax, x, joint_y, end_y)


def render_research():
    fig, ax = diagram("Research workflow")
    box(ax, CENTER, 4.81, 6.0, 0.50, "Daily SPX and GLD prices")
    box(ax, CENTER, 3.94, 6.0, 0.68, "XNYS session alignment", "Paired log returns")
    box(ax, LEFT, 2.91, 3.72, 0.68, "Mutual information", "Same-session dependence",
        tone=TEAL, fill="#EAF5F5")
    box(ax, RIGHT, 2.91, 3.72, 0.68, "Transfer entropy", "Both directions",
        tone=TEAL, fill="#EAF5F5")
    box(ax, CENTER, 1.88, 6.0, 0.68, "Permutation screening", "1,000 permutations per test")
    box(ax, CENTER, 0.88, 6.0, 0.68, "Holm adjustment", "Six tests · α = 0.05",
        tone=ORANGE, fill="#FCF2EA")
    arrow(ax, CENTER, 4.56, 4.28)
    junction(ax, 3.60, 3.43, 3.25, split=True)
    junction(ax, 2.57, 2.40, 2.22, split=False)
    arrow(ax, CENTER, 1.54, 1.22)
    fig.savefig(ASSETS / "research-workflow.png", dpi=180, facecolor="white")
    plt.close(fig)


def render_sample():
    fig, ax = diagram("Sample construction")
    box(ax, CENTER, 4.81, 6.0, 0.50, "2,666 observed price dates")
    box(ax, CENTER, 4.02, 6.0, 0.50, "2,670 XNYS sessions")
    box(ax, CENTER, 3.12, 6.0, 0.70, "Adjacent-session log returns", "9 return positions excluded")
    box(ax, CENTER, 2.22, 6.0, 0.50, "2,661 valid return pairs")
    box(ax, LEFT, 1.13, 3.72, 0.88, "2018–2019", "501 MI pairs\n499 TE tuples per direction",
        tone=TEAL, fill="#EAF5F5")
    box(ax, RIGHT, 1.13, 3.72, 0.88, "2020–2021", "505 MI pairs\n504 TE tuples per direction",
        tone=TEAL, fill="#EAF5F5")
    arrow(ax, CENTER, 4.56, 4.27)
    arrow(ax, CENTER, 3.77, 3.47)
    arrow(ax, CENTER, 2.77, 2.47)
    junction(ax, 1.97, 1.76, 1.57, split=True)
    fig.savefig(ASSETS / "sample-construction.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    ASSETS.mkdir(exist_ok=True)
    render_research()
    render_sample()
