"""Render the six-test p-value figure from the included historical summary."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "results" / "historical_primary.csv"
DEFAULT_OUTPUT = ROOT / "assets" / "primary-p-values.png"
RAW = "#146C74"
ADJUSTED = "#A9501D"
INK = "#162A3A"


def render(output: Path) -> None:
    with SOURCE.open(newline="", encoding="utf-8") as source:
        results = list(csv.DictReader(source))

    fig, ax = plt.subplots(figsize=(9.6, 5.75), layout=None)
    fig.subplots_adjust(left=0.31, right=0.94, top=0.76, bottom=0.17)
    fig.text(
        0.07, 0.945, "Raw and Holm-adjusted p-values",
        color=INK, fontsize=22, fontweight="bold", va="top",
    )
    fig.text(
        0.07, 0.867, "S&P 500 Index and SPDR Gold Shares · Six historical screening tests",
        color="#405565", fontsize=11, va="top",
    )

    positions = [5.7, 4.8, 3.9, 2.3, 1.4, 0.5]
    labels = [f'{row["measure"]}   {row["pair"].replace(" to ", " → ")}' for row in results]
    raw = [float(row["p_raw"]) for row in results]
    adjusted = [float(row["p_holm"]) for row in results]
    raw_y = [position + 0.12 for position in positions]
    adjusted_y = [position - 0.12 for position in positions]
    for before, after, y1, y2 in zip(raw, adjusted, raw_y, adjusted_y, strict=True):
        ax.plot([before, after], [y1, y2], color="#9DAFBA", lw=2, zorder=2)

    ax.axhline(3.1, color="#D6DFE3", lw=1)
    alpha = ax.axvline(0.05, color="#706580", linestyle=(0, (4, 4)), lw=1.4, label="α = 0.05")
    original = ax.scatter(raw, raw_y, s=63, color=RAW, label="Raw", zorder=3)
    holm = ax.scatter(adjusted, adjusted_y, s=61, color=ADJUSTED, marker="D", label="Holm-adjusted", zorder=4)
    ax.set_xscale("log")
    ax.set_xlim(0.019, 1.17)
    ax.set_ylim(-0.08, 6.24)
    ax.set_yticks(positions, labels)
    ax.set_xticks([0.02, 0.05, 0.10, 0.25, 0.50, 1.0], ["0.02", "0.05", "0.10", "0.25", "0.50", "1.00"])
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.tick_params(axis="both", length=0, colors=INK, labelsize=10, pad=8)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.grid(axis="x", color="#E7EDF0", lw=1)
    ax.set_xlabel("p-value (log scale)", color=INK, labelpad=9)

    for label, y in [("2018–2019", 4.8), ("2020–2021", 1.4)]:
        ax.text(-0.39, y, label, transform=ax.get_yaxis_transform(), color=INK,
                fontsize=11, fontweight="bold", va="center")
    fig.legend([original, holm, alpha], ["Raw", "Holm-adjusted", "α = 0.05"],
               loc="upper right", bbox_to_anchor=(0.95, 0.825), ncol=3, frameon=False,
               labelcolor=INK, handletextpad=0.4, columnspacing=1.5)
    fig.text(
        0.07, 0.046, "Each raw p-value uses 1,000 permutations. Holm adjustment covers the six tests shown.",
        color="#405565", fontsize=9,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    render(parser.parse_args().output)
