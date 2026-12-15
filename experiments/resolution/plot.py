"""Plot the observed 20 nm accuracy threshold across tested sampling grids."""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


def sampling_plot(report, output):
    grids = report["grids"]
    if not grids or not all(grid["complete"] for grid in grids):
        raise ValueError(
            "This plot requires completed five-fold results for every grid."
        )
    points = np.array([[row["wavelength_count"], row["angle_count"]] for row in grids])
    if len(points) != len(set(map(tuple, points))):
        raise ValueError("Grid counts must be unique.")
    if not (
        (points[:, 0] >= 2)
        & (points[:, 0] <= 61)
        & (points[:, 1] >= 1)
        & (points[:, 1] <= 9)
    ).all():
        raise ValueError(
            "Expected subsets of the original 61-wavelength, nine-angle grid."
        )
    used = set(map(tuple, points))
    untested = [
        (w, a) for w in range(2, 62) for a in range(1, 10) if (w, a) not in used
    ]
    threshold = report["target_joint_rate"]
    passing = np.asarray([grid["joint_rate"] >= threshold for grid in grids])
    cheapest = report["summary"]["minimum_readings_passing"]

    fig, ax = plt.subplots(figsize=(11.6, 5.9))
    fig.subplots_adjust(left=0.085, right=0.965, top=0.85, bottom=0.20)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#829199")
    ax.set_xlim(0.5, 62.5)
    ax.set_ylim(0.55, 9.45)
    ax.set_xticks([2, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 61])
    ax.set_yticks(range(1, 10))
    ax.set_xlabel("Number of wavelengths", fontsize=12)
    ax.set_ylabel("Number of incidence angles", fontsize=12)
    ax.tick_params(labelsize=10, colors="#354651", length=3)
    ax.set_title(
        "How few samples reach the 20 nm tolerance?", loc="left", fontsize=18, pad=30
    )
    ax.text(
        0,
        1.035,
        "A passing grid recovers all three dimensions within 20 nm on "
        f"at least {threshold:.0%} of 5,000 held-out simulated gratings.",
        transform=ax.transAxes,
        fontsize=11,
        color="#354651",
    )
    if untested:
        u = np.asarray(untested)
        ax.scatter(u[:, 0], u[:, 1], c="#c1c8ca", marker=".", s=15, label="Untested")
    if (~passing).any():
        ax.scatter(
            *points[~passing].T,
            c="#b54812",
            marker="x",
            s=42,
            linewidths=1.6,
            label=f"Tested, below {threshold:.0%}",
        )
    if passing.any():
        ax.scatter(
            *points[passing].T,
            c="#176a93",
            marker="o",
            s=42,
            linewidths=0,
            label=f"Tested, at least {threshold:.0%}",
        )
    if cheapest:
        lowest = np.asarray(
            [[grid["wavelength_count"], grid["angle_count"]] for grid in cheapest]
        )
        ax.scatter(
            *lowest.T,
            facecolors="none",
            edgecolors="#17242c",
            marker="o",
            s=132,
            linewidths=1.6,
            label=f'Fewest passing ({cheapest[0]["readings"]} TE + TM readings)',
        )
    fig.legend(
        *ax.get_legend_handles_labels(),
        loc="lower center",
        ncol=4,
        frameon=False,
        fontsize=10,
        columnspacing=1.5,
        handletextpad=0.45,
        bbox_to_anchor=(0.51, 0.012),
    )
    fig.savefig(output, dpi=175, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=HERE / "results.json")
    parser.add_argument("--output", type=Path, default=HERE / "sampling.png")
    args = parser.parse_args()
    sampling_plot(json.loads(args.results.read_text(encoding="utf-8")), args.output)
