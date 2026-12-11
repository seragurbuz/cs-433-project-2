"""Plot wavelength and angle sweeps from the saved vanilla-CNN sampling reports."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


HERE = Path(__file__).resolve().parent
INK = "#1c303a"
BLUE = "#006a93"
ORANGE = "#b04b16"
GREEN = "#27644b"


def read_json(path):
    return json.loads((HERE / path).read_text(encoding="utf-8"))


def plot():
    primary = read_json("results.json")["grids"]
    repeat = read_json("confirmation.json")["grids"]
    placements = read_json("placements/results.json")
    chosen = next(r for r in placements["layouts"] if r["name"] == "w31_a6_mid")

    fig, axes = plt.subplots(2, 2, figsize=(10.3, 7.9), sharex="col", sharey="row")
    fig.subplots_adjust(left=.10, right=.97, bottom=.225, top=.745, hspace=.20, wspace=.15)
    fig.patch.set_facecolor("white")
    fig.text(.055, .938, "How sampling resolution affects CNN geometry predictions",
             color=INK, size=18, weight="bold")
    fig.text(.055, .898, "Near-uniform sampling over 500–1,700 nm  ·  Paired TE and TM  ·  5,000 held-out simulated gratings",
             color="#4b5c65", size=11)
    handles = [
        Line2D([], [], color=BLUE, marker="o", markersize=4, label="Seed 71"),
        Line2D([], [], color=ORANGE, marker="D", markerfacecolor="none", linestyle="none",
               markeredgewidth=1.6, markersize=6, label="Seed 137, where tested"),
        Line2D([], [], color=GREEN, linestyle="--", linewidth=1.2, label="90% accuracy target"),
    ]
    fig.legend(handles=handles, ncol=3, loc="center left", bbox_to_anchor=(.045, .855),
               frameon=False, columnspacing=1.8, handlelength=1.9, labelcolor=INK)

    panels = [
        ("wavelength_count", "angle_count", 9, "Vary wavelengths · keep all 9 angles",
         "Number of wavelengths", [13, 21, 31, 41, 51, 61]),
        ("angle_count", "wavelength_count", 31, "Vary angles · keep 31 wavelengths",
         "Number of incidence angles", list(range(1, 10))),
    ]
    for col, (xkey, fixedkey, count, title, xlabel, ticks) in enumerate(panels):
        top, bottom = axes[:, col]
        top.set_title(title, loc="left", fontsize=13, weight="bold", color=INK, pad=13)
        top.axhline(90, color=GREEN, linestyle="--", linewidth=1.2, zorder=1)
        for ax, ykey, scale in ((top, "joint_rate", 100), (bottom, "mae_nm", 1)):
            for data, seed in ((primary, 71), (repeat, 137)):
                rows = sorted((r for r in data if r[fixedkey] == count), key=lambda r: r[xkey])
                if not all(r["complete"] and r["n"] == 5000 for r in rows):
                    raise ValueError("Expected complete five-fold scores")
                x = [r[xkey] for r in rows]
                y = [r[ykey] * scale for r in rows]
                if seed == 71:
                    # The last tested wavelength counts are 31 and 61. Leave the gap visible.
                    ax.plot(x, y, linestyle="none", marker="o", markersize=4.4, color=BLUE, zorder=3)
                    end = -1 if xkey == "wavelength_count" else len(x)
                    ax.plot(x[:end], y[:end], color=BLUE, linewidth=1.5, zorder=2)
                else:
                    ax.plot(x, y, linestyle="none", marker="D", markerfacecolor="none",
                            color=ORANGE, markersize=7, markeredgewidth=1.5, zorder=4)
            ax.grid(axis="y", color="#e1e8eb", linewidth=.8)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["bottom", "left"]].set_color("#c0cbd1")
            ax.tick_params(axis="both", labelsize=9.5, colors="#41545e", length=3)
        bottom.set_xticks(ticks)
        bottom.set_xlabel(xlabel, color=INK, fontsize=11)

    axes[0, 0].set_ylabel("Joint accuracy", color=INK, fontsize=11)
    axes[0, 0].set_ylim(39, 97)
    axes[0, 0].set_yticks([40, 60, 80, 90])
    axes[0, 0].yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    axes[1, 0].set_ylabel("Mean absolute error (nm)", color=INK, fontsize=11)
    axes[1, 0].set_ylim(3.5, 18.3)
    axes[1, 0].set_yticks([4, 8, 12, 16])

    fig.text(.055, .143, "Accuracy = fraction with period, width and height all within 20 nm.   "
             "Error = mean absolute error across all three dimensions.", color="#44565f", fontsize=9.4)
    chosen_metrics = [chosen["seeds"][s] for s in ("71", "137")]
    fig.text(.055, .088, "Selected 31 × 6 angle layout", size=12, weight="bold", color=GREEN)
    fig.text(.055, .053, "Same 31 wavelengths, angles 0°, 10°, 30°, 40°, 50°, 70°.   "
             + "   |   ".join(f"Seed {s}  {r['joint_rate']:.2%}, {r['mae_nm']:.2f} nm"
                            for s, r in zip((71, 137), chosen_metrics)), size=9.9, color=INK)
    fig.savefig(HERE / "resolution_accuracy_error.png", dpi=175, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot()
