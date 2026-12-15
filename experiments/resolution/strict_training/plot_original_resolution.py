"""Plot all three joint tolerances for the original CNN's near-uniform grid sweeps."""

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter


HERE = Path(__file__).resolve().parent
COLORS = {5: "#16496c", 10: "#b75615", 20: "#3a7863"}


def draw(*, seed_71_only=False):
    scores = json.loads((HERE.parent / "tolerance_results.json").read_text(encoding="utf-8"))["runs"]
    uniform = [r for r in scores if r["layout"].startswith("uniform_")]
    wavelength_ticks = [13, 17, 21, 25, 29, 31] if seed_71_only else [13, 21, 31, 41, 51, 61]
    panels = [
        ("wavelength_count", "angle_count", 9, "All 9 angles", "Wavelengths", wavelength_ticks),
        ("angle_count", "wavelength_count", 31, "31 wavelengths", "Incidence angles", range(1, 10)),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10.1, 4.85), sharey=True)
    fig.subplots_adjust(left=.091, right=.976, top=.705, bottom=.17, wspace=.12)
    fig.text(.046, .918, "How many gratings meet a tighter tolerance?", fontsize=19,
             fontweight="bold", color="#1c303a")
    model_label = "Original CNN, seed 71" if seed_71_only else "Original CNN"
    fig.text(.047, .858, f"{model_label}  ·  Near-uniform TE/TM sampling  ·  5,000 held-out simulated gratings",
             fontsize=11, color="#405862")

    for ax, (xkey, fixed_key, fixed_value, title, xlabel, ticks) in zip(axes, panels):
        ax.set_title(f"Keep {title.lower()} fixed", loc="left", pad=8, fontsize=12, weight="bold")
        ax.set_xlabel(xlabel, fontsize=11)
        ax.set_xticks(ticks)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 25, 50, 75, 90, 100])
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.tick_params(labelcolor="#344953", color="#9eaeb6", length=3)
        ax.grid(axis="y", linewidth=.7, color="#e1e8eb")
        ax.axhline(90, color="#798c93", linestyle="--", linewidth=.9)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#b7c2c6")
        for seed in ((71,) if seed_71_only else (71, 137)):
            rows = sorted((r for r in uniform if r["seed"] == seed and r[fixed_key] == fixed_value),
                          key=lambda r: r[xkey])
            if seed_71_only and xkey == "wavelength_count":
                rows = [r for r in rows if r[xkey] <= 31]
            for t, color in COLORS.items():
                xs = [r[xkey] for r in rows]
                ys = [100 * r["joint_pass"][str(t)] / r["n"] for r in rows]
                if seed == 71:
                    # Leave the untested span between 31 and 61 wavelengths open.
                    connected = [i for i, x in enumerate(xs) if xkey == "angle_count" or x <= 31]
                    ax.plot([xs[i] for i in connected], [ys[i] for i in connected], color=color, lw=1.55)
                    ax.scatter(xs, ys, color=color, s=22, zorder=3)
                else:
                    ax.scatter(xs, ys, marker="D", edgecolor=color, facecolor="none",
                               linewidth=1.3, s=48, zorder=4)
    axes[0].set_ylabel("Gratings within tolerance", fontsize=11)
    handles = [Line2D([], [], color=c, linewidth=2.8, label=f"{t} nm") for t, c in COLORS.items()]
    if seed_71_only:
        handles.append(Line2D([], [], color="#798c93", linestyle="--", linewidth=1, label="90% target"))
    else:
        handles += [Line2D([], [], color="#485a62", marker="o", linestyle="none", markersize=4.2, label="Seed 71"),
                    Line2D([], [], color="#485a62", marker="D", markerfacecolor="none", linestyle="none",
                           markersize=5.5, label="Seed 137, where tested")]
    fig.legend(handles=handles, loc="center right", bbox_to_anchor=(.98,.787), ncol=len(handles), frameon=False,
               fontsize=9.5, columnspacing=1.25, handlelength=1.6)
    fig.text(.047, .045, "A grating passes when period, width, and height each fall within the stated tolerance.",
             fontsize=10, color="#405862")
    suffix = "_seed71" if seed_71_only else ""
    fig.savefig(HERE / f"original_resolution_at_tolerances{suffix}.png", dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed-71-only", action="store_true", help="Plot the primary training seed on its own.")
    draw(seed_71_only=parser.parse_args().seed_71_only)
