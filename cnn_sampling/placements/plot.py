"""Plot each fixed acquisition layout alongside its held-out recovery rate."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


HERE = Path(__file__).resolve().parent


def draw(report, destination):
    rows = sorted(report["layouts"], key=lambda row: (row["readings"], row["name"]))
    references = [report["prior_uniform_31x6"], report["prior_uniform_31x7"]]
    labels = [f'{r["wavelength_count"]} × {r["angle_count"]}   |   {r["readings"]}' for r in rows]
    labels.extend(["31 × 6   |   372   ref.", "31 × 7   |   434   ref."])
    rows += references
    if not all(r["complete"] for r in rows):
        raise ValueError("The placement comparison requires all fits for both seeds.")

    fig, (waves, angles, rates) = plt.subplots(
        1, 3, figsize=(10.8, 2.0 + 0.29 * len(rows)), sharey=True,
        gridspec_kw={"width_ratios": [2.45, 1.0, 1.55]},
    )
    fig.subplots_adjust(left=.19, right=.975, top=.86, bottom=.08, wspace=.19)
    fig.suptitle("Which measurements can the CNN keep?", x=.04, y=.975,
                 ha="left", fontsize=17, fontweight="bold")
    fig.text(.04, .928, "Each row uses TE and TM at every marked wavelength–angle pair.",
             ha="left", fontsize=11, color="#33464b")
    waves.set_yticks(range(len(rows)), labels, fontsize=8.5)
    waves.set_ylabel("Grid size   |   TE + TM readings", fontsize=10)
    waves.set_ylim(len(rows) - .4, -.6)
    waves.set_xlim(475, 1725)
    waves.set_xticks([500, 800, 1100, 1400, 1700])
    waves.set_xlabel("Wavelength (nm)")
    angles.set_xlim(-5, 85)
    angles.set_xticks([0, 20, 40, 60, 80])
    angles.set_xlabel("Angle (°)")
    rates.set_xlabel("Gratings within 20 nm\non all three dimensions")
    rates.xaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    rates.set_xticks([.6, .7, .8, .9])
    rates.axvline(.9, color="#39464b", linestyle="--", linewidth=1.2)
    rates.scatter([], [], c="#00676c", s=28, label="Seed 71")
    rates.scatter([], [], c="#a84a11", marker="^", s=32, label="Seed 137")
    rates.legend(loc="lower right", bbox_to_anchor=(1, 1.018), ncol=2,
                 frameon=False, fontsize=8, columnspacing=1, handletextpad=.25)

    for i, row in enumerate(rows):
        if i < len(rows) - len(references) and row["passes_both_seed_rates"]:
            for ax in (waves, angles, rates):
                ax.axhspan(i - .47, i + .47, color="#d9eee6", zorder=0)
        waves.plot(row["wavelength_nm"], [i] * row["wavelength_count"], "|",
                   color="#30667d", markersize=9, markeredgewidth=1.15)
        angles.plot(row["angle_deg"], [i] * row["angle_count"], "o",
                    color="#30667d", markersize=3.8)
        r1, r2 = [row["seeds"][s]["joint_rate"] for s in ("71", "137")]
        rates.plot([r1, r2], [i, i], color="#8b9295", linewidth=1.2, zorder=1)
        rates.scatter(r1, i, c="#00676c", s=24, zorder=2)
        rates.scatter(r2, i, c="#a84a11", marker="^", s=30, zorder=3)

    for ax in (waves, angles, rates):
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=.17)
        ax.axhline(len(rows) - 2.5, color="#909da0", linewidth=1.0)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.tick_params(axis="x", labelsize=9)
    fig.savefig(destination, dpi=160, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    draw(json.loads((HERE / "results.json").read_text(encoding="utf-8")), HERE / "placements.png")
