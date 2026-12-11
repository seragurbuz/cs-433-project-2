"""Compare joint accuracy before and after tolerance-specific CNN training."""

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


HERE = Path(__file__).resolve().parent
LAYOUTS = {
    "w30_a6_mid_drop_1700": "30 × 6 · omit 1,700 nm",
    "w31_a6_mid": "31 × 6 · selected angles",
    "w31_a6_outer": "31 × 6 · alternative angles",
    "uniform_31x7": "31 × 7",
    "uniform_61x4": "61 × 4",
    "uniform_31x9": "31 × 9",
    "uniform_61x9": "61 × 9 · full grid",
}


def main():
    report = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    runs = {(r["layout"], r["train_target_nm"], r["seed"]): r for r in report["runs"]}
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 4.9), sharex=True, sharey=True)
    fig.subplots_adjust(left=.26, right=.97, top=.72, bottom=.20, wspace=.12)
    fig.text(.04, .915, "Does training for a tighter tolerance improve accuracy?",
             fontsize=17, weight="bold", color="#183842")
    fig.text(.04, .852, "Change in the percentage of gratings with all three dimensions inside the tolerance",
             fontsize=10.5, color="#425961")
    styles = [(71, "o", "#006779"), (137, "^", "#b45121")]
    legend = [Line2D([], [], color=c, marker=m, ls="none", label=f"Seed {s}") for s,m,c in styles]
    fig.legend(handles=legend, loc="center left", bbox_to_anchor=(.035, .765), frameon=False,
               ncol=2, columnspacing=.8, handletextpad=.25, fontsize=10)

    for ax, target in zip(axes, (5, 10)):
        ax.set_title(f"{target} nm tolerance", loc="left", weight="bold", size=12)
        ax.axvline(0, ls="--", color="#405963", lw=1)
        for i, name in enumerate(LAYOUTS):
            values = []
            for seed, marker, color in styles:
                run = runs[name, target, seed]
                paired = run["scores"][str(target)]
                delta = 100 * (paired["targeted_pass"] - paired["vanilla_pass"]) / 5000
                values.append(delta)
                ax.plot(delta, i, color=color, marker=marker, ls="none", ms=7, zorder=3)
            ax.plot(values, [i, i], color="#b0babc", lw=1.6, zorder=2)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e4e9eb")
        ax.spines[["right", "top", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#b8c4c6")
        ax.tick_params(axis="y", length=0, labelsize=10)
        ax.tick_params(axis="x", labelsize=9)
        ax.xaxis.set_major_locator(MaxNLocator(6))
    axes[0].set_yticks(range(len(LAYOUTS)), list(LAYOUTS.values()))
    axes[0].set_ylim(len(LAYOUTS) - .4, -.6)
    fig.text(.61, .090, "Difference from the original CNN (percentage points)",
             ha="center", fontsize=10.5)
    fig.text(.04, .022, "5,000 held-out simulated gratings per seed. Positive values favor tolerance-specific training.",
             fontsize=9, color="#425961")
    fig.savefig(HERE / "training_comparison.png", dpi=165, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
