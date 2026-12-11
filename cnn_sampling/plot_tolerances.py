"""Plot the empirical joint accuracy curve for the selected reduced and full CNN grids."""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import PercentFormatter
import numpy as np

from .predictions import BUNDLE, HERE, prediction_key


def plot():
    cutoffs = [5, 10, 20]
    layouts = [("w31_a6_mid", "Selected 31 × 6 grid", "#006782"),
               ("uniform_61x9", "Full 61 × 9 grid", "#bb560d")]
    with np.load(BUNDLE, allow_pickle=False) as data:
        truth = data["truth_nm"]
        curves = {(name, seed): np.sort(np.abs(data[prediction_key(name, seed)] - truth).max(axis=1))
                  for name, _, _ in layouts for seed in (71, 137)}
    target_color = "#4a6059"
    ink = "#1c303a"
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.45), sharex=True, sharey=True)
    fig.subplots_adjust(left=.095, right=.97, top=.71, bottom=.17, wspace=.12)
    fig.text(.05, .91, "How precise are the CNN geometry predictions?", size=17,
             weight="bold", color=ink)
    fig.text(.05, .843, "A grating passes when period, width and height are all within the tolerance.",
             size=10.5, color="#455960")
    handles = [Line2D([], [], color=color, lw=2.2, label=label)
               for _, label, color in layouts]
    handles.append(Line2D([], [], color=target_color, linestyle="--", label="90% target"))
    fig.legend(handles=handles, ncol=3, loc="upper left", bbox_to_anchor=(.043, .825),
               frameon=False, fontsize=9.5)
    for ax, seed in zip(axes, (71, 137), strict=True):
        ax.set_title(f"Training seed {seed}", loc="left", fontsize=11, color=ink, pad=5)
        ax.axhline(.9, color=target_color, linestyle="--", lw=1.1, zorder=1)
        for t in cutoffs:
            ax.axvline(t, color="#d7e0e3", lw=.8, zorder=0)
        for name, _, color in layouts:
            errors = curves[name, seed]
            # Include both plot boundaries, and retain every empirical step in between.
            xs = np.r_[0, errors[(errors > 0) & (errors < 25)], 25]
            ys = np.searchsorted(errors, xs, side="right") / len(errors)
            ax.step(xs, ys, where="post", color=color, lw=2)
            rates = np.searchsorted(errors, cutoffs, side="right") / len(errors)
            ax.scatter(cutoffs, rates, color=color, s=24, edgecolors="white", linewidths=.5, zorder=4)
            print(f"{name}, seed {seed}, accuracy at 5/10/20 nm:", *rates)
        ax.set_xlim(0, 25)
        ax.set_ylim(0, 1)
        ax.set_xticks([0, 5, 10, 15, 20, 25])
        ax.set_yticks([0, .25, .5, .75, .9, 1])
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.grid(axis="y", color="#e6ecee", lw=.65)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#b9c6cc")
        ax.tick_params(colors="#40535a", labelsize=9, length=3)
        ax.set_xlabel("Allowed absolute error per dimension (nm)", fontsize=9.5, color=ink)
    axes[0].set_ylabel("Held-out gratings passing", fontsize=10, color=ink)
    fig.text(.095, .035, "Each curve scores the same 5,000 simulated gratings, held out across five folds.",
             fontsize=9, color="#455960")
    fig.savefig(HERE / "tolerance_accuracy.png", dpi=180, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    plot()
