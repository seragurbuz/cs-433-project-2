"""Plot joint success rates from the saved CNN measurement sweeps."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    folder = Path(__file__).resolve().parent / "robustness"
    rows = json.loads((folder / "results.json").read_text())["conditions"]
    key = "within_10_pct"
    clean = rows["clean"]["mean"][key]
    ink, teal, orange = "#152e43", "#00766e", "#ae5312"
    plt.rcParams.update({"text.color": ink, "axes.labelcolor": ink, "xtick.color": ink,
                         "ytick.color": ink, "font.size": 10, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 7.5))
    fig.subplots_adjust(left=.065, right=.965, top=.79, bottom=.16, wspace=.32, hspace=.62)
    fig.text(.065, .928, "How measurement changes affect the direct CNN", size=19, weight="bold")
    fig.text(.065, .871, "All three dimensions within ±10 nm  •  500 held-out gratings  •  "
             "Dashed line marks the clean result of 79.6%", size=11)

    def panel(ax, title, xlabel, ticks, labels=None, wide=False):
        ax.set_title(title, loc="left", pad=10)
        ax.set_xlabel(xlabel, labelpad=6)
        ax.set_xticks(ticks, labels if labels else [f"{v:g}" for v in ticks])
        ax.set_ylim((0, 90) if wide else (60, 86))
        yy = [0, 20, 40, 60, 80] if wide else [60, 65, 70, 75, 80, 85]
        ax.set_yticks(yy, [f"{v}%" for v in yy])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=5)
        ax.grid(axis="y", color="#e2e9eb", linewidth=.8)
        ax.axhline(clean, ls=(0, (4, 3)), color="#6d8191", lw=1.3)
        ax.margins(x=.075)

    def series(ax, xs, names, color=teal, label=None):
        y = [rows[n]["mean"][key] for n in names]
        sd = [(rows[n]["sample_sd"] or {}).get(key, 0) for n in names]
        ax.errorbar(xs, y, yerr=sd if any(sd) else None, capsize=4, color=color,
                    lw=2, marker="o", ms=5, label=label)

    a, b, c, d, e, f = axes.flat
    panel(a, "Independent pixel noise", "Standard deviation (percentage points)", [0, .1, .5, 1])
    series(a, [0, .1, .5, 1], ["clean", "pixel_0.001", "pixel_0.005", "pixel_0.01"])
    panel(b, "Shared gain", "Relative standard deviation (%)", [0, 1, 2])
    series(b, [0, 1, 2], ["clean", "gain_0.01", "gain_0.02"])
    panel(c, "Spectral blur", "Gaussian FWHM (nm)", [0, 2, 4, 8, 16])
    series(c, [0, 2, 4, 8, 16], ["clean"] + [f"blur_{x}_nm" for x in (2, 4, 8, 16)])
    for ax, title, unit, ticks in [(d, "Wavelength calibration", "nm", [-2, -.5, 0, .5, 2]),
                                   (e, "Angle calibration", "deg", [-.5, -.1, 0, .1, .5])]:
        panel(ax, title, "Offset (nm)" if unit == "nm" else "Offset (degrees)", ticks)
        series(ax, ticks, [f"shift_{x:+g}_{unit}" if x else "clean" for x in ticks])
    panel(f, "Wider spacing on one axis", "Multiple of original spacing", [1, 2, 4],
          ["1×", "2×", "4×"], wide=True)
    series(f, [1, 2, 4], ["clean", "spacing_40_nm", "spacing_80_nm"], label="Wavelength")
    series(f, [1, 2, 4], ["clean", "spacing_20_deg", "spacing_40_deg"], orange, "Angle")
    f.legend(loc="lower left", frameon=False, fontsize=9)
    fig.text(.065, .058, "Error bars show one sample SD across five draws. Spacing starts at "
             "20 nm and 10°. The spacing panel uses a wider vertical scale.", size=10)
    fig.savefig(folder / "sweeps.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
