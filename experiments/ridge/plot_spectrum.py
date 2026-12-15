"""Plot one simulated transmission spectrum and its angle-resolved map."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from helpers import load_geometry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("Dataset"))
    parser.add_argument("--polarization", choices=("TE", "TM"), default="TE")
    parser.add_argument("--index", type=int, default=0)
    parser.add_argument("--angle", type=float, default=0, help="Incidence angle in degrees")
    parser.add_argument("--output", type=Path, help="Save the figure instead of opening a window")
    args = parser.parse_args()

    sample = load_geometry(args.root / "aSiH" / args.polarization, index=args.index)
    wavelengths, angles = sample["wavelengths"], sample["angles"]
    angle_matches = np.flatnonzero(np.isclose(angles, args.angle))
    if len(angle_matches) == 0:
        parser.error(f"{args.angle:g} degrees is not on the dataset angle grid")
    angle_index = angle_matches[0]
    angle = angles[angle_index]
    transmission = sample["T_orders"][..., sample["orders"].tolist().index(0)]
    period, width, height = sample["geometry"]

    fig, (spectrum_ax, map_ax) = plt.subplots(1, 2, figsize=(11, 4.5), layout="constrained")
    fig.suptitle(f"a-Si:H, {args.polarization} | P={period:g}, w={width:g}, h={height:g} nm")
    spectrum_ax.plot(wavelengths, transmission[:, angle_index])
    spectrum_ax.set(title=f"Spectrum at {angle:g}°", xlabel="Wavelength (nm)",
                    ylabel="Zero-order transmission ($T_0$)", ylim=(0, 1))
    mesh = map_ax.pcolormesh(wavelengths, angles, transmission.T, shading="auto", vmin=0, vmax=1)
    map_ax.axhline(angle, color="white", linestyle="--", linewidth=1)
    map_ax.set(title="Angle-resolved transmission", xlabel="Wavelength (nm)",
               ylabel="Incidence angle (degrees)")
    fig.colorbar(mesh, ax=map_ax, label="$T_0$ (power ratio)")

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(args.output, dpi=160)
        print(f"Saved {args.output}")
    else:
        plt.show()


if __name__ == "__main__":
    main()
