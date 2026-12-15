"""Replay a fixed placement from the original TE and TM maps on CPU for both seeds."""

import argparse
import json
from pathlib import Path

from experiments.resolution.replay import replay_axes
from .train import HERE, load_manifest, run_path


def replay_layout(layout, seeds):
    reports = {}
    for seed in seeds:
        def path_for_fold(fold):
            path = run_path(layout["name"], seed, fold)
            saved = json.loads((path / "layout.json").read_text(encoding="utf-8"))
            if saved != layout:
                raise ValueError(f"Fold placement disagrees with manifest at {path}")
            return path

        reports[str(seed)] = replay_axes(
            layout["wavelength_indices"], layout["angle_indices"], seed, path_for_fold
        )
    return {"layout": layout, "seeds": reports}


def main():
    layouts = {}
    for filename in ("manifest.json", "followup_manifest.json"):
        manifest = load_manifest(HERE / filename)
        for layout in manifest["layouts"]:
            if layout["name"] in layouts:
                raise ValueError(f"Duplicate placement name across panels: {layout['name']}")
            layouts[layout["name"]] = (layout, manifest["seeds"])
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layout", choices=layouts, required=True)
    parser.add_argument("--output", type=Path, help="Save the per-fold CPU replay results as JSON.")
    args = parser.parse_args()
    report = replay_layout(*layouts[args.layout])
    if args.output:
        staged = args.output.with_suffix(args.output.suffix + ".tmp")
        staged.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staged.replace(args.output)
    for seed, row in report["seeds"].items():
        print(f"{args.layout} seed {seed}: CPU {row['cpu_pass']}/{row['n']}, "
              f"saved {row['saved_pass']}/{row['n']}, "
              f"maximum absolute prediction difference {row['max_abs_prediction_difference_nm']:.4f} nm")


if __name__ == "__main__":
    main()
