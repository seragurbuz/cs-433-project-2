"""Reproduce the specified search, refinement and second-initialization check."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from .refine import confirmation_panel, neighbors


HERE = Path(__file__).resolve().parent


def invoke(module, *args):
    subprocess.run(
        [sys.executable, "-B", "-m", f"experiments.resolution.{module}", *map(str, args)],
        cwd=HERE.parents[1],
        check=True,
    )


def grid_arguments(grids):
    return [f"{w}x{a}" for w, a in grids]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--after-screen", action="store_true",
                        help="Score previously trained first-stage grids and continue")
    mode.add_argument("--fixed-plan", action="store_true",
                      help="Run the published 97 grids and five confirmation grids exactly as recorded")
    args = parser.parse_args()
    if args.fixed_plan:
        final_protocol = HERE / "final_protocol.json"
        grids = json.loads(final_protocol.read_text(encoding="utf-8"))["grids"]
        invoke("train", "--grids", *grid_arguments(grids))
        invoke("score", "--output", HERE / "phase1.json")
        invoke("score", "--protocol", final_protocol)
        invoke("confirm", "--fixed-plan")
        invoke("plot")
        return
    protocol = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
    if not args.after_screen:
        invoke("train", "--grids", *grid_arguments(protocol["grids"]))

    invoke("score", "--output", HERE / "phase1.json")
    invoke("refine", "refine")
    initial = json.loads((HERE / "phase1.json").read_text(encoding="utf-8"))
    additions = neighbors(initial)
    if additions:
        invoke("train", "--grids", *grid_arguments(additions))
    invoke("score", "--protocol", HERE / "final_protocol.json")
    final = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
    invoke("confirm", "--grids", *grid_arguments(confirmation_panel(final)))
    invoke("plot")


if __name__ == "__main__":
    main()
