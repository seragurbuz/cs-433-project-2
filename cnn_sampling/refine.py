"""Apply the recorded rules to select neighboring counts and a confirmation panel."""

import argparse
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent


def counts(grid):
    return grid["wavelength_count"], grid["angle_count"]


def neighbors(initial):
    original = {counts(grid): grid for grid in initial["grids"]}
    if len(original) != initial["protocol"]["phase1_count"] or not all(
        row["complete"] for row in original.values()
    ):
        raise ValueError("Expected the complete first-stage results")
    minimum = initial["summary"]["minimum_readings_passing"][0]["readings"]
    extra = set()
    for angle in range(1, 10):
        row = sorted(w for w, a in original if a == angle)
        passing = [w for w in row if original[w, angle]["joint_rate"] >= 0.90]
        if passing and 2 * min(passing) * angle <= 1.2 * minimum:
            first = min(passing)
            below = [w for w in row if w < first]
            if below:
                extra.update((w, angle) for w in range(max(below) + 1, first))
        affordable = min(61, (minimum - 1) // (2 * angle))
        if passing:
            first = min(passing)
            lower = [w for w in row if w < first]
            if lower:
                extra.update((w, angle) for w in range(max(lower) + 1, min(first - 1, affordable) + 1))
        elif angle >= 4 and 0 < affordable - max(row) <= 8:
            extra.update((w, angle) for w in range(max(row) + 1, affordable + 1))
        for w in row:
            if original[w, angle]["joint_rate"] >= 0.89:
                for neighbor in (w - 1, w + 1):
                    if 2 <= neighbor <= 61 and 2 * neighbor * angle < minimum:
                        extra.add((neighbor, angle))
    # The original 61-by-3 result missed the cutoff by six gratings. Include
    # each unresolved integer between that grid and the initial 57-by-3 test.
    extra.update((w, 3) for w in (58, 59, 60) if 2 * w * 3 < minimum)
    # The exact 40-nm wavelength grid is the natural half-density reference.
    # Complete its angle sweep, including the two counts omitted in phase one.
    extra.update((31, a) for a in range(1, 10))
    return sorted(extra.difference(original), key=lambda pair: (pair[0] * pair[1], pair[1]))


def confirmation_panel(final):
    summary = final["summary"]
    chosen = set()
    for key in ("minimum_readings_passing", "minimum_readings_with_every_fold_at_target",
                "minimum_readings_with_95_lower_bound_at_target"):
        chosen.update(counts(grid) for grid in summary[key])
    minimum = summary["minimum_readings_passing"][0]["readings"]
    cheaper = [g for g in final["grids"] if g["readings"] < minimum]
    if cheaper:
        near_miss = max(cheaper, key=lambda g: (g["joint_rate"], -g["readings"]))
        chosen.add(counts(near_miss))
    chosen.add((61, 9))
    return sorted(chosen, key=lambda pair: (pair[0] * pair[1], pair[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=["refine", "confirm"])
    args = parser.parse_args()
    if args.step == "refine":
        result = json.loads((HERE / "phase1.json").read_text(encoding="utf-8"))
        grids = neighbors(result)
        protocol = result["protocol"].copy()
        protocol["grids"] = protocol["grids"] + [list(grid) for grid in grids]
        protocol["refinement_grids"] = grids
        (HERE / "final_protocol.json").write_text(
            json.dumps(protocol, indent=2) + "\n", encoding="utf-8"
        )
    else:
        result = json.loads((HERE / "results.json").read_text(encoding="utf-8"))
        grids = confirmation_panel(result)
    print(" ".join(f"{w}x{a}" for w, a in grids))


if __name__ == "__main__":
    main()
