"""Replay the selected and full grids on CPU from their strict-training checkpoints."""

import json

from experiments.resolution.replay import replay_axes
from .train import HERE, load_protocol, run_path


def main():
    plan = load_protocol()
    layouts = {row["name"]: row for row in plan["layouts"]}
    rows = []
    for name in ("w31_a6_mid", "uniform_61x9"):
        layout = layouts[name]
        for target in plan["tolerances_nm"]:
            for seed in plan["seeds"]:
                def fold_path(fold):
                    return run_path(name, target, seed, fold)
                row = replay_axes(layout["wavelength_indices"], layout["angle_indices"], seed, fold_path,
                                  tolerance_nm=target)
                row.update(layout=name, train_target_nm=target)
                rows.append(row)
                print(f"{name} {target} nm, seed {seed}: saved {row['saved_pass']}, CPU {row['cpu_pass']}", flush=True)
    out = HERE / "replay.json"
    temp = out.with_suffix(".json.tmp")
    temp.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(out)


if __name__ == "__main__":
    main()
