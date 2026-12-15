"""Fit the two target-specific objectives on the declared sampling layouts."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from experiments.resolution.train import SETTINGS, base, complete, fold_ids


HERE = Path(__file__).resolve().parent


def run_path(layout, tolerance, seed, fold):
    return HERE / "runs" / layout / f"t{tolerance}" / f"sparse_{seed}" / f"fold{fold}"


def load_protocol():
    protocol = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
    addendum = json.loads((HERE / "protocol_addendum.json").read_text(encoding="utf-8"))
    protocol["layouts"].extend(addendum["layouts"])
    return protocol


def train_fold(x, y, split, layout, args):
    fold = split[0]
    target = run_path(layout["name"], args.target_tolerance_nm, args.seed, fold)
    if target.exists():
        state = torch.load(target / "best.pt", map_location="cpu", weights_only=True)
        metadata = json.loads((target / "layout.json").read_text(encoding="utf-8"))
        if metadata != layout or state["settings"] != vars(args) or not complete(target, split):
            raise ValueError(f"Existing run at {target} differs from this protocol")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as tmp:
        base.ROOT = Path(tmp)
        print(f"Training {layout['name']}, target {args.target_tolerance_nm} nm, "
              f"seed {args.seed}, fold {fold}", flush=True)
        base.train([x], y, *split, args)
        staged = base.ROOT / f"sparse_{args.seed}" / target.name
        if not complete(staged, split):
            raise ValueError(f"Incomplete result for {target}")
        (staged / "layout.json").write_text(json.dumps(layout, indent=2) + "\n", encoding="utf-8")
        staged.rename(target)
    torch.cuda.empty_cache()


def main():
    protocol = load_protocol()
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    (full,), y = base.load("sparse")
    splits = list(fold_ids(len(y)))
    if [s[0] for s in splits] != protocol["folds"]:
        raise ValueError("Geometry folds disagree with protocol")
    for layout in protocol["layouts"]:
        wave = torch.tensor(layout["wavelength_indices"], device=full.device)
        angle = torch.tensor(layout["angle_indices"], device=full.device)
        x = full.reshape(-1, 61, 9, 2).index_select(1, wave).index_select(2, angle).flatten(2)
        for tolerance in protocol["tolerances_nm"]:
            for seed in protocol["seeds"]:
                args = SimpleNamespace(**(vars(SETTINGS) | {
                    key: protocol[key] for key in ("width", "lr", "noise", "epochs", "joint_weight")
                } | {"seed": seed, "target_tolerance_nm": tolerance}))
                for split in splits:
                    train_fold(x, y, split, layout, args)


if __name__ == "__main__":
    main()
