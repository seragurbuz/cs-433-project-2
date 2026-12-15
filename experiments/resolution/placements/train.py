"""Train the fixed wavelength/angle layouts in manifest.json on the vanilla folds."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import torch

from experiments.resolution.train import SETTINGS, base, complete, fold_ids


HERE = Path(__file__).resolve().parent


def load_manifest(path="manifest.json"):
    manifest = json.loads((HERE / path).read_text(encoding="utf-8"))
    layouts = manifest["layouts"]
    if len({row["name"] for row in layouts}) != len(layouts):
        raise ValueError("Each layout must have a unique name")
    coordinates = set()
    for row in layouts:
        wave, angle = row["wavelength_indices"], row["angle_indices"]
        if (wave != sorted(set(wave)) or angle != sorted(set(angle))
                or not 2 <= len(wave) <= 31 or not 1 <= len(angle) <= 6
                or not 0 <= wave[0] <= wave[-1] < 61 or not 0 <= angle[0] <= angle[-1] < 9):
            raise ValueError(f"Invalid indices for {row['name']}")
        if (row["wavelength_nm"] != [500 + 20 * w for w in wave]
                or row["angle_deg"] != [10 * a for a in angle]):
            raise ValueError(f"Physical axes disagree with indices in {row['name']}")
        pair = (tuple(wave), tuple(angle))
        if pair in coordinates:
            raise ValueError(f"Duplicated layout {row['name']}")
        coordinates.add(pair)
    return manifest


def run_path(name, seed, fold):
    return HERE / "runs" / name / f"sparse_{seed}" / f"fold{fold}"


def train_layout(full, labels, splits, layout, seeds):
    wave = torch.tensor(layout["wavelength_indices"], device=full.device)
    angle = torch.tensor(layout["angle_indices"], device=full.device)
    x = full.reshape(-1, 61, 9, 2).index_select(1, wave).index_select(2, angle).flatten(2)
    for seed in seeds:
        settings = SimpleNamespace(**(vars(SETTINGS) | {"seed": seed}))
        for split in splits:
            fold = split[0]
            path = run_path(layout["name"], seed, fold)
            if path.exists():
                metadata = json.loads((path / "layout.json").read_text(encoding="utf-8"))
                if metadata != layout or not complete(path, split):
                    raise RuntimeError(f"Existing fold disagrees with manifest or is incomplete at {path}")
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            print(f"Training {layout['name']} seed {seed} fold {fold}", flush=True)
            with TemporaryDirectory(dir=path.parent) as tmp:
                base.ROOT = Path(tmp)
                base.train([x], labels, *split, settings)
                staged = base.ROOT / f"sparse_{seed}" / path.name
                if not complete(staged, split):
                    raise RuntimeError(f"Incomplete training for {path}")
                (staged / "layout.json").write_text(json.dumps(layout, indent=2) + "\n", encoding="utf-8")
                staged.rename(path)
            torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="manifest.json", help="Manifest path relative to this directory or absolute.")
    parser.add_argument("--layouts", nargs="+", help="Optionally train just the listed layout names.")
    args = parser.parse_args()
    manifest = load_manifest(args.manifest)
    if args.layouts:
        unknown = set(args.layouts) - {row["name"] for row in manifest["layouts"]}
        if unknown:
            parser.error(f"Unknown layout names: {sorted(unknown)}")
    torch.set_num_threads(2)
    torch.set_float32_matmul_precision("high")
    torch.backends.cudnn.allow_tf32 = True
    (full,), labels = base.load("sparse")
    splits = list(fold_ids(len(labels)))
    if [s[0] for s in splits] != manifest["folds"]:
        raise ValueError("Reference folds disagree with manifest")
    for layout in manifest["layouts"]:
        if args.layouts is None or layout["name"] in args.layouts:
            train_layout(full, labels, splits, layout, manifest["seeds"])


if __name__ == "__main__":
    main()
