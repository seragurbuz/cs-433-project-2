"""Pack one complete five-fold study without repeating the same splits for every model."""
import numpy as np

from .run import HERE, STUDY


ARCHIVE = HERE / "fold_predictions.npz"
SHARED = ("fold", "train", "val", "test", "truth")
PER_RUN = ("recipe", "selected", "final", "best_epoch", "history", "seconds", "updates", "parameters")


def pack(folder, seed):
    """Collect all model results in memory before writing any output."""
    files = {name: [folder / name / f"fold{i}.npz" for i in range(1, 6)] for name in STUDY}
    missing = [path for paths in files.values() for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Incomplete ablation study. Missing {len(missing)} fold files, including {missing[0]}. "
            "Finish training with --runs study or omit --local to check the bundled results."
        )
    arrays = {"seed": np.asarray(seed)}
    for name, paths in files.items():
        rows = []
        for path in paths:
            with np.load(path, allow_pickle=False) as fold:
                np.testing.assert_equal(fold["seed"].item(), seed)
                rows.append(dict(fold))
        for key in SHARED:
            values = np.stack([row[key] for row in rows])
            if key in arrays:
                np.testing.assert_array_equal(arrays[key], values, err_msg=f"{name}/{key}")
            else:
                arrays[key] = values
        for key in PER_RUN:
            arrays[f"{name}__{key}"] = np.stack([row[key] for row in rows])
    return arrays


def records(arrays):
    """Yield one model at a time, with one row per fold in the trainer's format."""
    expected = {"seed", *SHARED} | {f"{name}__{key}" for name in STUDY for key in PER_RUN}
    if set(arrays) != expected:
        raise ValueError("Incomplete or unrecognized ablation archive")
    shared = {key: arrays[key] for key in SHARED}
    for name in STUDY:
        values = {key: arrays[f"{name}__{key}"] for key in PER_RUN}
        columns = {**shared, **values}
        if any(len(column) != 5 for column in columns.values()):
            raise ValueError(f"Expected five folds for {name}")
        yield name, [{key: column[i] for key, column in columns.items()} for i in range(5)]
