"""Standalone loader for the ridge-grating dataset. Needs only numpy and tqdm; no other file of the project.

The dataset: transmission T and reflection R of 1D ridge gratings on fused silica, as maps over wavelength and
angle of incidence, for TE and TM polarizations, in total and per diffraction order.

Expected folder layout (ROOT is the folder that contains the material folders):

    ROOT/
      aSiH/
        TE/   info.json, geometries.csv, aSiH_TE_g0000_P710_w257_h145.npz, ...   (one file per geometry)
        TM/   ...

Get the data from Hugging Face (pip install huggingface_hub):

    from huggingface_hub import snapshot_download
    ROOT = snapshot_download("phdmustafayucel/rectangular_ridges", repo_type="dataset")

Use:

    import ridge_loader as rl
    rl.available(ROOT)                                    # [("aSiH", "TE"), ("aSiH", "TM")]
    d = rl.training_data(ROOT, "aSiH", "TE")              # T, order 0, whole grid; prints a summary
    d = rl.training_data(ROOT, "aSiH", "TM", wavelength_range=(900, 1300), angle_range=(0, 30), orders=(-1, 0, 1))
    X, Y = d["X"], d["Y"]                                 # X [N, 3] = (P, w, h) in nm; Y [N, n_lambda, n_theta, n_orders]
    train, val, test = rl.split(d)                        # 80 / 10 / 10 % of the geometries
    g = rl.load_geometry(ROOT, "aSiH", "TE", index=42)    # every map of one geometry, as a dict

Or run it directly for a quick check:   python ridge_loader.py ROOT

Conventions. Geometry: period P, ridge width w, ridge height h, in nm. Angle of incidence in air, in degrees.
TE: electric field along the ridges; TM: magnetic field along the ridges.
Diffraction order n: kx_n = kx + 2 pi n / P with kx = k0 sin(theta), so for theta > 0 order -1 is the first to
appear. An order that does not propagate is exactly 0. The sum over all orders is the total R or T.
"""
import csv
import json
import sys
from pathlib import Path
import numpy as np
from tqdm import tqdm


def _folder(root, material, polarization):
    folder = Path(root)/material/polarization
    if not (folder/"info.json").exists():
        raise FileNotFoundError(f"no dataset in {folder} (found under {root}: {available(root)})")
    return folder


def _table(folder):
    """geometries.csv: (array [N, 3] of P, w, h in nm; list of file names)."""
    with open(folder/"geometries.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    return np.array([[float(r["P_nm"]), float(r["w_nm"]), float(r["h_nm"])] for r in rows]), [r["file"] for r in rows]


def available(root):
    """(material, polarization) pairs found under root, e.g. [("aSiH", "TE"), ("aSiH", "TM")]."""
    return sorted((p.parent.parent.name, p.parent.name) for p in Path(root).glob("*/*/info.json"))


def geometries(root, material, polarization):
    """All geometries of a dataset, [N, 3] = (P, w, h) in nm, in index order. Loads no map."""
    return _table(_folder(root, material, polarization))[0]


def load_geometry(root, material, polarization, index=None, P=None, w=None, h=None):
    """Every map of one geometry, as a dict. Give its index, or dimensions in nm (the closest geometry is used;
    omitted dimensions are ignored).

    Keys: R, T [n_lambda, n_theta]; R_orders, T_orders [n_lambda, n_theta, n_orders]; orders (list);
    wavelengths (nm); angles (deg); geometry (P, w, h); material; polarization; index.
    """
    folder = _folder(root, material, polarization)
    table, names = _table(folder)
    if index is None:
        wanted = [(c, v) for c, v in enumerate((P, w, h)) if v is not None]
        if not wanted:
            raise ValueError("give index, or at least one of P, w, h")
        present = np.array([(folder/n).exists() for n in names])              # only the files that are there
        index = int(np.argmin(np.where(present, sum((table[:, c] - v)**2 for c, v in wanted), np.inf)))
    if not (folder/names[index]).exists():
        raise FileNotFoundError(f"geometry {index} is not in {folder} ({names[index]})")
    with np.load(folder/names[index]) as f:
        data = {key: f[key] for key in f.files}
    data["orders"] = data["orders"].tolist()
    data["material"], data["polarization"], data["index"] = str(data["material"]), str(data["polarization"]), index
    return data


def training_data(root, material="aSiH", polarizations="TE", wavelength_range=None, angle_range=None, orders=(0,),
                  quantity="T", verbose=True):
    """Arrays ready to train a model: the geometries X and the maps Y of every geometry of the dataset.

    polarizations:    "TE", "TM", or ["TE", "TM"] (then only the geometries present for both are kept).
    wavelength_range: (min, max) in nm, bounds included; None = the whole range.
    angle_range:      (min, max) in degrees, bounds included; None = the whole range.
    orders:           diffraction orders to extract, e.g. (0,) (default) or (-1, 0, 1); "all" = every stored order;
                      "total" = the total map (sum of all orders) instead of separate orders.
    quantity:         "T" (transmission) or "R" (reflection).
    verbose:          prints the progress and a summary of what was loaded.

    Returns a dict:
      X            [N, 3]                               (P, w, h) in nm
      Y            [N, n_lambda, n_theta, n_orders]     float32; with several polarizations:
                   [N, n_pol, n_lambda, n_theta, n_orders]. The last axis has size 1 for "total".
      wavelengths [n_lambda], angles [n_theta], orders (list, or "total"), polarizations (list),
      index [N] (geometry index, the g0042 of the file names), quantity, material.
    """
    if quantity not in ("T", "R"):
        raise ValueError('quantity must be "T" or "R"')
    pols = [polarizations] if isinstance(polarizations, str) else list(polarizations)
    folders = [_folder(root, material, p) for p in pols]
    info = json.loads((folders[0]/"info.json").read_text())
    table = _table(folders[0])[0]
    names = [_table(folder)[1] for folder in folders]
    done = [i for i in range(min(len(n) for n in names)) if all((f/n[i]).exists() for f, n in zip(folders, names))]
    if not done:
        raise FileNotFoundError(f"no geometry file found for {material} {pols} under {root}")

    lam, ang, stored = np.array(info["wavelengths"]), np.array(info["angles"]), list(info["orders"])
    keep_lam = _in_range(lam, wavelength_range, "wavelength_range", "nm")
    keep_ang = _in_range(ang, angle_range, "angle_range", "deg")
    if isinstance(orders, str) and orders == "total":
        key, columns, kept_orders = quantity, None, "total"
    else:
        kept_orders = stored if isinstance(orders, str) and orders == "all" else [int(n) for n in np.atleast_1d(orders)]
        missing = [n for n in kept_orders if n not in stored]
        if missing:
            raise ValueError(f"orders {missing} are not stored in this dataset (stored: {stored})")
        key, columns = f"{quantity}_orders", [stored.index(n) for n in kept_orders]

    shape = (len(done), len(pols), int(keep_lam.sum()), int(keep_ang.sum()), len(columns) if columns else 1)
    if verbose:
        print(f"Loading {quantity} of {material} {'+'.join(pols)}: {len(done)} geometries "
              f"({len(table) - len(done)} missing), {shape[2]} wavelengths x {shape[3]} angles x {shape[4]} "
              f"order(s), {np.prod(shape)*4/1e6:.0f} MB")
    Y = np.empty(shape, np.float32)
    for k, i in enumerate(tqdm(done, disable=not verbose, desc="   loading", unit="geom")):
        for p, (folder, n) in enumerate(zip(folders, names)):
            with np.load(folder/n[i]) as f:
                Z = f[key][keep_lam][:, keep_ang]
                Y[k, p] = Z[..., None] if columns is None else Z[..., columns]
    data = dict(X=table[done], Y=Y if len(pols) > 1 else Y[:, 0], wavelengths=lam[keep_lam], angles=ang[keep_ang],
                orders=kept_orders, polarizations=pols, index=np.array(done), quantity=quantity, material=material)
    if verbose:
        summary(data)
    return data


def _in_range(values, bounds, name, unit):
    """Mask of the grid values inside bounds = (min, max), bounds included; everything if bounds is None."""
    if bounds is None:
        return np.ones(len(values), bool)
    keep = (values >= min(bounds)) & (values <= max(bounds))
    if not keep.any():
        raise ValueError(f"{name} = {tuple(bounds)} {unit} contains no point of the grid "
                         f"({values[0]:g} to {values[-1]:g} {unit})")
    return keep


def summary(data):
    """Prints what training_data loaded, and whether the values look sound (no NaN, all within [0, 1])."""
    X, Y, lam, ang = data["X"], data["Y"], data["wavelengths"], data["angles"]
    bad = int(np.isnan(Y).sum())
    step = lambda v: f", step {v[1] - v[0]:g}" if len(v) > 1 else ""
    print(f"Loaded: X {X.shape} = (P, w, h) in nm | Y {Y.shape} {Y.dtype} = {data['quantity']}")
    print("   Y axes:       geometry" + (", polarization" if len(data["polarizations"]) > 1 else "")
          + ", wavelength, angle, order")
    print(f"   polarization: {', '.join(data['polarizations'])} | orders: {data['orders']}")
    print(f"   wavelengths:  {lam[0]:g} to {lam[-1]:g} nm ({len(lam)} points{step(lam)})")
    print(f"   angles:       {ang[0]:g} to {ang[-1]:g} deg ({len(ang)} points{step(ang)})")
    print("   geometries:   " + ", ".join(f"{n} {X[:, c].min():g}-{X[:, c].max():g}" for c, n in enumerate("Pwh")) + " nm")
    print(f"   values:       min {np.nanmin(Y):.4f}, max {np.nanmax(Y):.4f}, mean {np.nanmean(Y):.4f} | "
          f"{'no NaN' if bad == 0 else f'{bad} NaN'}")
    print("   OK" if bad == 0 and np.nanmin(Y) >= -1e-6 and np.nanmax(Y) <= 1.01 else "   WARNING: values outside [0, 1] or NaN")


def split(data, fractions=(0.8, 0.1, 0.1), seed=0):
    """Random split of a training_data dict by geometry: returns one dict per fraction (train, validation, test, ...),
    each with its own X, Y and index; the other keys are shared. Same seed -> same split."""
    order = np.random.default_rng(seed).permutation(len(data["X"]))
    cuts = np.round(np.cumsum(fractions)/np.sum(fractions)*len(order)).astype(int)
    return [dict(data, X=data["X"][part], Y=data["Y"][part], index=data["index"][part])
            for part in np.split(order, cuts[:-1])]


if __name__ == "__main__":                       # quick check: python ridge_loader.py ROOT
    root = sys.argv[1] if len(sys.argv) > 1 else "Dataset"
    found = available(root)
    print(f"Datasets under {root}: {found}")
    for material, polarization in found:
        d = training_data(root, material, polarization)
        train, val, test = split(d)
        print(f"   split: {len(train['X'])} train, {len(val['X'])} validation, {len(test['X'])} test\n")
