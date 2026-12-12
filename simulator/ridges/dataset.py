"""Reading and writing the datasets.

One dataset = one material and one polarization, in its own folder, with ONE FILE PER GEOMETRY:

Dataset/
  aSiH/                                         material (config.MATERIAL)
    TE/                                         polarization
      info.json                                 material, polarization, grids, orders, solver, settings
      geometries.csv                            index, P, w, h (nm), file name and quality of every geometry
      aSiH_TE_g0000_P526_w281_h236.npz    all the maps of geometry 0 (see below)
      aSiH_TE_g0001_P....npz
      ...
    TM/
      ...

Content of one geometry file (self-contained, results in float32):
  R, T                [n_lambda, n_theta]             total reflection / transmission maps, all orders included
  R_orders, T_orders  [n_lambda, n_theta, n_orders]   one map per order of the list "orders"
  geometry [3] = (P, w, h) in nm; wavelengths (nm); angles (deg); orders; material; polarization
  max_R_plus_T: largest R + T (quality flag); rcwa_wavelengths: wavelengths recomputed with the RCWA

Order convention: kx_n = kx + 2 pi n / P (kx = k0 sin theta), so for theta > 0 order -1 is the first to
appear. An evanescent order is exactly 0: in transmission if |sin theta + n lambda / P| > n_silica,
in reflection if this quantity exceeds 1.
"""
import csv
import json
import os
from pathlib import Path
import numpy as np

MAPS = ("R", "T", "R_orders", "T_orders")


def folder(root, material, polarization):
    """Folder of one dataset: <root>/<material>/<polarization>."""
    return Path(root)/material/polarization


def file_name(material, polarization, index, geometry):
    """e.g. aSiH_TE_g0042_P526_w281_h236.npz"""
    P, w, h = geometry
    return f"{material}_{polarization}_g{index:04d}_P{P:.0f}_w{w:.0f}_h{h:.0f}.npz"


QUALITY = ("computed", "max_R_plus_T", "rcwa_wavelengths")   # quality columns of geometries.csv


def save_info(folder, info, geometries):
    """Writes info.json and geometries.csv (the list of all planned geometries and their file names)."""
    folder = Path(folder); folder.mkdir(parents=True, exist_ok=True)
    (folder/"info.json").write_text(json.dumps(info, indent=2))
    names = [file_name(info["material"], info["polarization"], i, g) for i, g in enumerate(geometries)]
    _write_geometries(folder, geometries, names, {})


def _write_geometries(folder, geometries, names, quality):
    """geometries.csv: index, P, w, h, file, then the quality columns (empty for geometries not computed yet).
    computed: 1 if the file exists. max_R_plus_T: largest R + T of the geometry (should be <= 1; slightly above
    on a few narrow resonances). rcwa_wavelengths: wavelengths where the modal solver failed and the RCWA was used."""
    tmp = Path(folder)/"geometries.csv.tmp"
    with open(tmp, "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["index", "P_nm", "w_nm", "h_nm", "file", *QUALITY])
        for i, (g, n) in enumerate(zip(geometries, names)):
            q = quality.get(i)
            out.writerow([i, f"{g[0]:.0f}", f"{g[1]:.0f}", f"{g[2]:.0f}", n,
                          *(["1", f"{q[0]:.6f}", q[1]] if q else ["0", "", ""])])
    os.replace(tmp, Path(folder)/"geometries.csv")


def update_quality(folder):
    """Fills the quality columns of geometries.csv from the geometry files (reads two numbers per file).
    Returns the number of computed geometries."""
    folder = Path(folder)
    geometries, names = read_geometries(folder)
    quality = {}
    for i, n in enumerate(names):
        if (folder/n).exists():
            with np.load(folder/n) as f:
                quality[i] = (float(f["max_R_plus_T"]), int(f["rcwa_wavelengths"]))
    _write_geometries(folder, geometries, names, quality)
    return len(quality)


def read_info(folder):
    """Content of info.json, or None if no dataset has been started in this folder."""
    path = Path(folder)/"info.json"
    return json.loads(path.read_text()) if path.exists() else None


def read_geometries(folder):
    """The table of geometries.csv: (geometry array [N, 3], list of file names)."""
    with open(Path(folder)/"geometries.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    return np.array([[float(r["P_nm"]), float(r["w_nm"]), float(r["h_nm"])] for r in rows]), [r["file"] for r in rows]


def save_geometry(folder, name, info, geometry, R, T, R_orders, T_orders, rcwa_wavelengths=0):
    """Writes the file of one geometry. Written under a temporary name then renamed, so that an interrupted
    run never leaves a truncated file (a file that exists is always complete)."""
    path = Path(folder)/name
    tmp = path.with_name(path.stem + ".tmp.npz")
    maps = dict(R=R, T=T, R_orders=R_orders, T_orders=T_orders)
    np.savez_compressed(tmp, geometry=np.asarray(geometry, float), wavelengths=np.asarray(info["wavelengths"]),
                        angles=np.asarray(info["angles"]), orders=np.asarray(info["orders"]),
                        material=info["material"], polarization=info["polarization"],
                        max_R_plus_T=float(np.nanmax(R + T)), rcwa_wavelengths=int(rcwa_wavelengths),
                        **{key: np.asarray(a, np.float32) for key, a in maps.items()})
    os.replace(tmp, path)


def load_geometry(path):
    """One geometry file as a dict (maps, geometry, wavelengths, angles, orders, material, polarization)."""
    with np.load(path) as f:
        data = {key: f[key] for key in f.files}
    data["orders"] = data["orders"].tolist()
    data["material"], data["polarization"] = str(data["material"]), str(data["polarization"])
    data["max_R_plus_T"], data["rcwa_wavelengths"] = float(data["max_R_plus_T"]), int(data["rcwa_wavelengths"])
    return data


def load(folder, maps=MAPS):
    """Gathers the computed geometries of one dataset folder into stacked arrays:
    geometry [N, 3], and for each requested map an array [N, ...] (e.g. T [N, n_lambda, n_theta]).
    maps: which maps to load (the full set can take several GB: load only what you need).
    Geometries not computed yet are skipped; data["index"] gives the index of each loaded geometry."""
    folder = Path(folder)
    data = read_info(folder)
    if data is None:
        raise FileNotFoundError(f"No dataset in {folder.resolve()} (info.json missing)")
    geometries, names = read_geometries(folder)
    done = [i for i, n in enumerate(names) if (folder/n).exists()]
    if not done:
        raise FileNotFoundError(f"No computed geometry in {folder.resolve()}")
    for key in maps:
        data[key] = None
    for k, i in enumerate(done):
        with np.load(folder/names[i]) as f:
            for key in maps:
                if data[key] is None:
                    data[key] = np.empty((len(done),) + f[key].shape, np.float32)
                data[key][k] = f[key]
    data["index"] = np.array(done)
    data["geometry"] = geometries[done]
    data["files"] = [names[i] for i in done]
    data["wavelengths"] = np.array(data["wavelengths"]); data["angles"] = np.array(data["angles"])
    data["folder"] = str(folder)
    return data
