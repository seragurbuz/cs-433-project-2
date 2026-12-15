"""Practical functions shared by mlp.py, cnn.py, flow.py and the notebooks of tutorial/.

Reading
    load_simulations()          simulated maps with the tabulated index: geometry (P, w, h) only    -> MLP, CNN
    load_index_simulations()    simulated maps with the ridge index sampled too (6 parameters)       -> flow
    load_measurement()          the measured maps of measured_data/, on the grid of the simulations
    read_folder(), load_geometry()   one dataset folder, one file (simulated or measured: same format)
Parameters
    box_limits(), to_unit(), from_unit(), to_logit(), from_logit()
Maps
    process_maps()              everything that can be done to a map: noise, blur, shift, intensity errors ...
    fill_missing(), pixel_statistics()
Results
    split(), print_errors(), plot_maps(), plot_predictions()

A map is always T[polarization (TE, TM), wavelength, angle]; a batch of maps is [N, 2, n_wavelengths, n_angles].
Lengths are in nm, angles in degrees.
"""
import csv
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

WAVELENGTHS = np.arange(600.0, 1201.0, 4.0)        # 151 points: the range of the measurement
ANGLES = np.arange(0.0, 81.0, 2.0)                 # 41 points

NAMES = ["P", "w", "h", "a", "b", "k_scale"]       # period, ridge width, height; index offset, dispersion, absorption
DESIGN = (300.0, 200.0, 490.0)                     # P, w, h of the measured sample, as designed

# Ranges in which the simulated gratings were drawn: P (nm), w/P, h (nm). "broad" is also the range of Dataset/.
GEOMETRY_BOXES = {
    "broad": ((200, 1000), (0.20, 0.80), (100, 1200)),
    "medium": ((200, 600), (0.30, 0.80), (200, 900)),
    "focused": ((250, 400), (0.40, 0.80), (300, 600)),
    "narrow": ((280, 340), (0.55, 0.75), (400, 500)),
}
INDEX_BOX = ((-0.15, 0.15), (-0.06, 0.06), (0.5, 2.0))     # a, b, k_scale: the same for every box

# Colours of the figures
TURQUOISE, COBALT, RED, SAFFRON, INK, IVORY = "#0E9AA7", "#1F4E9C", "#C0392B", "#D9941A", "#12303F", "#FBF7EE"
MAP_COLOURS = [IVORY, "#9ED6D3", TURQUOISE, COBALT, "#0B1F3A"]


# ----------------------------------------------------------------------------------------------------- reading

def read_folder(folder):
    """One dataset folder (Dataset/aSiH/TE, measured_data/TM, ...): its info.json, the table of geometries
    [N, 3] = (P, w, h) and the name of the file of each geometry."""
    folder = Path(folder)
    info = json.loads((folder/"info.json").read_text())
    with open(folder/"geometries.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    table = np.array([[float(r["P_nm"]), float(r["w_nm"]), float(r["h_nm"])] for r in rows])
    return info, table, [r["file"] for r in rows]


def load_geometry(folder, index=0):
    """Everything stored for one geometry of a folder, as a dictionary: T [n_wavelengths, n_angles], wavelengths,
    angles, geometry (P, w, h), ... The measured data are read the same way: load_geometry("measured_data/TE")."""
    folder = Path(folder)
    file = read_folder(folder)[2][index]
    with np.load(folder/file) as f:
        return {key: f[key] for key in f.files}


def _positions(grid, wanted, what):
    """Where the wanted values are in the stored grid."""
    where = np.searchsorted(grid, wanted)
    if where.max() >= len(grid) or not np.allclose(grid[where], wanted):
        raise ValueError(f"the requested {what} are not all on the grid of the dataset "
                         f"({grid[0]:g} to {grid[-1]:g}, step {grid[1] - grid[0]:g})")
    return where


def load_simulations(material="aSiH", wavelengths=WAVELENGTHS, angles=ANGLES, root=ROOT/"Dataset"):
    """Load zero-order transmission for gratings that have both TE and TM files in Dataset/<material>/.

    Returns a dictionary: maps [N, 2, n_wavelengths, n_angles], params [N, 3] = (P, w, h), names, wavelengths,
    angles, box. The first load reads one file per geometry and polarization, which can take a few minutes.
    Later loads reuse cache/ by material and grid. Remove the matching cache file after updating the source data.
    """
    wavelengths, angles = np.asarray(wavelengths, float), np.asarray(angles, float)
    cache = ROOT/"cache"/(f"{material}_{wavelengths[0]:g}-{wavelengths[-1]:g}nm_{len(wavelengths)}"
                          f"_{angles[0]:g}-{angles[-1]:g}deg_{len(angles)}.npz")
    if cache.exists():
        with np.load(cache) as f:
            maps, params = f["maps"], f["params"]
    else:
        folders = [Path(root)/material/pol for pol in ("TE", "TM")]
        info, table, _ = read_folder(folders[0])
        files = [read_folder(folder)[2] for folder in folders]
        computed = [i for i in range(len(table)) if all((d/names[i]).exists() for d, names in zip(folders, files))]
        rows = _positions(np.array(info["wavelengths"]), wavelengths, "wavelengths")
        columns = _positions(np.array(info["angles"]), angles, "angles")
        order_0 = list(info["orders"]).index(0)
        maps = np.empty((len(computed), 2, len(wavelengths), len(angles)), np.float32)
        print(f"reading {len(computed)} geometries of {Path(root)/material} (only the first time) ...", flush=True)
        for n, i in enumerate(computed):
            for p, (folder, names) in enumerate(zip(folders, files)):
                with np.load(folder/names[i]) as f:
                    maps[n, p] = f["T_orders"][rows][:, columns, order_0]
        params = table[computed]
        cache.parent.mkdir(exist_ok=True)
        np.savez(cache, maps=maps, params=params)
    return dict(maps=maps, params=params, names=NAMES[:3], wavelengths=wavelengths, angles=angles, box="broad")


def load_index_simulations(box="focused", root=ROOT):
    """Simulated gratings whose ridge index was drawn too: n = n_table + a + b ((1100/lambda)^2 - 1), k = k_scale k_table.

    box: "broad", "medium", "focused" or "narrow" (see GEOMETRY_BOXES): the smaller the box, the denser the
    simulations around the measured sample. Returns the same dictionary as load_simulations, with
    params [N, 6] = (P, w, h, a, b, k_scale). The few maps that the solver could not compute (NaN) are left out.
    """
    folder = Path(root)/("Dataset_index" if box == "broad" else f"Dataset_index_{box}")/"aSiH"
    files = sorted(folder.glob("chunk_*.npz"))
    if not files:
        raise FileNotFoundError(f"no simulation in {folder}")
    chunks = [np.load(f) for f in files]
    params = np.concatenate([c["params"] for c in chunks]).astype(float)
    maps = np.concatenate([c["T"] for c in chunks]).astype(np.float32)
    computed = np.isfinite(maps).all((1, 2, 3))
    return dict(maps=maps[computed], params=params[computed], names=NAMES, wavelengths=chunks[0]["wavelengths"],
                angles=chunks[0]["angles"], box=box)


def load_measurement(wavelengths=WAVELENGTHS, angles=ANGLES, folder=ROOT/"measured_data"):
    """The measured sample on the grid of the simulations: [2 (TE, TM), n_wavelengths, n_angles], NaN where there
    was no signal. The measurement has one point per nm: each wavelength of the grid takes the median of the
    measured points around it, which also removes isolated spikes."""
    wavelengths, angles = np.asarray(wavelengths, float), np.asarray(angles, float)
    step = wavelengths[1] - wavelengths[0]
    maps = np.full((2, len(wavelengths), len(angles)), np.nan, np.float32)
    for p, pol in enumerate(("TE", "TM")):
        g = load_geometry(Path(folder)/pol)
        column = np.abs(g["angles"][None] - angles[:, None]).argmin(1)          # the measured angle closest to each
        measured_there = np.abs(g["angles"][column] - angles) < 0.3
        for i, wavelength in enumerate(wavelengths):
            near = np.abs(g["wavelengths"] - wavelength) <= step/2
            values = g["T"][near][:, column]
            for j in range(len(angles)):
                seen = values[:, j][np.isfinite(values[:, j])]
                if len(seen):
                    maps[p, i, j] = np.median(seen)
        maps[p][:, ~measured_there] = np.nan
    return maps


def fill_missing(measured, fill, largest=1.6):
    """A network cannot take NaN: the missing pixels, and the absurd ones (T > largest), take the value of `fill`
    (use the mean training map). Returns the filled map and the fraction of pixels that were replaced."""
    measured = np.array(measured, np.float32)
    fill = fill.cpu().numpy() if torch.is_tensor(fill) else np.asarray(fill)
    bad = ~np.isfinite(measured) | (measured > largest)
    measured[bad] = np.broadcast_to(fill, measured.shape)[bad]
    return measured, float(bad.mean())


def split(n, seed=0):
    """Random indices of the training (80 %), validation (10 %) and test (10 %) sets. Same seed, same split."""
    order = np.random.default_rng(seed).permutation(n)
    tenth = max(n//10, 1)
    return order[2*tenth:], order[tenth:2*tenth], order[:tenth]


def pixel_statistics(maps):
    """Mean and spread of every pixel over the training maps, to give the network inputs of comparable size.
    The spread is slightly raised (+0.02) so that pixels that never change are not blown up."""
    return maps.mean(0), maps.std(0) + 0.02


# -------------------------------------------------------------------------------------------------- parameters
# A network learns better numbers between 0 and 1 than nanometres. The width is learned as w/P (the fill factor)
# because the range of w depends on P.

def box_limits(box="broad", n_params=3):
    """Lower and upper limits of the first n_params parameters (P, w/P, h, a, b, k_scale) for one box."""
    limits = np.array(GEOMETRY_BOXES[box] + INDEX_BOX, float)[:n_params]
    return limits[:, 0], limits[:, 1]


def to_unit(params, lo, hi):
    """(P, w, h, ...) in physical units -> numbers between 0 and 1: 0 is the lower limit of the box, 1 the upper."""
    scaled = np.array(params, float)
    scaled[..., 1] = scaled[..., 1]/scaled[..., 0]
    return (scaled - lo)/(hi - lo)


def from_unit(unit, lo, hi, sigma=None):
    """Convert normalized parameters back to physical units.

    If sigma is given, return (params, sigma) with standard deviations in physical units. The width uncertainty
    uses first-order propagation and assumes independent errors in P and w/P.
    """
    scaled = lo + np.asarray(unit, float)*(hi - lo)
    params = scaled.copy()
    params[..., 1] = scaled[..., 1]*scaled[..., 0]
    if sigma is None:
        return params
    sigma = np.asarray(sigma, float)*(hi - lo)
    sigma[..., 1] = np.hypot(scaled[..., 1]*sigma[..., 0], scaled[..., 0]*sigma[..., 1])
    return params, sigma


def to_logit(params, lo, hi, margin=1e-4):
    """(P, w, h, ...) -> numbers without limits, for the flow: logit(u) = log(u / (1 - u)) of the unit value u."""
    unit = np.clip(to_unit(params, lo, hi), margin, 1 - margin)
    return np.log(unit/(1 - unit))


def from_logit(value, lo, hi):
    """The inverse of to_logit. Whatever the value, the result stays inside the box."""
    return from_unit(1/(1 + np.exp(-np.asarray(value, float))), lo, hi)


# -------------------------------------------------------------------------------------------- processing of maps
# Ready-made settings for process_maps (use them as process_maps(x, **BENCH)).
PLAIN = dict(noise=0.01, level=0.05)                                   # detector noise, +-5 % of intensity
BENCH = dict(noise=0.01, level=0.35, shape=0.15,                       # + what an optical bench does to a map:
             blur_angle=(0, 2), blur_wavelength=(0, 10))               # beam divergence, spectral resolution
INSTRUMENT = dict(BENCH, shift_angle=(-1.5, 1.5), drop=(0, 0.9), stray=(0, 0.05))    # + offset, lost light, stray light


def process_maps(maps, noise=0.0, level=0.0, shape=0.0, blur_angle=0.0, blur_wavelength=0.0, shift_angle=0.0,
                 shift_wavelength=0.0, drop=0.0, cos_power=0.0, stray=0.0, lorentzian=False, wavelengths=WAVELENGTHS,
                 angles=ANGLES, return_values=False):
    """Applies to simulated maps what a real measurement does to them. Everything is off by default.

    maps: [N, 2, n_wavelengths, n_angles] or one map [2, n_wavelengths, n_angles]; torch tensor or numpy array
    (the result has the type of the input).

    Settings of the instrument. Each one is a number (the same for all maps), a pair (low, high) (drawn uniformly
    for each map) or a tensor [N] (your own values):
      blur_angle        width (sigma, deg) of a blur along the angle: divergence of the beam
      blur_wavelength   width (sigma, nm) of a blur along the wavelength: spectral resolution
      shift_angle       offset of the angle scale (deg): the zero of the rotation stage
      shift_wavelength  offset of the wavelength scale (nm): calibration of the spectrometer
      drop              light lost at large angles: T is multiplied by 1 - drop (angle / 80 deg)^2, one drop per
                        polarization (the beam footprint grows and leaves the detector)
      cos_power         another law for the same loss: T is multiplied by cos(angle)^p, one p per polarization.
                        Give ((low_TE, high_TE), (low_TM, high_TM)) to draw TE and TM in different ranges
      stray            constant added to T: stray light
      lorentzian        True: the two blurs have Lorentzian wings (the width is then the half width at half maximum)
    Random errors (their size is given; a new error is drawn for every map):
      level             each polarization is multiplied by a factor between 1 - level and 1 + level: error on the
                        reference spectrum or on the power
      shape             the same, slowly varying with wavelength and angle (polynomial of degree 2 in each)
      noise             Gaussian noise of this standard deviation on every pixel: detector noise

    return_values=True also returns the drawn instrument settings, {name: tensor [N] or [N, 2]}: the flow uses
    them to learn the instrument together with the geometry.
    """
    is_numpy, single = not torch.is_tensor(maps), np.ndim(maps) == 3
    x = torch.as_tensor(maps, dtype=torch.float32, device=DEVICE if is_numpy else None)
    x = x[None] if single else x
    n, values = len(x), {}
    angles_t = torch.as_tensor(np.asarray(angles), dtype=x.dtype, device=x.device)
    step_wavelength, step_angle = float(wavelengths[1] - wavelengths[0]), float(angles[1] - angles[0])

    def setting(name, value, size=(n,)):
        """The value of one setting for every map, or None when it is switched off."""
        if torch.is_tensor(value):
            values[name] = value.to(x).reshape(size)
        elif isinstance(value, (tuple, list)) and isinstance(value[0], (tuple, list)):     # one range per column
            low, high = (torch.tensor([float(v[k]) for v in value], device=x.device) for k in (0, 1))
            values[name] = low + (high - low)*torch.rand(size, device=x.device)
        elif isinstance(value, (tuple, list)):
            values[name] = value[0] + (value[1] - value[0])*torch.rand(size, device=x.device)
        elif value:
            values[name] = torch.full(size, float(value), device=x.device)
        return values.get(name)

    kind = "lorentz" if lorentzian else "gauss"
    if (width := setting("blur_angle", blur_angle)) is not None:
        x = _blur(x, width/step_angle, axis=3, kind=kind)
    if (width := setting("blur_wavelength", blur_wavelength)) is not None:
        x = _blur(x, width/step_wavelength, axis=2, kind=kind)
    if (offset := setting("shift_angle", shift_angle)) is not None:
        x = _shift(x, offset/step_angle, axis=3)
    if (offset := setting("shift_wavelength", shift_wavelength)) is not None:
        x = _shift(x, offset/step_wavelength, axis=2)
    if (lost := setting("drop", drop, (n, 2))) is not None:
        x = x*(1 - lost[:, :, None, None]*(angles_t/80.0)**2)
    if (power := setting("cos_power", cos_power, (n, 2))) is not None:
        x = x*torch.cos(torch.deg2rad(angles_t)).clamp_min(0)**power[:, :, None, None]
    if (added := setting("stray", stray)) is not None:
        x = x + added[:, None, None, None]
    if level:
        x = x*(1 + level*(2*torch.rand(n, 2, 1, 1, device=x.device) - 1))
    if shape:
        basis = _smooth_basis(x.shape[2], x.shape[3], x.device)                         # [8, L, A]
        coefficients = shape*(2*torch.rand(n, 2, len(basis), 1, 1, device=x.device) - 1)
        x = x*(1 + (coefficients*basis).sum(2))
    if noise:
        x = x + noise*torch.randn_like(x)

    x = x[0] if single else x
    x = x.cpu().numpy() if is_numpy else x
    return (x, values) if return_values else x


def _blur(x, width, axis, kind="gauss"):
    """Blurs every map of x [N, 2, L, A] along one axis (2: wavelength, 3: angle), each map with its own width
    [N] in pixels. The edges are repeated, so the blur does not darken the borders of the map."""
    n, channels = x.shape[:2]
    reach = min(int(math.ceil((3 if kind == "gauss" else 8)*float(width.max()))), x.shape[axis] - 1)
    if reach == 0:
        return x
    distance = torch.arange(-reach, reach + 1, device=x.device, dtype=x.dtype)[None]
    width = width.clamp_min(1e-3)[:, None]
    kernel = torch.exp(-0.5*(distance/width)**2) if kind == "gauss" else 1/(1 + (distance/width)**2)
    kernel = (kernel/kernel.sum(1, keepdim=True)).repeat_interleave(channels, 0)        # one kernel per map
    kernel = kernel.view(-1, 1, 2*reach + 1, 1) if axis == 2 else kernel.view(-1, 1, 1, 2*reach + 1)
    padding = (0, 0, reach, reach) if axis == 2 else (reach, reach, 0, 0)
    padded = F.pad(x.reshape(1, n*channels, *x.shape[2:]), padding, mode="replicate")
    return F.conv2d(padded, kernel, groups=n*channels).view_as(x)


def _shift(x, pixels, axis):
    """Moves every map of x along one axis by its own number of pixels [N] (linear interpolation between the
    two neighbours; the edges are held)."""
    size = x.shape[axis]
    position = (torch.arange(size, device=x.device, dtype=x.dtype)[None] - pixels[:, None]).clamp(0, size - 1)
    left = position.floor().long().clamp(max=size - 2)
    weight = position - left
    if axis == 3:
        left = left[:, None, None, :].expand(-1, x.shape[1], x.shape[2], -1)
        weight = weight[:, None, None, :]
    else:
        left = left[:, None, :, None].expand(-1, x.shape[1], -1, x.shape[3])
        weight = weight[:, None, :, None]
    return torch.gather(x, axis, left)*(1 - weight) + torch.gather(x, axis, left + 1)*weight


def _smooth_basis(n_wavelengths, n_angles, device):
    """The 8 slow shapes lambda^i theta^j (i, j = 0, 1, 2, without the constant), with both axes scaled to [-1, 1]."""
    wavelength = torch.linspace(-1, 1, n_wavelengths, device=device)
    angle = torch.linspace(-1, 1, n_angles, device=device)
    return torch.stack([torch.outer(wavelength**i, angle**j) for i in range(3) for j in range(3) if i + j > 0])


# ------------------------------------------------------------------------------------------------------- results

def print_errors(predicted, truth, names=NAMES[:3], title="mean |error|"):
    """Prints the mean absolute error of each parameter and returns it."""
    error = np.abs(np.asarray(predicted) - np.asarray(truth)).mean(0)
    print(f"{title}: " + ", ".join(f"{name} {e:.3g}" for name, e in zip(names, error)))
    return error


def _style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": INK, "axes.labelcolor": INK, "xtick.color": INK,
                         "ytick.color": INK, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False})
    return plt


def plot_maps(maps, titles=None, wavelengths=WAVELENGTHS, angles=ANGLES, largest=1.1, path=None):
    """Draws maps side by side. maps: one map [2, L, A] or a list of maps; each gives a TE and a TM panel."""
    from matplotlib.colors import LinearSegmentedColormap
    plt = _style()
    maps = list(maps) if isinstance(maps, (list, tuple)) else [maps]
    maps = [m.detach().cpu().numpy() if torch.is_tensor(m) else np.asarray(m) for m in maps]
    titles = titles or [""]*len(maps)
    colours = LinearSegmentedColormap.from_list("iznik", MAP_COLOURS)
    fig, axes = plt.subplots(2, len(maps), figsize=(3.6*len(maps) + 0.8, 6.2), squeeze=False, sharex=True, sharey=True)
    for column, (one_map, title) in enumerate(zip(maps, titles)):
        for row, polarization in enumerate(("TE", "TM")):
            ax = axes[row, column]
            image = ax.pcolormesh(angles, wavelengths, one_map[row], cmap=colours, vmin=0, vmax=largest,
                                  shading="nearest", rasterized=True)
            ax.set_title(f"{title}  {polarization}".strip(), fontsize=11)
            if row == 1:
                ax.set_xlabel("angle of incidence (deg)")
            if column == 0:
                ax.set_ylabel("wavelength (nm)")
    fig.colorbar(image, ax=axes, label="transmission T", fraction=0.03, pad=0.02)
    return _finish(fig, path)


def plot_predictions(truth, predicted, sigma=None, names=NAMES[:3], colour=COBALT, title="", path=None):
    """Predicted against true value of each parameter on the test set (top) and the error (bottom).
    sigma: the error bars announced by the model (drawn as +-2 sigma)."""
    plt = _style()
    truth, predicted = np.asarray(truth), np.asarray(predicted)
    count = len(names)
    fig, axes = plt.subplots(2, count, figsize=(4.4*count, 6.6), height_ratios=[3, 1.5], sharex="col", squeeze=False)
    for i, name in enumerate(names):
        top, bottom = axes[0, i], axes[1, i]
        error = predicted[:, i] - truth[:, i]
        limits = [truth[:, i].min(), truth[:, i].max()]
        top.plot(limits, limits, color=INK, lw=1, ls="--")
        bottom.axhline(0, color=INK, lw=1, ls="--")
        if sigma is not None:
            top.errorbar(truth[:, i], predicted[:, i], yerr=2*np.asarray(sigma)[:, i], fmt="none", ecolor=colour,
                         alpha=0.18, lw=0.7)
        top.scatter(truth[:, i], predicted[:, i], s=11, color=colour, alpha=0.6, lw=0)
        bottom.scatter(truth[:, i], error, s=9, color=colour, alpha=0.6, lw=0)
        top.set_title(f"{name}: mean |error| {np.abs(error).mean():.3g}", fontweight="bold")
        bottom.set_xlabel(f"true {name}")
        reach = 1.15*np.percentile(np.abs(error), 99.5) + 1e-12
        bottom.set_ylim(-reach, reach)
        for ax in (top, bottom):
            ax.grid(color=INK, alpha=0.08, lw=0.6)
    axes[0, 0].set_ylabel("predicted")
    axes[1, 0].set_ylabel("predicted - true")
    if title:
        fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    return _finish(fig, path)


def _finish(fig, path):
    """Saves the figure if a path is given; shows it in a notebook, closes it in a script."""
    import matplotlib
    import matplotlib.pyplot as plt
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=200)
        print(f"figure: {path}")
    if "inline" in matplotlib.get_backend().lower():
        plt.show()
    else:
        plt.close(fig)
    return fig
