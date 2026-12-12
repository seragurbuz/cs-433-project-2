"""Solver choice: "modal" if it is the fastest at sufficient accuracy, otherwise "rcwa"."""
import copy
import time
import numpy as np
from . import modal, rcwa, materials

SOLVERS = {"modal": modal.solve, "rcwa": rcwa.solve}


class Problem:
    """Everything that does not depend on the geometry: grids, indices, solver settings."""

    def __init__(self, cfg):
        self.material = cfg.MATERIAL
        self.wavelengths = np.linspace(*cfg.WAVELENGTHS_NM[:2], int(cfg.WAVELENGTHS_NM[2]))
        self.angles = np.linspace(*cfg.ANGLES_DEG[:2], int(cfg.ANGLES_DEG[2]))
        self.polarizations = tuple(cfg.POLARIZATIONS)
        if cfg.DIFFRACTION_ORDERS == "propagating":
            self.orders = propagating_orders(self.wavelengths, self.angles, cfg.PERIOD_NM)
        else:
            self.orders = tuple(int(n) for n in cfg.DIFFRACTION_ORDERS)
        self.ridge_index = materials.load_index(cfg.MATERIAL_FILE)
        self.n_ridge = self.ridge_index(self.wavelengths)
        self.n_sub = materials.silica_index(self.wavelengths)
        self.harmonics = {"modal": cfg.MODAL_HARMONICS, "rcwa": cfg.RCWA_HARMONICS}
        modal.GPU_MEMORY_MB = getattr(cfg, "GPU_MEMORY_MB", modal.GPU_MEMORY_MB)

    def on_grid(self, wavelengths, angles):
        """The same problem on another grid (wavelengths in nm, angles in degrees)."""
        other = copy.copy(self)
        other.wavelengths, other.angles = np.asarray(wavelengths, float), np.asarray(angles, float)
        other.n_ridge, other.n_sub = self.ridge_index(other.wavelengths), materials.silica_index(other.wavelengths)
        return other

    def only(self, polarization):
        """The same problem restricted to one polarization ("TE" or "TM")."""
        other = copy.copy(self)
        other.polarizations = (polarization,)
        return other

    def coarse(self, max_wavelengths=21, max_angles=7):
        """The same problem on a lighter grid: used to measure accuracy at low cost."""
        return self.on_grid(self.wavelengths[::max(1, len(self.wavelengths)//max_wavelengths)],
                            self.angles[::max(1, len(self.angles)//max_angles)])

    def run(self, solver, geometry, harmonics=None, orders=None):
        """R, T [n_pol, n_lambda, n_theta] and R_orders, T_orders [n_pol, n_lambda, n_theta, n_orders]
        for one geometry (P, w, h). By default, the orders of config.DIFFRACTION_ORDERS."""
        P, w, h = geometry
        harmonics = harmonics or self.harmonics[solver]
        orders = self.orders if orders is None else tuple(orders)
        results = [SOLVERS[solver](P, w, h, self.wavelengths, self.angles, pol, self.n_ridge, self.n_sub, harmonics,
                                   orders) for pol in self.polarizations]
        return tuple(np.array([r[i] for r in results]) for i in range(4))

    def run_safely(self, solver, geometry):
        """Like run, but the wavelengths where the modal solver fails (NaN: a root was not found) are recomputed
        with the RCWA (only them: the RCWA is much slower). In practice this is rare or never happens.
        Returns (R, T, R_orders, T_orders, number of wavelengths recomputed)."""
        out = self.run(solver, geometry)
        holes = np.zeros(len(self.wavelengths), bool)
        for a in out:                                                       # a wavelength with a NaN anywhere
            holes |= np.isnan(a).reshape(a.shape[0], a.shape[1], -1).any(axis=(0, 2))
        if holes.any():
            patch = self.on_grid(self.wavelengths[holes], self.angles).run("rcwa", geometry)
            for a, p in zip(out, patch):
                a[:, holes] = p
        return (*out, int(holes.sum()))


def propagating_orders(wavelengths, angles_deg, period_range, max_order=50):
    """Every order n that propagates somewhere in the dataset, in air (reflection) or silica (transmission).

    Order n propagates where |sin(theta) + n lambda / P| < n_medium. Over the whole grid and period range,
    sin(theta) + n lambda / P spans an interval; the order is kept if that interval comes closer to 0 than the
    largest silica index of the grid (silica is denser than air, so transmission is the less strict test).
    """
    lam_min, lam_max = float(np.min(wavelengths)), float(np.max(wavelengths))
    P_min, P_max = period_range
    s = np.sin(np.radians(angles_deg))
    n_sub = float(materials.silica_index(lam_min))                         # silica index is largest at short lambda
    kept = []
    for n in range(-max_order, max_order + 1):
        shifts = [n*lam/P for lam in (lam_min, lam_max) for P in (P_min, P_max)]
        lo, hi = s.min() + min(shifts), s.max() + max(shifts)
        closest = 0.0 if lo <= 0 <= hi else min(abs(lo), abs(hi))
        if closest < n_sub:
            kept.append(n)
    return tuple(kept)


def choose_solver(problem, geometries, tolerance, reference_harmonics=60, verbose=True):
    """Times both solvers on a few geometries and returns the fastest one that is accurate enough.

    Time:      measured on the real grid.
    Accuracy:  deviation from a high-order RCWA, measured on a lighter grid, on total R and T.
               Judged on the 99th percentile of the deviation: the maximum is dominated by a few points
               on very narrow resonances, where a tiny shift changes the value a lot.
    Returns (solver name, table of measurements).
    """
    small = problem.coarse()
    references = [small.run("rcwa", g, reference_harmonics)[:2] for g in geometries]
    report = {}
    for name in SOLVERS:
        problem.run(name, geometries[0])                                   # warm-up (GPU compilation)
        start = time.perf_counter()
        for g in geometries:
            problem.run(name, g)
        seconds = (time.perf_counter() - start)/len(geometries)
        results = [small.run(name, g)[:2] for g in geometries]
        gaps = np.abs(np.array(results) - np.array(references))
        holes = int(np.isnan(gaps).sum())
        report[name] = dict(seconds_per_geometry=seconds, error_p99=float(np.nanpercentile(gaps, 99)),
                            max_error=float(np.nanmax(gaps)), failed_points=holes)
        if verbose:
            print(f"   {name:5s}: {seconds*1e3:8.1f} ms per geometry | 99% error {report[name]['error_p99']:.1e} "
                  f"| max error {report[name]['max_error']:.1e} | failed points {holes}")
    accurate = [n for n in SOLVERS if report[n]["error_p99"] <= tolerance]
    if accurate:
        best = min(accurate, key=lambda n: report[n]["seconds_per_geometry"])
    else:                                                                  # none is accurate enough: keep the best one
        best = min(SOLVERS, key=lambda n: report[n]["error_p99"])
        if verbose:
            print(f"   No solver reaches the tolerance {tolerance:g}: keeping the most accurate. Increase the harmonics.")
    return best, report
