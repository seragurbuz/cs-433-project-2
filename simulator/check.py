"""Checks both solvers and times them, without writing anything.        Run:   python check.py [--cpu]

For a few geometries: energy conservation, deviation from a reference RCWA (121 orders), timing.
These run on a reduced grid (CHECK_GRID points), which keeps the RCWA affordable; timings scale with the grid size.
Then, on a diffracting geometry: sum over orders, modal / RCWA agreement order by order, evanescent orders.
Run it once before generate.py, and after any change of material, grid or harmonics.
--cpu: run on the CPU even if USE_GPU is True (recommended: the RCWA is about 4x slower on GPU).
"""
import sys
import numpy as np
import config
from ridges import backend, sampling, solvers

DIFFRACTING = (600.0, 300.0, 400.0)             # P, w, h in nm: orders -2 to +1 propagate on the default grid
CHECK_GRID = (121, 21)                          # (wavelengths, angles) kept from the config grid for the first part
REFERENCE_HARMONICS = 60                        # reference RCWA: 121 orders


def check_orders(problem):
    """The three checks of the per-order efficiencies. Returns True if all pass."""
    small = problem.on_grid(np.linspace(problem.wavelengths[0], problem.wavelengths[-1], 49),
                            np.linspace(problem.angles[0], problem.angles[-1], 17))
    lam, theta = np.meshgrid(small.wavelengths, np.radians(small.angles), indexing="ij")
    ok = True
    print(f"Diffraction orders: P = {DIFFRACTING[0]:g}, w = {DIFFRACTING[1]:g}, h = {DIFFRACTING[2]:g} nm, "
          f"lambda {small.wavelengths[0]:g} to {small.wavelengths[-1]:g} nm, theta {small.angles[0]:g} to {small.angles[-1]:g} deg")

    # 1. The sum over ALL orders (not only DIFFRACTION_ORDERS) gives back total R and T
    every = {}
    for name in solvers.SOLVERS:
        M = small.harmonics[name]
        every[name] = small.run(name, DIFFRACTING, orders=range(-M, M + 1))
        R, T, Ro, To = every[name]
        gap = max(np.nanmax(abs(Ro.sum(axis=-1) - R)), np.nanmax(abs(To.sum(axis=-1) - T)))
        ok &= gap < 1e-10
        print(f"   {name:5s}: sum of the {2*M + 1} orders - total, max = {gap:.1e}   (threshold 1e-10)")

    # 2. Modal vs RCWA, order by order; swapping -1 <-> +1 is also tried, to detect a sign error
    reference = small.run("rcwa", DIFFRACTING, REFERENCE_HARMONICS)
    modal, rcwa = small.run("modal", DIFFRACTING), small.run("rcwa", DIFFRACTING)
    swap = [small.orders.index(-n) if -n in small.orders else None for n in small.orders]
    print(f"   order-by-order agreement, 99th-percentile error (tolerance {config.TOLERANCE:g}):")
    for label, x, y in (("modal / ref. RCWA", modal, reference), ("modal / RCWA", modal, rcwa),
                        ("RCWA / ref. RCWA", rcwa, reference)):
        for side, a, b in (("R", x[2], y[2]), ("T", x[3], y[3])):
            for j, n in enumerate(small.orders):
                e = np.nanpercentile(abs(a[..., j] - b[..., j]), 99)
                swapped = "" if swap[j] in (None, j) else \
                    f" | after swapping {n:+d} <-> {-n:+d}: {np.nanpercentile(abs(a[..., j] - b[..., swap[j]]), 99):.1e}"
                if label == "modal / ref. RCWA":
                    ok &= e <= config.TOLERANCE
                print(f"      {label:17s} {side} order {n:+d}: {e:.1e}{swapped}")

    # 3. An order is exactly zero where, and only where, it is evanescent
    n_sub = small.n_sub.real[:, None]
    for name, (R, T, Ro, To) in every.items():
        M = small.harmonics[name]
        wrong = near = 0
        for j, n in enumerate(range(-M, M + 1)):
            s = abs(np.sin(theta) + n*lam/DIFFRACTING[0])
            for limit, E in ((1.0, Ro[..., j]), (n_sub, To[..., j])):
                clear = abs(s - limit) > 1e-4                                # away from the Rayleigh anomaly
                expected_zero = np.broadcast_to(s > limit, E.shape)
                is_zero = E == 0
                wrong += int((clear & (is_zero != expected_zero)).sum())
                near += int((~clear).sum())*len(E)
        ok &= wrong == 0
        print(f"   {name:5s}: zero orders <=> evanescent, mismatches = {wrong}  ({near} points skipped, right at a cutoff)")
    return ok


def main():
    """Check the energy balance and diffraction orders, and compare the modal and RCWA solvers."""
    on_gpu = backend.use_gpu(config.USE_GPU and "--cpu" not in sys.argv)
    full = solvers.Problem(config)
    problem = full.coarse(*CHECK_GRID)
    geometries = sampling.sample_geometries(4, config.PERIOD_NM, config.FILL_FACTOR, config.HEIGHT_NM,
                                            config.MIN_FEATURE_NM, config.SEED)
    print(f"{config.MATERIAL} on {'GPU' if on_gpu else 'CPU'}, grid {len(problem.wavelengths)} x {len(problem.angles)} "
          f"(reduced from {len(full.wavelengths)} x {len(full.angles)}), stored orders {full.orders}")
    lossless = bool(np.all(problem.n_ridge.imag == 0))
    for P, w, h in geometries:
        R, T = problem.run("rcwa", (P, w, h))[:2]
        A = 1 - R - T
        note = f"max |R + T - 1| = {np.abs(A).max():.1e}" if lossless else \
            f"absorption from {A.min():.1e} to {A.max():.3f} (must stay >= 0)"
        print(f"   P = {P:5.1f}  w = {w:5.1f}  h = {h:5.1f} nm | {note}")
    print("Solver comparison:")
    best, _ = solvers.choose_solver(problem, geometries, config.TOLERANCE)
    print(f"Fastest solver at tolerance {config.TOLERANCE:g}: {best}")
    print("Order checks: " + ("all passed" if check_orders(full) else "FAILED (see above)"))


if __name__ == "__main__":
    main()
