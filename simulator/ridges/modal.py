r"""Exact modal solver (Bloch modes, Rytov relation): the fast solver.

It diagonalizes no matrix: each mode is the root of a scalar equation, which vectorizes very well on GPU.
Same interface as ridges/rcwa.py. The substrate is fused silica.

The engine itself lives in the sibling project ../modal (package `modal`, file modal/engine.py), shared with it.
It is installed in this project's environment in editable mode, so a change there is seen here at once:
    .venv\Scripts\python.exe -m pip install -e ..\modal --no-build-isolation --no-deps
"""
import numpy as np
from . import backend
try:
    from modal import engine
except ImportError as error:
    raise ImportError("The modal engine is missing: install the sibling project with\n"
                      r"    .venv\Scripts\python.exe -m pip install -e ..\modal --no-build-isolation --no-deps") from error

GPU_MEMORY_MB = 2000     # memory budget per batch, set from config.GPU_MEMORY_MB by solvers.Problem


def solve(P, w, h, wavelengths, angles_deg, pol, n_ridge, n_sub=None, harmonics=8, orders=(-1, 0, 1)):
    """Total R, T [n_lambda, n_theta] and per-order efficiencies R_orders, T_orders [n_lambda, n_theta, n_orders].

    Order n: kx_n = kx + 2 pi n / P. An evanescent order is 0. NaN where a root failed.
    """
    engine.set_backend(backend.on_gpu)
    n_ridge = np.asarray(n_ridge, complex)
    has_loss = bool(np.any(n_ridge.imag != 0))
    cell = [(w, n_ridge), (P - w, "cover")]                  # one ridge, then an air groove
    R, T, _, by_order = engine.rt_map(wavelengths, angles_deg, pol, harmonics, lossy=has_loss, cell=cell, h=h,
                                      orders=True, mem_mb=GPU_MEMORY_MB)
    column = order_columns(orders, harmonics)                # by_order["n"] runs from -M to M
    return R, T, by_order["R"][..., column], by_order["T"][..., column]


def order_columns(orders, harmonics):
    """Position of each order n in an array sorted from -harmonics to +harmonics."""
    orders = np.asarray(orders, int)
    if np.any(abs(orders) > harmonics):
        raise ValueError(f"orders {orders.tolist()} outside -{harmonics}..{harmonics}: increase the harmonics")
    return orders + harmonics
