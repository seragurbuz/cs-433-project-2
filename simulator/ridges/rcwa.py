"""RCWA of a ridge grating: the short, readable solver that serves as the reference.

Structure:    air (z < 0)  |  ridges of index n_ridge, width w, period P, thickness h  |  substrate
Method:       Moharam et al., JOSA A 12, 1068 (1995), with Li's factorization rules (1996) in TM.
Convention:   exp(+j w t), indices n - j k, lengths divided by k0 = 2 pi / lambda.

All (lambda, theta) points are processed at once: every array has a leading "point" dimension
of size B = n_lambda * n_theta. Always runs on the CPU (numpy): its eigenvalue step is several times
slower on GPU.
"""
import numpy as np
from .modal import order_columns

xp = np


MEMORY_BUDGET_MB = 1000        # target working memory per block of wavelengths


def solve(P, w, h, wavelengths, angles_deg, pol, n_ridge, n_sub, harmonics=20, orders=(-1, 0, 1)):
    """Total R, T (all orders) [n_lambda, n_theta] and per-order efficiencies R_orders, T_orders
    [n_lambda, n_theta, n_orders], same convention as the modal solver: kx_n = kx + 2 pi n / P (0 if evanescent).

    wavelengths, n_ridge, n_sub: numpy arrays of the same length (one index per wavelength).
    The computation is split into blocks of wavelengths to fit in memory.
    """
    wavelengths, n_ridge, n_sub = (np.asarray(a) for a in (wavelengths, n_ridge, n_sub))
    N = 2*harmonics + 1
    bytes_per_point = 20*16*(2*N)**2                         # about twenty complex 2N x 2N matrices
    block = max(1, int(MEMORY_BUDGET_MB*1e6/bytes_per_point/len(angles_deg)))
    parts = [_solve_block(P, w, h, wavelengths[i:i + block], angles_deg, pol, n_ridge[i:i + block],
                          n_sub[i:i + block], harmonics) for i in range(0, len(wavelengths), block)]
    R_orders, T_orders = (np.concatenate([p[i] for p in parts]) for i in (0, 1))   # [n_lambda, n_theta, N], n increasing
    column = order_columns(orders, harmonics)
    return R_orders.sum(axis=2), T_orders.sum(axis=2), R_orders[..., column], T_orders[..., column]


def _solve_block(P, w, h, wavelengths, angles_deg, pol, n_ridge, n_sub, harmonics):
    """The computation itself, for one block of wavelengths. Returns R and T per order, n from -harmonics to +harmonics."""
    orders = xp.arange(-harmonics, harmonics + 1)                 # diffraction harmonics m
    N = len(orders)
    identity = xp.eye(N)

    # --- 1. One computation point per (lambda, theta) pair --------------------------------------
    lam, theta = np.meshgrid(wavelengths, np.radians(angles_deg), indexing="ij")
    shape = lam.shape
    lam = xp.asarray(lam.ravel())
    theta = xp.asarray(theta.ravel())
    eps_ridge = xp.asarray(np.repeat(np.asarray(n_ridge)**2, shape[1]))
    eps_sub = xp.asarray(np.repeat(np.asarray(n_sub)**2, shape[1]))

    # --- 2. The harmonics: kx_m = sin(theta) - m lambda / P, and their kz in air and substrate --
    #        Mind the sign: harmonic m is order n = -m in the convention kx_n = kx + 2 pi n / P.
    kx = xp.sin(theta)[:, None] - orders[None, :]*lam[:, None]/P            # [B, N]
    kz_air = _kz(1.0 - kx**2)
    kz_sub = _kz(eps_sub[:, None] - kx**2)

    # --- 3. The layer: Fourier matrices of eps and 1/eps ---------------------------------------
    E = _fourier_matrix(eps_ridge, 1.0, w/P, orders)                         # [[eps]]
    E_inv = _fourier_matrix(1.0/eps_ridge, 1.0, w/P, orders)                 # [[1/eps]]
    Kx = kx[:, :, None]*identity                                             # diag(kx)

    # --- 4. Layer modes: A W = W Q^2, field in exp(-k0 Q z) ------------------------------------
    if pol == "TE":
        A = Kx @ Kx - E
        Q, W = _modes(A)
        V = W*Q[:, None, :]
        admittance_air, admittance_sub = kz_air, kz_sub
    else:                                                                    # TM, Li's rules
        B = Kx @ xp.linalg.solve(E, Kx) - identity
        A = xp.linalg.solve(E_inv, B)
        Q, W = _modes(A)
        V = (E_inv @ W)*Q[:, None, :]
        admittance_air, admittance_sub = kz_air, kz_sub/eps_sub[:, None]
    X = xp.exp(-2*np.pi*h/lam[:, None]*Q)                                    # propagation through the layer

    # --- 5. Continuity at both faces: one linear system for c+ (downward) and c- (upward) -------
    Ya = 1j*admittance_air[:, :, None]*W
    Ys = 1j*admittance_sub[:, :, None]*W
    system = xp.concatenate([
        xp.concatenate([V + Ya, (Ya - V)*X[:, None, :]], axis=2),            # top face
        xp.concatenate([(V - Ys)*X[:, None, :], -(V + Ys)], axis=2),         # bottom face
    ], axis=1)
    source = xp.zeros((len(lam), 2*N), complex)
    source[:, harmonics] = 2j*xp.cos(theta)                                  # incident wave, order 0
    c = xp.linalg.solve(system, source[:, :, None])[:, :, 0]
    c_down, c_up = c[:, :N], c[:, N:]

    # --- 6. Reflected and transmitted amplitudes, then the power flux of each order ------------
    r = (W @ (c_down + X*c_up)[:, :, None])[:, :, 0]
    r[:, harmonics] -= 1.0                                                   # remove the incident wave
    t = (W @ (X*c_down + c_up)[:, :, None])[:, :, 0]
    cos = xp.cos(theta)
    R = abs(r)**2*admittance_air.real/cos[:, None]                          # [B, N], 0 if evanescent
    T = abs(t)**2*admittance_sub.real/cos[:, None]
    R, T = R[:, ::-1], T[:, ::-1]                                            # increasing m -> increasing n = -m
    return R.reshape(*shape, N), T.reshape(*shape, N)


def _kz(kz_squared):
    """Square root on the right branch: positive real (propagating order) or -j|.| (evanescent order)."""
    kz = xp.sqrt(kz_squared + 0j)
    return xp.where(kz.imag > 0, -kz, kz)


def _fourier_matrix(value_ridge, value_gap, fill, orders):
    """Toeplitz matrix [B, N, N] of a function equal to value_ridge in the ridge and value_gap elsewhere.

    Fourier coefficient of index difference d = i - j:  value_gap * delta(d) + (value_ridge - value_gap) * f * sinc(d f).
    """
    d = orders[:, None] - orders[None, :]
    step = fill*xp.sinc(d*fill)                                              # ridge centred at x = 0
    gap = (d == 0).astype(float)
    return (value_ridge[:, None, None] - value_gap)*step[None] + value_gap*gap[None]


def _modes(A):
    """Eigenvalues and eigenvectors of A, with Q = square root of positive real part."""
    values, vectors = xp.linalg.eig(A)
    Q = xp.sqrt(values + 0j)
    Q = xp.where((Q.real < 0) | ((abs(Q.real) < 1e-12) & (Q.imag < 0)), -Q, Q)
    return Q, vectors
