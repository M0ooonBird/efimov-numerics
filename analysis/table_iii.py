"""Reproduce Table III from the six STM data files. Requires NumPy only.

Run python analysis/table_iii.py from the project root. No files are written.
"""
from paths import DATA

import numpy as np


GRIDS = (("sharp", "Sharp, 6"), ("smooth", "Smooth, 6"), ("fine", "Sharp, 7"))
WINDOWS = ((9, 21), (11, 25), (13, 27))


def fit(columns, target):
    """Unweighted least squares with unit-norm columns (Supplemental Sec. S10.D)."""
    matrix = np.column_stack(columns)
    norms = np.linalg.norm(matrix, axis=0)
    if (not np.all(np.isfinite(matrix)) or not np.all(np.isfinite(target))
            or not np.all(np.isfinite(norms)) or np.any(norms == 0)):
        raise ValueError("Nonfinite data or zero design column")
    coef, _, rank, _ = np.linalg.lstsq(matrix/norms, target, rcond=None)
    if rank != len(columns):
        raise ValueError("Rank-deficient fit")
    return coef/norms


def fit_width(x, w, *, extra_sqrt=False):
    """Fit w/x^2 in detuning or resonance energy. W0, W1, W2 come first."""
    z = np.log(x)
    columns = [np.ones_like(x), x*z, x, x**2, x**2*z, x**2*z**2]
    if extra_sqrt:
        columns.append(np.sqrt(x))
    return fit(columns, w/x**2)


def fit_response(eps, chi):
    """Fit chi on the bound side. The first three coefficients are K, D_chi, K1."""
    z = np.log(eps)
    return fit([-z, np.ones_like(eps), eps*z**2, eps*z, eps,
                eps**2*z**3, eps**2*z**2, eps**2*z, eps**2], chi)


def prediction():
    """Prediction row from the printed angular coefficients and Supplemental Sec. S10.A."""
    s0 = 1.0062378251027815
    c2, c4, c4L = -1.0400268540013, -5.42578102093, -7.2498374829006
    c6L, c6LL = -19.582063798, -2.6646965942901
    S = 2*s0/(s0-c2)
    q, d = -c4L/(4*s0), -c6LL/(8*s0)
    rs, f = 1/12-c4/(2*s0)+q*np.log(S), -c6L/(4*s0)
    A = q*S**3
    P = 2*q*q*S**5-d*S**4
    Q = S**5*(4*q*rs+q*q)-S**4*(2*d*np.log(S)+f)-(4*S/3-2)*A
    return 2*np.pi*A, 4*np.pi*P, 2*np.pi*Q, 16*np.pi*A, 48*np.pi*P


def grid_fits(model):
    poles = np.loadtxt(DATA/f"pole-{model}.txt")
    bound = np.loadtxt(DATA/f"bound-{model}.txt")
    for values, shape, start in ((poles,(17,3),-6), (bound,(33,7),-10)):
        if values.shape != shape or not np.all(np.isfinite(values)):
            raise ValueError(f"Invalid data for {model}, expected {shape} finite entries")
        if not np.allclose(values[:,0], np.logspace(start,-2,shape[0]),
                           rtol=1e-12, atol=0):
            raise ValueError(f"Unexpected detuning grid for {model}")
    if np.any(poles[:,1:] <= 0) or np.any(bound[:,1] <= 0):
        raise ValueError(f"Nonpositive binding energy, resonance energy or width: {model}")
    delta, _, w = poles.T
    eps, chi = bound[:,0], bound[:,6]
    for nw, nk in WINDOWS:
        w0, w1, w2 = fit_width(delta[:nw], w[:nw])[:3]
        k, _, k1 = fit_response(eps[:nk], chi[:nk])[:3]
        yield nw, nk, (w0, w1, w2, k, k1)


def check_reference(fits):
    """Regression checks for the published windows, never constraints on fits."""
    expected = np.asarray(prediction())
    # Wide enough for observed grid/window variation in Supplemental Sec. S10.D.
    # W1 and K1 are checked individually; a common error can cancel in the ratio.
    budgets = np.array([1e-5, .05, .3, 1e-5, 5.])
    for label, nw, nk, row in fits:
        w0, w1, _, k, k1 = row
        central = (nw, nk) == (11, 25)
        tol = .01 if central else .06
        if (not np.all(np.isfinite(row)) or not np.all(np.isfinite(expected))
                or np.any(abs(row-expected) > budgets)
                or abs(k/w0-8) > 1e-5 or abs(k1/w1-12) > tol):
            raise AssertionError(f"{label} ({nw}, {nk}) disagrees with reference: {row}")


def main():
    fits = [(label, nw, nk, row) for model, label in GRIDS
            for nw, nk, row in grid_fits(model)]
    print("Table III       W0       W1      W2        K        K1")
    central = [(label, row) for label, nw, nk, row in fits if (nw, nk) == (11, 25)]
    for label, (w0, w1, w2, k, k1) in central+[("Prediction", prediction())]:
        print(f"{label:<10} {w0:9.5f} {w1:8.3f} {w2:7.2f} {k:10.5f} {k1:9.2f}")
    print("\nGrid       poles bound   W0 W1 W2 K K1 K/W0 K1/W1 (before rounding)")
    for label, nw, nk, row in fits:
        w0, w1, w2, k, k1 = row
        print(f"{label:<10} {nw:5d} {nk:5d}",
              *(f"{v:.12g}" for v in (*row, k/w0, k1/w1)))

    check_reference(fits)


if __name__ == "__main__":
    main()
