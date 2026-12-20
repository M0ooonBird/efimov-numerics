"""Real-axis quadrature for the Efimov function of three identical bosons.

    python analysis/delta_example.py
    python analysis/delta_example.py --xi-pi -0.75 -0.5 -0.3333333333333333
    python analysis/delta_example.py --xi-pi -0.75 --order 16

The command line takes xi/pi. delta(xi) takes radians on the real bound branch.
The principal-value integral is independent of the fitted coefficients.
"""
import argparse
import os
if __name__ == "__main__":
    for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[key] = "1"

import numpy as np
from numpy import pi


def k(p):
    """Fourier multiplier of the rapidity kernel at nonzero quadrature nodes."""
    return 8*np.sinh(pi*p/6)/(np.sqrt(3)*p*np.cosh(pi*p/2))


def constants():
    """Positive root k(s0)=1 and residue weight c=-1/k'(s0)."""
    lo, hi = 1.0, 1.1
    for _ in range(54):
        p = (lo+hi)/2
        if k(p) > 1:
            lo = p
        else:
            hi = p
    s = (lo+hi)/2
    c = 1/(1/s + pi/2*np.tanh(pi*s/2) - pi/6/np.tanh(pi*s/6))
    return s, c


s0, cu = constants()


def gauss(edges, order):
    """Gauss-Legendre quadrature on successive subintervals."""
    x, w = np.polynomial.legendre.leggauss(order)
    h = np.diff(edges)[:, None]/2
    return (edges[:-1, None] + h*(1+x)).ravel(), (h*w).ravel()


def threshold_coefficients(order=24, nmax=6):
    """Return c2 and the leading logarithm at each higher even order."""
    u = 2/(pi*np.sqrt(3))
    v = 4*pi/(3*np.sqrt(3))-1
    omega = 2*pi*s0
    F02 = 64*v/(3*pi**2*(np.cosh(omega)-1))
    I = s0/(pi*np.sinh(omega))
    y, w = gauss(np.arange(0., 21.), order)
    z = -0.5 + 1j*y
    L = 8*np.sin(pi*z/6)/(np.sqrt(3)*z*np.cos(pi*z/2)) - 1
    J = w @ (abs(L)**2/(np.cosh(omega)+np.cosh(2*pi*y))) / pi
    c2 = s0 + s0/(2*I)*(J-F02/(4*u))
    c4L = -3*s0*F02/(4*I)
    g = [0., 1.]
    for j in range(1, nmax-1):
        g.append((2*g[j]+6*v*sum(g[i]*g[j-i] for i in range(1,j)))/(j+1))
    C = {n: c4L*u**(n-2)*g[n-1] for n in range(2, nmax+1)}
    return c2, C


def green(x, order):
    """Odd Green kernel with a positive-axis pole at p=s0."""
    # For the principal value, pair s0 +/- q with equal weights on (0,2*s0).
    q, wq = gauss(np.linspace(0., s0, 7), max(16, order))
    p1, w1 = gauss(np.linspace(2*s0, 40., 201), max(16, order))
    p, wp = np.r_[s0-q, s0+q, p1], np.r_[wq, wq, w1]
    S = np.sin(np.outer(x, p))
    r = k(p)/(1-k(p))
    real = (2/pi)*((S*(wp*r)) @ S.T)
    # The -i0 prescription contributes a positive imaginary part.
    u = np.sin(s0*x)
    return real + 2j*cu*np.outer(u, u)


def evaluate(xi, order=12):
    """Return zeta, continuous phase and log modulus of D+, and Delta."""
    xi = np.atleast_1d(np.asarray(xi, dtype=float))
    if xi.ndim != 1 or xi.size == 0 or not np.all(np.isfinite(xi)):
        raise ValueError("Expected a finite angle or a nonempty vector of angles.")
    if np.any((xi < -pi) | (xi > -pi/4)):
        raise ValueError("The bound branch requires -pi <= xi <= -pi/4.")
    # Use theta=1e-7 at threshold. Resolve smaller shifts with the local series.
    t = np.maximum(xi+pi, 1e-7)
    zeta = -1/np.tan(t)
    zeta[xi == -pi/2] = 0.
    zeta[xi == -pi/4] = 1.
    # Add intermediate values to unwrap the phase from unitarity in both directions.
    path = np.r_[-np.expm1(np.arange(0., np.log1p(max(0., -zeta.min())), 1.5)),
                 0., 0.5, 0.9, 0.99, 1.]
    grid = np.unique(np.r_[zeta, path[(path >= min(zeta.min(), 0.)) &
                                      (path <= max(zeta.max(), 0.))]])
    xmax = 40 + int(np.ceil(np.log1p(max(0., -grid.min()))))
    # Refine near the origin at the dimer edge and extend for large negative zeta.
    x, w = gauss(np.r_[0., 3.**np.arange(-12,0), np.arange(1.,xmax+1)], order)
    G = green(x, order)
    denom = 2*np.sinh(x/2)**2
    values = []
    for z in grid:
        # Split the absolute quadrature weights evenly between rows and columns.
        # det(I-G diag(v)) = det(I-sign(z) diag(a) G diag(a)).
        a = np.sqrt(w*abs(z)/(denom+(1-z)))
        sign, logabs = np.linalg.slogdet(np.eye(len(x))-np.sign(z)*G*np.outer(a,a))
        if sign == 0:
            raise ArithmeticError("Singular determinant. Check the quadrature resolution.")
        values.append((np.angle(sign), logabs))
    angle, logabs = np.array(values).T
    angle = np.unwrap(angle)
    angle -= angle[np.searchsorted(grid, 0.)]
    ix = np.searchsorted(grid, zeta)
    phase = s0*np.log1p(zeta*zeta) - 2*angle[ix]
    return zeta, angle[ix], logabs[ix], phase


def delta(xi, order=12):
    """Evaluate Delta in radians. The kernel is shared across angles."""
    result = evaluate(xi, order)[-1]
    return float(result[0]) if np.ndim(xi) == 0 else result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xi-pi", type=float, nargs="+",
                        default=[-1., -.75, -.5, -1/3, -.25], help="xi/pi")
    parser.add_argument("--order", type=int, default=12, help="nodes per panel")
    args = parser.parse_args()
    c2, C = threshold_coefficients()
    print(f"s0 = {s0:.14f}    c2 = {c2:.13f}")
    for n, value in C.items():
        print(f"theta^{2*n} (ln theta)^{n-1}: {value:.13f}")
    print(" xi/pi       zeta         arg(D+)        log|D+|        Delta")
    rows = evaluate(pi*np.array(args.xi_pi), args.order)
    for u, z, angle, logabs, result in zip(args.xi_pi, *rows):
        print(f"{u:7.4f} {z:12.5g} {angle:15.10f} {logabs:14.9f} {result:18.12f}")
    if -1. in args.xi_pi:
        print("xi=-pi: limit approximated with theta=1e-7.")
