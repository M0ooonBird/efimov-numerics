"""Reproduce the lower-half-plane continuation in Supplemental Sec. S10.C.

Run python analysis/track_poles.py for the contour comparison or add
--cutoff for the branch comparison. Only the diagnostics after each
solve use the angular coefficients.
"""
import argparse
from solve import Branch, cases, crossing
from paths import DATA
import numpy as np

s0 = 1.0062378251027815
S = 2*s0/(s0 + 1.040026854001315)


def approximations(e, log_e):
    """Bound energy through quadratic and cubic order, Supplemental Sec. S10.A."""
    q, r = 7.249837482900612/(4*s0), 1/12 + 5.42578102093/(2*s0)
    d, f, g = 2.664696594290066/(8*s0), 19.582063798/(4*s0), 1/45 + 0.961388495/(2*s0)
    # theta^2 = S*e + u*e^2 + v*e^3, with logarithmic coefficients.
    ell = np.log(S) + log_e
    x = q*ell + r
    u = -S**3*x
    v = S**5*x*(2*x+q) - S**4*(d*ell**2+f*ell+g)
    b2 = S*e + (u + 2*S**2/3 - 2*S)*e**2
    b3 = b2 + (v + (4*S/3-2)*u + 17*S**3/45 - 4*S**2/3 + 2*S)*e**3
    return b2, b3


def at(grid, t):
    row = grid[np.argmin(abs(grid[:, 0]-t))]
    np.testing.assert_allclose(row[0], t, rtol=1e-13, atol=0)
    return row[1:]


def arc(mesh, t, phi, b0):
    eps = t*np.exp(-1j*phi)
    eps[-1] = -t
    roots = np.empty_like(eps)
    for j, e in enumerate(eps):
        seed = b0 if j == 0 else roots[j-1]*e/eps[j-1]
        roots[j] = mesh.continue_root(e, seed)
    assert roots[-1].real < 0 < roots[-1].imag
    return eps, roots


def cutoff_check():
    """Hold contour, panel order and arc fixed while varying the sharp branch."""
    _, _, nodes, _ = cases['fine']
    phi = np.linspace(0, np.pi, 13)
    radii = (1e-3, 1e-4, 1e-5)
    print('# branch t M2/t^2 M3/t^2 M3/t^3 |dS|/t^2 corrected_M3/t^3')
    for level in (7, 8, 9):
        gamma = crossing(nodes, level, False)
        real = Branch(gamma, nodes, False, 0)
        slope = real.threshold_slope()
        shift = slope - S
        print('# branch, inverse cutoff, slope, slope - S:', level, gamma, slope, shift)
        seeds = [real.solve(t, False)[0] for t in radii]
        del real
        contour = Branch(gamma, nodes, False, 30)
        for t, seed in zip(radii, seeds):
            eps, roots = arc(contour, t, phi, seed)
            b2, b3 = approximations(eps, np.log(t)-1j*phi)
            residual = roots-b3
            m3 = max(abs(residual))
            # Remove the complex slope term before taking moduli and maxima.
            corrected = max(abs(residual-shift*eps))
            print(level, t, max(abs(roots-b2))/t**2, m3/t**2, m3/t**3,
                  abs(shift)/t**2, corrected/t**3, flush=True)
            assert abs(roots[0]-seed)/t < 1e-10
        del contour


def track():
    smooth, level, nodes, _ = cases['fine']
    gamma = crossing(nodes, level, smooth)
    bound = np.loadtxt(DATA/'bound-fine.txt')
    poles = np.loadtxt(DATA/'pole-fine.txt')
    phi = np.linspace(0, np.pi, 13)
    angles = (30, 38)
    paths = {}
    print('# alpha_deg radius phi_over_pi real_b imag_b abs_b-b2 abs_b-b3')
    for angle in angles:
        mesh = Branch(gamma, nodes, smooth, angle)
        for t in (1e-3, 1e-4, 1e-5):
            b0 = at(bound, t)[0]
            er, w = at(poles, t)
            eps, roots = arc(mesh, t, phi, b0)
            paths[angle, t] = roots
            b2, b3 = approximations(eps, np.log(t)-1j*phi)
            for p, b, d2, d3 in zip(phi/np.pi, roots, abs(roots-b2), abs(roots-b3)):
                print(angle, t, p, b.real, b.imag, d2, d3)
            errors = [abs(roots[0]/b0-1), abs(-roots[-1].real/er-1),
                      abs(2*roots[-1].imag/w-1)]
            print('# relative errors in b(0), er, w:', *errors)
            print('# maxima abs(b-b2)/t^2, abs(b-b3)/t^2, abs(b-b3)/t^3:',
                  max(abs(roots-b2))/t**2, max(abs(roots-b3))/t**2,
                  max(abs(roots-b3))/t**3, flush=True)
            np.testing.assert_allclose(errors, 0, atol=1e-6)
    for t in (1e-3, 1e-4, 1e-5):
        shift = max(abs(paths[angles[0], t]-paths[angles[1], t]))/t
        print('# radius, max contour shift / t:', t, shift)
        assert shift < 1e-8


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cutoff', action='store_true', help='compare sharp branches 7, 8, 9')
    if parser.parse_args().cutoff:
        cutoff_check()
    else:
        track()
