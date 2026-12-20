"""Compare published phase changes with the two fixed-angle STM grids in Sec. III."""
from paths import DATA

import numpy as np

from compare_expansion import change


def published_shifts(theta):
    """Subtract each parametrization's own value at xi = -pi, without refitting."""
    # Braaten & Hammer, Phys. Rep. 428 (2006), Eq. (197c).
    z = theta**2 * np.exp(-1 / theta**2)
    bh = z * (0.28 + 0.25 * z)
    # Naidon & Endo, Rep. Prog. Phys. 80 (2017), Eq. (4.40).
    ne = theta * (-0.05 + theta * (-0.77 + theta * (1.26 - 0.37 * theta)))
    # Gattobigio et al., Few-Body Syst. 60 (2019), Eq. (17) and Table II.
    coeff = [6.027, -9.75, 5.56, -12.75, 27.77, -29.29, 15.06, -3.01]
    x0 = np.sqrt(3 * np.pi / 4)
    x = np.sqrt(3 * np.pi / 4 - theta)
    poly = np.polynomial.polynomial.polyval
    return bh, ne, poly(x, coeff) - poly(x0, coeff)


def compare(branch):
    path = DATA / f"comparison-{branch}.txt"
    angle, phase = np.loadtxt(path).T
    assert angle[0] == 0
    selection = (angle >= 0.10) & (angle <= 0.30)
    theta = angle[selection]
    np.testing.assert_allclose(theta, np.arange(50, 151) * 0.002, atol=1e-14, rtol=0)
    reference = phase[selection] - phase[0]
    print(f"Branch {branch}   max absolute error in the phase change (rad)")
    print("Approximation        0.10-0.20 (51)    0.10-0.30 (101)")
    shifts = (*published_shifts(theta), change(theta, 6))
    for name, values in zip(("Braaten-Hammer", "Naidon-Endo", "Gattobigio et al.", "Order 12"), shifts):
        error = np.abs(values - reference)
        print(f"{name:18s}  {max(error[:51]):.7e}     {max(error):.7e}")


if __name__ == "__main__":
    for level in (6, 7):
        compare(level)
