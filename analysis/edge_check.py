"""Check the matched real phase near the atom-dimer cusp (Supplemental Sec. S11.D).

The original comparison uses 191 saved angles. The additional angles are
evaluated directly by both solvers without changing the interpolation.
"""
from radial_demo import radial
from paths import DATA
from radial_fredholm import Fredholm, s0
from efimov_delta import delta, delta_from_theta
import numpy as np


def check():
    theta, stored = np.loadtxt(DATA/'global-errors.txt', usecols=(0, 1)).T
    assert len(theta) == 191
    original = np.array([delta_from_theta(x) for x in theta])
    print('Original 191-angle sample, maximum absolute discrepancy:',
          np.max(abs(original-stored)))

    gap = np.array([1., 4., 5., 5.4, 6., 10.])*1e-5
    xi = -np.pi/4-gap
    matched = np.array([delta_from_theta(x) for x in (3*np.pi/4-gap)])
    print('Gap from atom-dimer edge (rad):', gap)
    print('Matched phase:', *matched)
    for order in (13, 18):
        _, stm = radial(xi, branch=9, order=order)
        print('Matched minus STM, branch 9, order', order, matched-stm)

    zeta = np.tan(np.pi/4-gap)
    for order, step in [(15, .0008), (18, .0006)]:
        kernel = Fredholm(order, 43, step, .76)
        arg = np.array([np.angle(kernel.det(z)[0]) for z in zeta])
        direct = s0*np.log1p(zeta**2)-2*arg
        # Choose the continuous branch near the known endpoint, Delta ~ 6.03.
        direct += 2*np.pi*np.rint((6.03-direct)/(2*np.pi))
        print('Matched minus determinant, order', order, 'step', step, matched-direct)
    np.testing.assert_allclose(stm, direct, atol=5e-12, rtol=0, equal_nan=False)
    # Do not test only the two reference solvers against each other.
    for data in (matched, np.array([delta(x) for x in xi])):
        np.testing.assert_allclose(data, stm, atol=2e-10, rtol=0, equal_nan=False)
        np.testing.assert_allclose(data, direct, atol=2e-10, rtol=0, equal_nan=False)


if __name__ == '__main__':
    check()
