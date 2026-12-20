"""Efimov universal function for three identical bosons. Standard library only.

delta(xi) uses radians and Delta(-pi/2)=0. delta_from_theta(theta) avoids
subtracting nearly equal angles at the three-atom end, theta=xi+pi.
threshold_change(theta) returns the local phase difference through order 12.
These are fast approximations. See radial_fredholm.py for direct quadrature.
"""
from math import atan2, log, pi, sin, sqrt

S0 = 1.0062378251027815
SIGMA = 1.28
EDGE = 3*pi/4
DELTA_ZERO = -0.826199478269
POLE = complex(-0.001604331054278333, -0.5310868019855036)
COEFF = (
    2.717518502747249, 1.421281395035132, 0.03538950449169383,
    -0.01269233003382903, 0.0002797265992084422, 0.001062038557499016,
    0.000141442703209508, -1.391214203712873e-5, 8.269830537868835e-7,
    2.691928192889527e-6, 5.686121411701809e-7, 1.757375672688596e-8,
    8.459145519077971e-9, 9.482496604514389e-9, 2.640141505260908e-9,
    3.261559954588213e-10, 7.942719818124260e-11,
)


def conformal_phase(theta):
    """Raw degree-16 formula, theta in [0,3*pi/4]."""
    if not 0 <= theta <= EDGE:
        raise ValueError("theta must be between 0 and 3*pi/4")
    return _conformal_phase(theta, EDGE-theta)


def _conformal_phase(theta, dimer_gap):
    a = SIGMA*sqrt(sin(theta))
    b = sqrt(sqrt(2)*sin(dimer_gap))
    w = (a-b)/(a+b)
    p = (1+w)**2
    q = SIGMA**2*(1-w)**2
    pole_factor = 1-w/POLE
    background = S0*log((p*p+(p-q)**2)/(16*SIGMA**4))
    background -= 2*atan2(pole_factor.imag,pole_factor.real)
    current = previous = 0.
    for coeff in reversed(COEFF[1:]):
        current,previous = coeff+2*w*current-previous,current
    return background+COEFF[0]+w*current-previous


def threshold_change(theta):
    """Local Delta(-pi+theta)-Delta(-pi), for small nonnegative theta."""
    if theta == 0:
        return 0.
    l = log(theta)
    z = theta**2
    p0 = -1.040026854001315
    p1 = -7.249837482900612*l-5.42578102093
    p2 = (-2.664696594290066*l-19.58206379756)*l-.96138849513
    p3 = ((-3.431350185436426*l-13.973972708)*l+15.307445984)*l+46.935678790
    p4 = (((-2.1624163927478*l-20.093745220)*l+6.129586728)*l+239.02402832)*l+124.07272280
    p5 = ((((-2.1211543057151*l-17.46692457)*l+15.07518086)*l+313.180565)*l+478.434967)*l-170.497535
    return z*(p0+z*(p1+z*(p2+z*(p3+z*(p4+z*p5)))))


UNITARY_OFFSET = conformal_phase(pi/2)


def phase_change(theta):
    """Matched Delta(-pi+theta)-Delta(-pi), stable even for tiny theta."""
    x = (1-2*theta/pi)**2
    y = (theta/.065)**14
    global_change = conformal_phase(theta)-UNITARY_OFFSET-DELTA_ZERO
    return (x*threshold_change(theta)+y*global_change)/(x+y)


def delta_from_theta(theta):
    """Matched approximation with the correct three-atom expansion."""
    return _match(theta, conformal_phase(theta)-UNITARY_OFFSET)


def _match(theta, global_value):
    x = (1-2*theta/pi)**2
    y = (theta/.065)**14
    local = DELTA_ZERO+threshold_change(theta)
    return (x*local+y*global_value)/(x+y)


def delta(xi):
    """Matched phase on the bound branch, preserving the atom-dimer cusp."""
    if not -pi <= xi <= -pi/4:
        raise ValueError("xi must lie in [-pi, -pi/4]")
    theta = xi + pi
    # Close to -pi/4 the addition xi+pi can lose the entire endpoint gap.
    gap = -pi/4 - xi
    return _match(theta, _conformal_phase(theta, gap)-UNITARY_OFFSET)


if __name__ == "__main__":
    for xi in (-pi,-3*pi/4,-pi/2,-pi/4):
        print(f"xi/pi = {xi/pi:5.2f}    Delta = {delta(xi): .12f}")
