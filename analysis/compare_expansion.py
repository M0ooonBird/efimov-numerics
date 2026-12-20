"""Compare the fourth- through twelfth-order angular truncations with direct STM solutions.

Use --compute to generate the two local grids before comparing the expansions.
"""
from paths import DATA
import argparse
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.optimize import brentq
from spectrum import radial_law, s0

terms = [
    [-1.040026854001315],
    [-5.42578102093, -7.249837482900612],
    [-.96138849513, -19.58206379756, -2.664696594290066],
    [46.935678790, 15.307445984, -13.973972708, -3.431350185436426],
    [124.07272280, 239.02402832, 6.129586728, -20.093745220, -2.1624163927478],
    [-170.497535, 478.434967, 313.180565, 15.07518086, -17.46692457, -2.1211543057151],
]
orders = range(2, 7)


def change(t, n):
    t = np.asarray(t)
    logs = np.log(np.where(t > 0, t, 1.))
    return sum(t**(2*j+2)*np.polynomial.polynomial.polyval(logs,c)
               for j,c in enumerate(terms[:n]))


def first_crossing(t, values, target):
    t, values = np.asarray(t), np.asarray(values)
    if (values.ndim != 1 or t.shape != values.shape or t.size < 2
            or not np.all(np.isfinite(t)) or not np.all(np.diff(t)>0)
            or not np.all(np.isfinite(values)) or not np.isfinite(target)):
        raise ValueError("Expected finite data on a strictly increasing grid.")
    if values[0] == target:
        return t[0]
    if values[0] > target:
        raise ValueError("Tolerance already exceeded at the first sample.")
    hits = np.flatnonzero(values >= target)
    if hits.size == 0:
        raise ValueError("Tolerance not reached on this grid.")
    i = hits[0]
    interp = PchipInterpolator(t, values)
    return brentq(lambda x: interp(x)-target, t[i-1], t[i])


def compare(t, delta):
    # Use the same endpoint in each truncation to remove the additive offset.
    keep = (t >= .01) & (t <= .55)
    angles, exact = t[keep], delta[keep]-delta[0]
    print("Delta0",delta[0])
    print("order  abs 1e-4  abs 1e-3   rel phase 1%  rel change 1%  fixed-a energy 1%")
    for n in orders:
        err = abs(change(angles,n)-exact)
        limits = [first_crossing(angles,err,tol) for tol in [1e-4,1e-3]]
        limits.extend(first_crossing(angles,err/abs(y),.01)
                      for y in (delta[keep],exact))
        trial = np.linspace(0, .7, 141)
        reference = -np.log(np.cos(trial))-change(trial,n)/(2*s0)
        energy_errors = []
        for angle, shift in zip(angles, exact):
            epsilon = -np.log(np.cos(angle))-shift/(2*s0)
            def mismatch(u):
                return -np.log(np.cos(u))-change(u,n)/(2*s0)-epsilon
            # Follow the root connected to zero, up to the first tolerance crossing.
            hits = np.flatnonzero(reference >= epsilon)
            if not hits.size or hits[0] == 0:
                raise ValueError(f"Missing binding-energy bracket for angle {angle:g}")
            i = hits[0]
            estimate = brentq(mismatch, trial[i-1], trial[i])
            energy_errors.append(abs((np.tan(estimate)/np.tan(angle))**2-1))
            if energy_errors[-1] > .012:
                break
        limits.append(first_crossing(angles[:len(energy_errors)],energy_errors,.01))
        print(2*n,*(f"{v:.6f}" for v in limits))
    print("theta, STM, signed errors at orders 4,6,8,10,12")
    for x in [.1,.15,.2,.25,.28,.3,.35,.4,.45,.5]:
        y = delta[np.argmin(abs(t-x))]-delta[0]
        print(x, y+delta[0], *(f"{(change(x,n)-y):.5g}" for n in orders))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--compute",action="store_true")
    args=parser.parse_args()
    for level,order in [(6,10),(7,12)]:
        path=DATA/f"comparison-{level}.txt"
        if args.compute:
            angles=np.r_[np.linspace(0,.55,276),np.linspace(.55,np.pi/2,32)]
            np.savetxt(path,radial_law(level,order,angles),header="theta Delta")
        t,delta=np.loadtxt(path).T
        compare(t,delta)
