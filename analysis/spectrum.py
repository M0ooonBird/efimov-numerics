"""Fixed-angle STM spectrum with a sharp momentum cutoff."""
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq
from scipy.special import roots_legendre
from paths import DATA

s = np.sqrt(.75)
s0 = 1.0062378251027815


def grid(order,depth,end):
    x,w=roots_legendre(order)
    q=np.exp((np.arange(-depth,end)[:,None]+(x+1)/2).ravel())
    low=np.exp(-float(depth))*(1+x)/2
    return (np.r_[low,q],np.r_[low*np.sqrt(2*np.pi*np.exp(-float(depth))*w),
                              np.sqrt(4*np.pi*q**3*np.tile(w/2,depth+end))])


def radial_law(level, order, angles=None):
    # H/(s Lambda) is the unknown for a prescribed physical polar angle.
    if angles is not None:
        angles = np.atleast_1d(np.asarray(angles, dtype=float))
        if (angles.ndim != 1 or not np.all(np.isfinite(angles))
                or np.any((angles < 0) | (angles > 3*np.pi/4))):
            raise ValueError("Angles must lie in [0, 3*pi/4]")
    q, weights = grid(order, 39, 0)
    product = np.outer(q, q)
    squares = q[:, None]**2+q**2
    numerator = np.outer(weights, weights)/(np.pi**2*s*product)
    index = len(q)-1-level

    if not 0 <= index < len(q):
        raise ValueError("Branch outside the discrete matrix spectrum")

    def residual(log_h, theta):
        h = np.exp(log_h)
        inverse = -h*np.cos(theta)
        binding = h*np.sin(theta)
        diagonal = np.hypot(q, binding)-inverse
        if inverse > 0:
            # Rationalize at the atom-dimer endpoint.
            gap = 0. if theta == 3*np.pi/4 else binding**2-inverse**2
            diagonal = (q*q+gap)/(np.hypot(q, binding)+inverse)
        scale = 1/np.sqrt(diagonal)
        kernel = numerator*np.arctanh(product/(squares+s*s*binding**2))
        eig = eigh(kernel*np.outer(scale, scale), eigvals_only=True,
                   subset_by_index=[index, index], check_finite=False)
        return eig[0]-1

    # Use a square grid in the distance to the dimer edge to resolve its cusp.
    if angles is None:
        angles = np.r_[np.linspace(0, np.pi/2, 101),
                       3*np.pi/4-np.pi/4*np.linspace(0, 1, 75)**2,
                       np.geomspace(.002, .35, 45)]
    theta = np.unique(np.r_[0., angles, np.pi/2])
    previous = brentq(residual, -32, 0, args=(0.,))
    roots = []
    for angle in theta:
        # A sparse grid can skip the entire rise at the atom-dimer cusp.
        # Widen the local bracket only if the usual interval fails.
        for half in (.65, 1.3, 2.6, 5.2):
            lo, hi = previous-half, previous+half
            left, right = residual(lo,angle), residual(hi,angle)
            if not (np.isfinite(left) and np.isfinite(right)):
                raise ArithmeticError(f"Non-finite residual at theta={angle:g}")
            if left*right <= 0:
                def bracketed(y):
                    if y == lo:
                        return left
                    if y == hi:
                        return right
                    return residual(y,angle)
                previous = brentq(bracketed, lo, hi, xtol=2e-14)
                break
        else:
            raise ValueError(f"Cannot bracket branch {level} at theta={angle:g}")
        roots.append(previous)
    unitary = roots[np.argmin(abs(theta-np.pi/2))]
    return np.c_[theta, 2*s0*(np.array(roots)-unitary)]


if __name__ == "__main__":
    grid_values = radial_law(6, 10)
    np.savetxt(DATA / "radial-law.txt", grid_values, header="theta Delta")
    print("Delta endpoints", grid_values[0, 1], grid_values[-1, 1])
