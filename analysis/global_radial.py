"""Fast global Efimov radial function using the pole-subtracted conformal map."""
from paths import DATA
import numpy as np
from scipy.fft import dct
from radial_fredholm import s0, edge

sigma=1.28
pole=1.6138741764529054-1.5279139778808684j
root=np.sqrt(1-pole)
wp=(sigma-root)/(sigma+root)


def mapped(theta):
    t=np.asarray(theta,dtype=float)
    if np.any((t<0)|(t>edge)):
        raise ValueError("theta must lie in [0,3 pi/4]")
    # sqrt(1+cot(theta)) in homogeneous coordinates, stable at both endpoints
    a=sigma*np.sqrt(np.sin(t))
    h=np.sqrt(np.sqrt(2)*np.sin(edge-t))
    return (a-h)/(a+h)


def background(w,subtract_pole=True):
    # s0 log[(1+b^2)/(sigma+sqrt(1-b))^4], expressed without endpoint infinities
    p=(1+w)**2
    q=sigma**2*(1-w)**2
    phase=s0*np.log((p*p+(p-q)**2)/(16*sigma**4))
    if subtract_pole:
        phase=phase-2*np.angle(1-w/wp)
    return phase


def coefficients(count=192,method="pole"):
    w,_,phase=np.loadtxt(DATA/f"fredholm-nodes-{count}.txt").T
    if method!="plain":
        phase=phase-background(w,method=="pole")
    coeff=dct(phase,type=2)/count
    coeff[0]*=.5
    return coeff


def evaluate(theta,degree,coeff,method="pole"):
    w=mapped(theta)
    value=np.polynomial.chebyshev.chebval(w,coeff[:degree+1])
    if method!="plain":
        value+=background(w,method=="pole")
    return value
