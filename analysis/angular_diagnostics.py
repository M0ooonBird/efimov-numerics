"""Cross-check the physical pole via the real Nyström matrix; optionally test
the different, fixed-logarithm continuation by mode propagation.
"""
import argparse
import os
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[key]="1"
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import root
from radial_fredholm import Fredholm,s0,c


def physical(n,end,step):
    f=Fredholm(n,end,step,.76)
    z=f.pole()
    def det(b):
        phase,logabs=f.det(b)
        return phase*np.exp(logabs)
    h=1.e-5
    der=(8*det(z+h)-8*det(z-h)-det(z+2*h)+det(z-2*h))/(12*h)
    num=det(z.conjugate()).conjugate()
    print("quadrature",n,end,step)
    print("zeta,theta",z,-np.arctan(1/z))
    print("|D+|, |D+'|, |D-|",abs(det(z)),abs(der),abs(num))
    print("residue of S_rad in zeta",num/der)
    den,wt,G=f.matrix(4,0)
    V=1/(1+den)
    scale=np.sqrt(wt*V)
    A=np.diag(V)+G.real*np.outer(scale,scale)
    u=np.sqrt(2/np.pi)*scale*np.sin(s0*np.arccosh(den+1))
    vals,vec=eigh(A)
    weights=(u@vec)**2
    gamma=np.pi*c
    t=1/z
    def F(tau):
        return 1-1j*gamma*(weights@(1/(tau-vals)))
    deriv=1j*gamma*(weights@((t-vals)**-2))
    print("|F|, |F'|, residue via F",abs(F(t)),abs(deriv),-2*z*z/deriv)
    assert abs(F(t))<1e-11 and abs(-2*z*z/deriv-num/der)<2e-6
    for r in (.001,.01,.10,.2):
        ys=np.array([F(t+r*np.exp(1j*phase)) for phase in np.linspace(0,2*np.pi,257)])
        winding=np.angle(ys[1:]/ys[:-1]).sum()/(2*np.pi)
        print("radius, min |F|, sampled winding",r,abs(ys).min(),winding)
        assert abs(winding-1)<1.e-9


def fixed(n,taper):
    from phase_transfer import Transfer
    model=Transfer(n,4.e-12,taper)
    def calc(z,L):
        return model.determinants(z,L)[0]
    def pair(t):
        z=complex(*t)
        a=calc(z,np.log(abs(z)))[0]
        return np.array([a.real,a.imag])
    q0=.434273671452+.309202573312j
    rr=root(pair,[q0.real,q0.imag],tol=2.e-13)
    if (not np.all(np.isfinite(rr.x)) or not np.all(np.isfinite(rr.fun))
            or np.linalg.norm(rr.fun) > 1e-8):
        raise ArithmeticError(rr.message)
    q=complex(*rr.x)
    ell=np.log(abs(q))
    # The derivative is at fixed ell. The search equation itself is not holomorphic.
    def g(x):
        return calc(x,ell)[0]
    h=1.e-5
    der=abs((8*(g(q+h)-g(q-h))-(g(q+2*h)-g(q-2*h)))/(12*h))
    a,b=abs(calc(q,ell))
    phys=abs(calc(q,np.log(q)))
    print("pairs taper q radius |d+| |d-| |partial_q d+| physical determinants")
    print(n,taper,q,abs(q),a,b,der,phys,flush=True)
    assert a<1.e-8 and b>1 and der>1 and min(phys)>.1


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fixed",action="store_true",help="also refine the fixed logarithm")
    args=ap.parse_args()
    for settings in ((9,31,.003),(13,40,.00125)):
        physical(*settings)
    if args.fixed:
        for settings in ((24,.38),(30,.38),(36,.38),(42,.38),(44,.42)):
            fixed(*settings)
