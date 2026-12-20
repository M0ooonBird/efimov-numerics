"""Jacobi continued fraction of the lossless Efimov reflection phase.

The rapidity quadrature discretizes a parameter-independent self-adjoint
operator. The final recurrence uses real scalar coefficients only.
"""
from paths import DATA
import numpy as np
from scipy.linalg import eigh, norm
from radial_fredholm import Resolvent, panels, s0, c, pi

gamma=pi*c


def real_operator(order=11,limit=44,step=.002):
    # Resolve the dimer edge once for the entire coefficient sequence.
    edges=np.r_[0.,3.**np.arange(-5,0),np.arange(1,limit+1)]
    y,w=panels(edges,order)
    kernel=Resolvent(2*limit,step,.76).odd(y)
    v=1/np.cosh(y)
    scale=np.sqrt(v*w)
    A=kernel.real*np.outer(scale,scale)
    A.flat[::len(y)+1]+=v
    psi=np.sqrt(2/pi)*scale*np.sin(s0*y)
    return A,psi


def lanczos(A,psi,count):
    """Full reorthogonalization keeps late Krylov vectors independent."""
    mass=psi@psi
    basis=np.zeros((count,len(psi)))
    basis[0]=psi/np.sqrt(mass)
    diagonal=np.empty(count)
    off=np.zeros(count)
    for j in range(count):
        v=A@basis[j]
        diagonal[j]=basis[j]@v
        if j+1==count:
            break
        block=basis[:j+1]
        for _ in range(2):
            v-=block.T@(block@v)
        off[j]=norm(v)
        basis[j+1]=v/off[j]
    return mass,diagonal,off


def reflection(zeta,mass,diagonal,off):
    """Return exp(i[Delta-s0 log(1+zeta^2)]) without forming a divergent tangent."""
    u,v=1.,0.
    for a,b in zip(diagonal[::-1],off[::-1]):
        u,v=(1-zeta*a)*u-zeta*zeta*b*b*v,u
        scale=max(abs(u),abs(v))
        u,v=u/scale,v/scale
    return (u+1j*gamma*zeta*mass*v)/(u-1j*gamma*zeta*mass*v)


def phase(zeta,mass,diagonal,off):
    """Follow the phase from unitarity by counting poles of the real fraction."""
    from scipy.linalg import eigvalsh_tridiagonal
    if zeta==0:
        return 0.
    poles=eigvalsh_tridiagonal(diagonal,off[:-1])
    crossings=zeta*poles
    turns=np.sign(zeta)*np.count_nonzero(crossings>1)
    angle=np.angle(reflection(zeta,mass,diagonal,off))
    # At a tangent pole S=-1 is regular. Choose the continuous limit.
    close=np.abs(crossings-1)<2e-13
    if np.any(close):
        turns=np.sign(zeta)*np.count_nonzero((crossings>1)&~close)
        angle=np.sign(zeta)*pi
    return s0*np.log1p(zeta**2)+angle+2*pi*turns


def delta(xi,depth=96):
    """Evaluate the supplied finite Jacobi fraction in the open bound interval.

    Compare depths for convergence near either endpoint. Take endpoint
    limits only after convergence in depth at fixed angle.
    """
    if not -pi < xi < -pi/4:
        raise ValueError("Use an interior angle in radians.")
    diagonal,off=np.loadtxt(DATA/"jacobi-coefficients.txt").T
    if not 1 <= depth <= len(diagonal):
        raise ValueError("Depth outside the supplied coefficient table.")
    zeta=np.tan(xi+pi/2)
    mass=.5*(1-1/np.cosh(pi*s0))
    return phase(zeta,mass,diagonal[:depth],off[:depth])


def test():
    from radial_fredholm import Fredholm
    zeta=np.array([-100.,-10.,-3.,-1.,-.5,.5,.8,.95,.99])
    reference=Fredholm(12,40,.0015,.76).phase(zeta)
    A,psi=real_operator(13,54,.0015)
    mass,d,b=lanczos(A,psi,180)
    print("mass, exact",mass,.5*(1-1/np.cosh(pi*s0)))
    print("diagonal",d[:5],"off diagonal",b[:5])
    np.savetxt(DATA/"jacobi-coefficients.txt",np.c_[d,b],fmt="%.17g",
               header=f"mass {mass:.17g}; diagonal and next off diagonal; last off diagonal is a padding zero")
    errors=[]
    for n in [4,8,16,32,64,96,128,180]:
        # The last off diagonal does not enter the length-n fraction.
        got=np.array([phase(v,mass,d[:n],b[:n]) for v in zeta])
        errors.append(abs(got-reference))
        print(n,errors[-1],flush=True)
    np.savetxt(DATA/"jacobi-errors.txt",np.c_[[4,8,16,32,64,96,128,180],np.array(errors)],
               header="depth then absolute phase errors at "+str(zeta))
    eig,vec=eigh(A)
    weights=(vec.T@psi)**2
    print("top eigenvalue and weight",eig[-1],weights[-1])
    rows=[]
    for j in range(8):
        pred=-np.exp(-(-.826199478269+(2*j+1)*pi)/(2*s0))
        rows.append((j,eig[j],pred,weights[j],weights[j]/abs(eig[j])))
        print(*rows[-1])
    print("limiting weight ratio",1/(gamma*s0))
    np.savetxt(DATA/"jacobi-atoms.txt",rows,header="index eigenvalue asymptote mass mass_over_abs_eigenvalue")


if __name__=="__main__":
    test()
