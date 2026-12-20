"""Determinant-free Cauchy equations for the Efimov reflection phase."""
import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.integrate import solve_ivp
from radial_fredholm import s0,c,multiplier,panels
from diagonal_flow import discretize

pi=np.pi
xstar=1/np.cosh(pi*s0)
fstar=np.sqrt(xstar*(1-xstar))


def reflection(zeta,end=48,order=20):
    """One-source Cauchy solve for S, with real zeta < 1.

    Increase the Fourier cutoff near the atom-dimer threshold. Use
    s0*log(1+zeta**2)+arg(S), continuing arg(S) from zeta=0.
    """
    if not np.isfinite(zeta) or zeta>=1:
        raise ValueError("Use a finite real zeta below the atom-dimer edge.")
    p,w,*_=discretize(end,order)
    x=1/np.cosh(pi*p)
    f=np.sqrt(x*(1-x))
    bare=np.outer(f,f)/(x[:,None]+x)
    # Solve for f(p)*U(x(p))*fstar. The last node is the outgoing pole.
    column=lu_solve(lu_factor(np.eye(len(p))-zeta*bare*w),bare[:,-1])
    return 1+2j*pi*c*zeta*column[-1]


def grid(end=20,order=16,depth=.21):
    # Deform below the outgoing Fourier pole. The bare Cauchy denominators
    # cannot vanish while |Im p|<1/2.
    t,w=panels(np.arange(end+1),order)
    p=t-1j*depth*np.maximum(0,1-abs(t-1))
    dp=w*(1-1j*depth*np.where(t<1,1,np.where(t<2,-1,0)))
    weight=dp/(1-multiplier(p))
    x=1/np.cosh(pi*p)
    f=np.sqrt(2.)*x*np.sinh(pi*p/2)
    return x,f,weight


def cauchy(zeta,end=20,order=16,depth=.21):
    x,f,w=grid(end,order,depth)
    return solve_grid(zeta,x,f,w)


def solve_grid(zeta,x,f,w):
    bare=np.outer(f,f)/(x[:,None]+x)
    lu=lu_factor(np.eye(len(x))-zeta*bare*w)
    fields=lu_solve(lu,np.column_stack((f,x*f)))
    kernel=zeta*f*w/(xstar+x)
    Q,P=np.array([1.,xstar])+kernel@fields
    Qx,Px=np.array([0.,1.])-(kernel/(xstar+x))@fields
    diag=fstar**2*(Px*Q-P*Qx)/(2*xstar)
    # Independent direct evaluation of the dressed diagonal.
    leg=fstar*f/(xstar+x)
    direct=fstar**2/(2*xstar)+zeta*(leg*w)@lu_solve(lu,leg)
    S=1+2j*pi*c*zeta*direct
    return S,abs(diag-direct)

def flow(targets,end=18,order=16,depth=.27,tol=1e-10):
    """Integrate the two signs together, with one external zero-weight point."""
    x,f,w=grid(end,order,depth)
    x=np.r_[x,xstar]
    f=np.r_[f,fstar]
    w=np.r_[w,0.]
    n=len(x)
    i,j=np.triu_indices(n,1)
    denom=x[i]**2-x[j]**2
    initial=np.stack([f,f,f*f/(2*x),f*f/(2*x)])

    def rhs(z,state):
        fields=state.reshape(4,n)
        result=np.empty_like(fields)
        kernel=np.empty((n,n),dtype=complex)
        for k,sign in enumerate((1,-1)):
            a,b=fields[k],fields[1-k]
            off=(x[i]*b[i]*a[j]-x[j]*a[i]*b[j])/denom
            kernel[i,j]=kernel[j,i]=off
            np.fill_diagonal(kernel,fields[2+k])
            result[k]=sign*(kernel@(w*a))
            result[2+k]=sign*((kernel*kernel)@w)
        return result.ravel()

    sol=solve_ivp(rhs,(0,max(targets)),initial.ravel(),method="DOP853",
                  rtol=tol,atol=tol*1e-3,t_eval=targets)
    if not sol.success:
        raise ArithmeticError(sol.message)
    diag=sol.y.reshape(4,n,-1)[2:,-1,:]
    return 1+2j*pi*c*np.array([targets,-np.asarray(targets)])*diag
