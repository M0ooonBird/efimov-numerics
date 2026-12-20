"""Diagonal-only nonlinear flow. Positive momentum, outgoing prescription."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import roots_legendre
from numpy.polynomial.legendre import legvander, legint, legval
from radial_fredholm import s0,c,multiplier

pi=np.pi


def discretize(end,order):
    """Gauss panel symmetric about the pole, plus its imaginary point mass."""
    if order%2:
        raise ValueError("Use even order to avoid the principal-value pole.")
    nodes,weights=roots_legendre(order)
    edges=np.r_[0.,.35,s0-.25,s0+.25,1.6,np.arange(2.,end+1)]
    pole_panel=2
    mid=(edges[1:]+edges[:-1])/2
    half=np.diff(edges)/2
    p=(mid[:,None]+half[:,None]*nodes).ravel()
    w=(half[:,None]*weights).ravel()/(1-multiplier(p))
    # The 1/(p-s0) term integrates to zero in the centered panel.
    p=np.r_[p,s0]
    w=np.r_[w,1j*pi*c]
    # Integrate each Legendre interpolant from -1 to the node, or to 0.
    v=legvander(nodes,order-1)
    primitive=legint(np.eye(order),axis=0,lbnd=-1)
    partial=legval(np.r_[nodes,0.],primitive).T @ np.linalg.inv(v)
    return p,w,half,weights,partial,pole_panel


def diagonal_flow(targets,end=20,order=18,tol=1e-11):
    """Return S(+zeta), S(-zeta) by evolving only the two diagonals."""
    targets=np.asarray(targets,float)
    p,w,half,weights,partial,pole_panel=discretize(end,order)
    logx=-np.log(np.cosh(pi*p))
    derivative=-pi*np.tanh(pi*p)
    initial=-np.expm1(logx)/2
    i,j=np.triu_indices(len(p),1)
    denom=np.sinh(logx[i]-logx[j])
    square=np.empty((len(p),len(p)),dtype=complex)

    def integrate(values):
        samples=values[:-1].reshape(-1,order)*half[:,None]
        offsets=np.r_[0.,np.cumsum(samples@weights)[:-1]]
        at_nodes=samples@partial[:-1].T+offsets[:,None]
        at_star=samples[pole_panel]@partial[-1]+offsets[pole_panel]
        return np.r_[at_nodes.ravel(),at_star]

    def rhs(z,state):
        a,b=state.reshape(2,-1)
        total=a+b
        correction=integrate(derivative*(a-b)/total)
        product=total[i]*total[j]
        result=[]
        for sign,d in [(1,a),(-1,b)]:
            log_ratio=logx+sign*correction
            off=product*(np.sinh((log_ratio[i]-log_ratio[j])/2)/denom)**2
            square[i,j]=square[j,i]=off
            np.fill_diagonal(square,d*d)
            result.append(sign*(square@w))
        return np.concatenate(result)

    sol=solve_ivp(rhs,(0,max(targets)),np.tile(initial,2).astype(complex),
                  t_eval=targets,method="DOP853",rtol=tol,atol=tol*1e-3)
    if not sol.success:
        raise ArithmeticError(sol.message)
    diag=sol.y.reshape(2,-1,len(targets))[:,-1,:]
    return 1+2j*pi*c*np.array([targets,-targets])*diag
