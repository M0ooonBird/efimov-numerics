"""Exact outgoing Fredholm formula, evaluated by Nyström quadrature.

b=1/(kappa*a)=-cot(theta), theta=xi+pi. The radial function is
s0*log(1+b*b)-2*arg D_+(b), with continuous argument from b=0.
"""
import numpy as np
from scipy.special import roots_legendre
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq, root
from scipy.linalg import solve

pi=np.pi
edge=3*pi/4


def multiplier(p):
    return 8*np.sinh(pi*p/6)/(np.sqrt(3)*p*np.cosh(pi*p/2))


s0=brentq(lambda x: multiplier(x)-1,1.,1.1,xtol=1e-15)
c=1/(1/s0+pi/2*np.tanh(pi*s0/2)-pi/6/np.tanh(pi*s0/6))


def panels(edges,n):
    nodes,weights=roots_legendre(n)
    half=np.diff(edges)[:,None]/2
    return ((np.asarray(edges[:-1])[:,None]+half*(1+nodes)).ravel(),
            (half*weights).ravel())


class Resolvent:
    def __init__(self,limit,step,shift):
        # Move the Fourier line upward and recover the outgoing pole by residue.
        p,w=panels(np.arange(0,41),20)
        p=p+1j*shift
        weight=w*multiplier(p)/(pi*(1-multiplier(p)))
        y=np.arange(0,limit+step,step)
        real=np.empty_like(y)
        for i in range(0,len(y),400):
            v=y[i:i+400]
            real[i:i+400]=(np.exp(1j*np.outer(v,p))@weight).real-c*np.sin(s0*v)
        self.real=CubicSpline(y,real,bc_type=((1,0.),(2,-s0*s0*real[-1])))
        # Even Taylor coefficients for accurate subtraction near the origin.
        import math
        self.even=[np.sum(weight*(1j*p)**(2*j)).real/math.factorial(2*j)
                   for j in range(1,7)]

    def odd(self,x):
        lo=abs(x[:,None]-x)
        hi=x[:,None]+x
        odd=self.real(lo)-self.real(hi)
        small=hi<.06
        u,v=lo[small]**2,hi[small]**2
        # Factor u-v=-4xy exactly before evaluating the divided difference.
        div=np.zeros_like(u)
        power=np.ones_like(u)
        for j,coef in enumerate(self.even):
            if j:
                power=u*power+v**j
            div+=coef*power
        odd[small]=-4*np.outer(x,x)[small]*div
        narrow=(hi-lo<1e-5)&~small
        mid=(hi[narrow]+lo[narrow])/2
        odd[narrow]=-2*np.minimum.outer(x,x)[narrow]*self.real(mid,1)
        wave=np.sin(s0*x)
        return odd+2j*c*np.outer(wave,wave)


class Fredholm:
    def __init__(self,n=11,limit=39,step=.002,shift=.65):
        self.limit=limit
        self.n=n
        self.kernel=Resolvent(2*(limit+45),step,shift)
        self.cache={}

    def matrix(self,extra,small):
        key=(extra,small)
        if key not in self.cache:
            edges=np.r_[0.,3.**(-np.arange(small,0,-1,dtype=float)),
                        np.arange(1,self.limit+extra+1)]
            x,w=panels(edges,self.n)
            self.cache[key]=(2*np.sinh(x/2)**2,w,self.kernel.odd(x))
        return self.cache[key]

    def det(self,b):
        # Extend the far tail for large negative b. Resolve the narrow
        # threshold layer y~sqrt(1-b) on the positive side.
        extra=max(0,4*int(np.ceil(np.log1p(abs(b))/4)))
        scale=np.sqrt(abs(1-b))
        small=int(np.ceil(-np.log(scale)/np.log(3)))+1 if 0<scale<.4 else 0
        denom,w,kernel=self.matrix(extra,small)
        v=b*w/(denom+(1-b))
        return np.linalg.slogdet(np.eye(len(w))-kernel*v)

    def pole(self):
        def equations(pair):
            sign,logabs=self.det(complex(*pair))
            value=sign*np.exp(logabs)
            return value.real,value.imag
        sol=root(equations,[1.61,-1.53],tol=1e-11)
        if (not np.all(np.isfinite(sol.x)) or not np.all(np.isfinite(sol.fun))
                or np.linalg.norm(sol.fun)>1e-10):
            raise ArithmeticError(sol.message)
        return complex(*sol.x)

    def dimer_cusp(self):
        # Dress the derivative at the origin by the dimer-edge resolvent.
        denom,w,kernel=self.matrix(4,0)
        y=2*np.arcsinh(np.sqrt(denom/2))
        derivative=-2*self.kernel.real(y,1)
        small=y<.06
        derivative[small]=-2*sum(2*j*a*y[small]**(2*j-1)
                                 for j,a in enumerate(self.kernel.even,1))
        column=derivative+2j*c*s0*np.sin(s0*y)
        corner=-4*self.kernel.even[0]+2j*c*s0**2
        v=w/denom
        dressed=corner+(column*v)@solve(np.eye(len(y))-kernel*v,column)
        return 4*pi*dressed.imag

    def phase(self,b):
        # Remove the known logarithmic winding before following the phase.
        # Auxiliary points keep the continuous branch even for sparse requests.
        b=np.asarray(b,dtype=float)
        if not np.all(np.isfinite(b)) or np.any(b>1):
            raise ValueError("Bound interval requires b <= 1")
        grid,index=np.unique(np.r_[b.ravel(),[-100,-10,-3,-1,0,.5,.8,.95,.99,1]],
                             return_inverse=True)
        phase=np.array([self.det(x)[0] for x in grid])
        turn=2*s0*np.log((1+np.sqrt(1-grid))/2)
        angle=np.unwrap(np.angle(phase*np.exp(-1j*turn)))
        angle-=angle[np.searchsorted(grid,0.)]
        result=s0*np.log1p(grid**2)-2*(angle+turn)
        return result[index[:b.size]].reshape(b.shape)


def inverse_length(theta):
    """Compute -cot(theta) accurately at the dimer edge."""
    theta=np.asarray(theta,dtype=float)
    if not np.all(np.isfinite(theta)) or np.any((theta<0)|(theta>edge)):
        raise ValueError("theta outside [0,3 pi/4]")
    # The three-atom endpoint is evaluated by a large negative limiting value.
    t=np.where(theta==0,1e-7,theta)
    return np.where(t>pi/2,1-np.sqrt(2)*np.sin(edge-t)/np.sin(t),-1/np.tan(t))


if __name__=="__main__":
    f=Fredholm()
    print("zero of D_+",f.pole())
    print("Delta at the three-atom endpoint, unitarity and the dimer endpoint",
          f.phase([-1e7,0,1]))
