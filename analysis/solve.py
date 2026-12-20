"""Independent bound derivatives and outgoing poles of the regulated STM equation.
Python 3, numpy, scipy. Run from any directory. Write tabulated energies and responses to results/.
The equation and Newton iteration contain no fitted angular or contact coefficients.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
from paths import DATA
import sys
import numpy as np
from scipy.linalg import eigvalsh, lu_factor, lu_solve
from scipy.special import roots_legendre
from scipy.optimize import brentq
s=np.sqrt(.75)

def mesh(lo,hi,n):
    t,w=roots_legendre(n)
    edges=np.r_[np.arange(lo,hi),hi]
    h=np.diff(edges)[:,None]/2
    r=np.exp(edges[:-1,None]+h*(1+t))
    return np.r_[np.exp(lo)*(1+t)/2,r.ravel()],np.r_[np.exp(lo)*w/2,(w*r*h).ravel()]

def crossing(n,level,smooth):
    q,w=mesh(-41,2 if smooth else 0,n)
    g=np.sqrt(4*w/(np.pi*s))*np.exp(-smooth*q*q)
    k=np.outer(g,g)*np.arctanh(np.outer(q,q)/(q[:,None]**2+q**2))
    j=len(q)-1-level
    def f(t):
        d=1/np.sqrt(q+np.exp(t))
        return eigvalsh(k*np.outer(d,d),subset_by_index=[j,j],check_finite=False)[0]-1
    return np.exp(brentq(f,-32,1,xtol=2.e-14))

class Branch:
    def __init__(self,gamma,n,smooth,angle):
        r,dr=mesh(-24,(2 if smooth else 0)-np.log(gamma),n)
        if angle:
            m=1j*np.tan(np.deg2rad(angle))
            q=r-m*np.where(r<1,r,np.maximum(0,(np.e-r)/(np.e-1)))
            dr=dr*(1-m*np.where(r<1,1,np.where(r<np.e,-1/(np.e-1),0)))
        else: q=r
        self.q=q
        self.d=1/(1+q)
        g=np.sqrt(4*dr*self.d/(np.pi*s))*np.exp(-smooth*(gamma*q)**2)
        self.g=np.outer(g,g)
        self.p=np.outer(q,q)
        self.a=q[:,None]**2+q**2
        v=np.sqrt(abs(dr))/(1+r)
        self.v=v/np.linalg.norm(v)
        self.H=np.eye(len(q))-self.g*np.arctanh(self.p/self.a)+np.outer(self.v,self.v)
        self.y0=lu_solve(lu_factor(self.H),self.v)
        self.floor=1-self.v@self.y0

    def threshold_slope(self):
        """Implicit first derivative of the anchored equation at b=e=0."""
        y = self.y0
        mb = self.g*(s*s*self.p/(self.a**2-self.p**2))
        mb.flat[::len(y)+1] += self.d/(2*self.q)
        # F_e = -y^T diag(d) y. No second derivative at threshold is needed.
        return (y @ (self.d*y))/(y @ (mb @ y))

    def _root(self,e,b):
        """Newton solve from b, retaining the factors for implicit derivatives."""
        # b=-E/E_L. Use transpose, not adjoint, on the complex ray.
        lu_matrix = np.empty_like(self.H, dtype=np.result_type(self.H, b, e), order="F")
        for it in range(10):
            q,p,a,g,d=self.q,self.p,self.a,self.g,self.d
            root=q*np.sqrt(1+b/q**2)
            t=a+s*s*b
            # atanh subtraction and rationalized square root avoid cancellation
            dh=g*np.arctanh((s*s*b*p)/(a*t-p*p))
            dh.flat[::len(q)+1]+=d*(np.expm1(-e)+b/(root+q))
            # Refill LAPACK's input in place. Keep dh intact for the residual.
            np.add(self.H,dh,out=lu_matrix)
            lu=lu_factor(lu_matrix,overwrite_a=True,check_finite=False)
            y=lu_solve(lu,self.v,check_finite=False)
            f=self.y0@(dh@y)
            den=t*t-p*p
            hb=g*(s*s*p/den)
            hb.flat[::len(q)+1]+=d/(2*root)
            hy=hb@y
            fb=y@hy
            if not np.isfinite(f) or not np.isfinite(fb) or fb == 0:
                raise ArithmeticError(f"Invalid Newton step at detuning {e}, b={b}")
            step=f/fb
            if abs(step)<2.e-14*abs(b): break
            b-=step
        else: raise RuntimeError((e,b,step))
        return b,lu,y,hy,fb,den,t,root

    def continue_root(self,e,seed):
        """Continue b to a complex detuning from a nearby root on this contour."""
        return self._root(e,seed)[0]

    def solve(self,e,outgoing):
        if not np.isfinite(e) or (e >= 0 if outgoing else e <= 0):
            raise ValueError("Use e<0 for poles and e>0 for derivatives; at e=0 use threshold_slope().")
        seed=complex(e,abs(e)*1.e-3) if outgoing else e
        b,lu,y,hy,fb,den,t,root=self._root(e,seed)
        if outgoing:
            if not (b.imag>0 and b.real<0):
                raise ArithmeticError(f"Unexpected outgoing root {b} at {e}")
            return -b.real,2*b.imag
        q,p,g,d=self.q,self.p,self.g,self.d
        he=-np.exp(-e)*d*y
        bp=-(y@he)/fb
        z=he+bp*hy
        hbb=-2*s**4*g*p*t/den**2
        hbb.flat[::len(q)+1]-=d/(4*root**3)
        bpp=-(bp**2*(y@(hbb@y))-y@he-2*z@lu_solve(lu,z))/fb
        return b,bp,bpp,8*np.pi*np.exp(e)*bp,b+bp/2,8*np.pi*np.exp(e)*(bp+bpp)

cases={'sharp':(False,6,12,32),'smooth':(True,6,14,36),'fine':(False,7,16,34)}
def run(key):
    smooth,level,n,angle=cases[key]
    gamma=crossing(n,level,smooth)
    print(key,'gamma_c',gamma,flush=True)
    for outgoing in (True,False):
        branch=Branch(gamma,n,smooth,angle if outgoing else 0)
        print('threshold residual',branch.floor,flush=True)
        grid=np.logspace(-6,-2,17) if outgoing else np.logspace(-10,-2,33)
        label='pole' if outgoing else 'bound'
        cols='delta Er_over_EL Gamma_over_EL' if outgoing else 'epsilon b b_prime b_second L_C2 L2_C3 chi'
        with (DATA/(label+'-'+key+'.txt')).open('w') as file:
            print('#',cols,file=file)
            print('# model, level, nodes, angle, gamma_c, threshold residual:',key,level,n,angle if outgoing else 0,gamma,branch.floor,file=file)
            for t in grid:
                row=branch.solve(-t if outgoing else t,outgoing)
                print(t,*row,file=file,flush=True)
                if t in (grid[0],grid[-1]): print(t,row,flush=True)
if __name__=='__main__':
    for key in sys.argv[1:] or cases: run(key)
