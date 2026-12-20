"""Locate monodromy collisions and simple logarithmic singularities."""
import numpy as np
from scipy.optimize import root
from phase_transfer import Transfer


def complex_root(fun,seed):
    def real(x):
        value=fun(complex(*x))
        return [value.real,value.imag]
    sol=root(real,[seed.real,seed.imag],tol=3e-11)
    if (not np.all(np.isfinite(sol.x)) or not np.all(np.isfinite(sol.fun))
            or np.linalg.norm(sol.fun) > 1e-7):
        raise ArithmeticError(sol.message)
    return complex(*sol.x)


def collision(t):
    def fun(theta):
        U=t.monodromy(np.tan(theta))
        return np.linalg.det((U+np.eye(len(U)))/2)
    return complex_root(fun,.4468+.30981j)


def pole(t,x=None,seed=.43427+.3092j):
    def fun(theta):
        L=np.log(abs(theta) if x is None else x)
        return t.determinants(theta,L)[0][0]
    return complex_root(fun,seed)


def floquet(cut):
    # Half-integer Floquet harmonics in the odd rapidity kernel.
    z=np.arange(-cut,cut)+.5
    ell=8*np.sin(np.pi*z/6)/(np.sqrt(3)*z*np.cos(np.pi*z/2))-1
    eig=np.linalg.eigvals(np.diag(ell[:-1]/2,1)+np.diag(ell[1:]/2,-1))
    return min((np.arctan(1/a) for a in eig if a.real>0 and a.imag<0),key=abs)


if __name__=='__main__':
    for cut in [12,24,48,96]:
        f=floquet(cut)
        print('Floquet',cut,f,abs(f),flush=True)
    for n,taper in [(9,.45),(14,.45),(20,.45),(26,.45),(24,.38),(30,.38)]:
        t=Transfer(n,3e-10,taper)
        f=collision(t)
        p=pole(t)
        L=np.log(abs(p))
        prep=t.prepare(p)
        det=t.determinants(p,L,prep)[0]
        physical=t.determinants(p,np.log(p),prep)[0]
        print('modes',n,taper,t.s,'collision',f,'pole',p,'radius',abs(p),
              'numerator',abs(det[1]),'physical determinants',abs(physical),flush=True)
    t=Transfer(12,1e-9)
    p=pole(t)
    for direction in [np.arange(.53,.049,-.02),np.arange(.54,.81,.02)]:
        seed=p
        for x in direction:
            try:
                z=pole(t,x,seed)
            except ArithmeticError:
                break
            print('track',x,z.real,z.imag,abs(z),flush=True)
            seed=z
