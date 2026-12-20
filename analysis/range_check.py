"""Recheck the two different continuations and the practical error limits in Sec. III."""
import os
for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[k]='1'
from paths import DATA
import numpy as np
from radial_fredholm import Fredholm
from phase_roots import Transfer,pole
from compare_expansion import compare
from efimov_delta import phase_change,S0

def determinant(f,z):
    phase,logabs=f.det(z)
    return phase*np.exp(logabs)

if __name__=='__main__':
    f=Fredholm(n=12,limit=40,step=.0015,shift=.76)
    z=f.pole()
    t=-np.arctan(1/z)
    dz=1e-5
    deriv=(determinant(f,z+dz)-determinant(f,z-dz))/(2*dz)
    print('physical zeta, theta, modulus',z,t,abs(t))
    print('|D+|, |D+ derivative|, |D-|',abs(determinant(f,z)),abs(deriv),abs(determinant(f,z.conjugate())))
    assert abs(determinant(f,z))<1e-10 and abs(deriv)>.01 and abs(determinant(f,z.conjugate()))>1
    for n,taper in [(14,.45),(20,.45),(30,.38)]:
        model=Transfer(n,3e-10,taper)
        q=pole(model)
        x=abs(q)
        d=model.determinants(q,np.log(x))[0]
        other=model.determinants(q,np.log(q))[0]
        print('pairs, taper, q, modulus, z radius',n,taper,q,x,x*x)
        print('fixed log determinants',abs(d),'physical at same point',abs(other),flush=True)
        assert abs(d[0])<1e-7 and min(abs(other))>.1
    print('critical xi, |a|/L',x-np.pi,np.exp(-phase_change(x)/(2*S0))/np.cos(x))
    for level in [6,7]:
        compare(*np.loadtxt(DATA/f'comparison-{level}.txt').T)
