"""Minimal fixed-angle STM solver for Sec. II. Only NumPy and SciPy required.
Run python radial_demo.py for two resolutions and four angles.
Run python radial_demo.py --grid to recalculate the full angular comparison.
"""
import os
for name in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[name]='1'
from paths import DATA
import argparse
import numpy as np
from scipy.linalg import eigvalsh
from scipy.optimize import brentq
from scipy.special import roots_legendre

s0 = 1.0062378251027815
s = np.sqrt(3)/2

def grid(order):
    # Spectator wave number p in units of the sharp cutoff. Weights integrate dp.
    z, w = roots_legendre(order)
    t = np.arange(-39,0)[:,None] + (1+z)/2
    p = np.exp(t)
    low = np.exp(-39)/2
    return np.r_[low*(1+z), p.ravel()], np.r_[low*w, (p*w/2).ravel()]

def radial(xi, branch=9, order=13):
    p,w = grid(order)
    pp = np.outer(p,p)
    ss = p[:,None]**2+p**2
    index = len(p)-1-branch
    def logH(angle):
        def secular(y):
            H = s*np.exp(y)
            inva, kappa = H*np.cos(angle), -H*np.sin(angle)
            root = np.hypot(s*p,kappa)
            if inva>0:
                # Exact zero of kappa^2-a^{-2} at the atom-dimer edge.
                gap = 0. if angle == -np.pi/4 else (kappa-inva)*(kappa+inva)
                D = ((s*p)**2+gap)/(root+inva)
            else:
                D = root-inva
            g = np.sqrt(4*w/(np.pi*D))
            M = np.outer(g,g)*np.arctanh(pp/(ss+kappa**2))
            return eigvalsh(M,subset_by_index=[index,index],check_finite=False)[0]-1
        center = -branch*np.pi/s0
        return brentq(secular,center-4,center+4,xtol=2e-14)+np.log(s)
    unitary = logH(-np.pi/2)
    logs = np.array([logH(x) for x in xi])
    return np.exp(logs),2*s0*(logs-unitary)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--grid',action='store_true')
    args=parser.parse_args()
    curves=[]
    for n,N in [(8,12),(9,13)]:
        path=DATA/f'global-stm-{n}.txt'
        if args.grid:
            edge=3*np.pi/4
            theta=np.unique(np.r_[np.linspace(0,edge,121),np.linspace(.02,2.34,53),
                                  edge-10.**np.arange(-2.,-10.,-1),np.geomspace(.00001,.03,9)])
        else:
            theta=np.arange(4)*np.pi/4
        xi=theta-np.pi
        H,delta=radial(xi,n,N)
        print('branch',n,'nodes per panel',N,flush=True)
        print('xi/pi       H/cutoff         Delta')
        for x,h,d in zip(xi,H,delta):
            print(f'{x/np.pi:8.5f}  {h:.10e}  {d: .13f}')
        if path.exists():
            saved=np.loadtxt(path)
            ix=np.array([np.argmin(abs(saved[:,0]-t)) for t in theta])
            assert np.max(abs(saved[ix,0]-theta))<1.e-12
            diff=np.max(abs(delta-saved[ix,1]))
            print('largest difference from stored curve',diff,flush=True)
            if diff>1.e-9: raise ArithmeticError('Inspect eigenvalue selection and endpoint grid.')
        curves.append(delta)
    print('largest difference between the two resolutions',max(abs(curves[0]-curves[1])))
