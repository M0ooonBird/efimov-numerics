"""Outgoing STM pole in zeta=-cot(theta), distinct from a pole in energy.

python analysis/angular_pole.py
python analysis/angular_pole.py --fine
python analysis/angular_pole.py --ultra

Use the odd real rapidity grid of threshold_stm. Fix the amplitude of the
outgoing wave, set the incoming amplitude to zero and solve for the complex
spectral parameter together with the interior values of f. A double-precision
bordered LU preconditions the high-precision Newton corrections.
"""
import argparse
import os
for key in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ.setdefault(key,"2")
import mpmath as mp
import numpy as np
from scipy.linalg import lu_factor,lu_solve
from threshold_stm import Rapidity


def solve(spacing,limit,dps,keep=False):
    with mp.workdps(dps):
        grid = Rapidity(spacing,limit)
        n = grid.N
        inv = [1/v for v in grid.cosh[1:n+2]]
        z = mp.mpc('1.61387417645','-1.52791397788')
        k = np.asarray(grid.K,float)
        j = np.arange(1,n+1)
        M = np.empty((n+1,n+1),dtype=complex,order='F')
        for i in range(1,n+2):
            M[i-1,:n] = k[i+j]-k[abs(i-j)]
        M[j-1,j-1] += 1-complex(z)*np.array(inv[:n],float)
        # Zeta derivative for a provisional wave, replaced after the first step.
        M[:,n] = -np.array(inv,float)*np.exp(1j*float(grid.dx*grid.s)*np.arange(1,n+2))
        lu = lu_factor(M,overwrite_a=True,check_finite=False)
        rhs = grid.tail.copy()
        rhs[-1] -= (1-z*inv[-1])*grid.edge
        f = [mp.mpc(0)]*n+[grid.edge]
        tol = mp.mpf(10)**(7-dps)
        for it in range(1,dps//7+8):
            if it == 2:
                # Free the first factorization before allocating the next one.
                del lu,M
                M = np.empty((n+1,n+1),dtype=complex,order='F')
                for i in range(1,n+2):
                    M[i-1,:n] = k[i+j]-k[abs(i-j)]
                M[j-1,j-1] += 1-complex(z)*np.array(inv[:n],float)
                M[:,n] = -np.array([a*v for a,v in zip(inv,f)],complex)
                lu = lu_factor(M,overwrite_a=True,check_finite=False)
            delta = lu_solve(lu,np.asarray(rhs,complex),check_finite=False)
            f = [v+complex(d) for v,d in zip(f,delta[:-1])]+[grid.edge]
            if it > 1:
                z += complex(delta[-1])
            re = grid.conv([v.real for v in f[:-1]])
            im = grid.conv([v.imag for v in f[:-1]])
            rhs = [mp.mpc(a,b)+tail-(1-z*u)*v
                   for a,b,tail,u,v in zip(re,im,grid.tail,inv,f)]
            err = max(map(abs,rhs))
            if err < tol:
                break
        else:
            raise ArithmeticError("no convergence: "+mp.nstr(err,6))
        for i in (1,n//2,n,n+1):
            y=mp.fsum((grid.K[abs(i-l)]-grid.K[i+l])*f[l-1] for l in range(1,n+1))
            if abs(y-mp.mpc(re[i-1],im[i-1])) > tol:
                raise ArithmeticError("explicit convolution vs FFT")
        s,pi = grid.s,mp.pi
        cu = 1/(1/s+pi/2*mp.tanh(pi*s/2)-pi/6*mp.coth(pi*s/6))
        # Bilinear integral and Hermitian norm for unit outgoing amplitude.
        I = grid.dx*mp.fsum(u*v*v for u,v in zip(inv,f))
        H = grid.dx*mp.fsum(u*abs(v)**2 for u,v in zip(inv,f))
        flux = abs(1+2*cu*mp.im(z)*H)
        theta = -mp.atan(1/z)
        result = dict(n=n,iterations=it,residual=err,fft=grid.conv.roundoff,
                      zeta=z,theta=theta,radius=abs(theta),tau=1/z,
                      I=I,H=H,flux_error=flux,radial_residue=-1j/(cu*I))
        if keep:
            result['nodes'] = f[:-1]
        return result


def show(mesh,info):
    print("dx limit dps",*mesh,"N",info["n"],"steps",info["iterations"])
    for key in ("residual","fft","flux_error","zeta","theta","radius","tau","I","H","radial_residue"):
        print(key,mp.nstr(info[key],mesh[2]-6 if key not in ("fft","residual","flux_error") else 7))
    print(flush=True)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fine",action="store_true")
    ap.add_argument("--ultra",action="store_true",help="all grids, including N=4000")
    args=ap.parse_args()
    meshes=[("0.125",57,37),("0.09",80,48),("0.065",104,56)]
    if args.fine or args.ultra:
        meshes.extend([("0.055",125,68),("0.047",151,77)])
    if args.ultra:
        meshes.append(("0.045",180,80))
    previous=None
    for mesh in meshes:
        ans=solve(*mesh)
        show(mesh,ans)
        if previous:
            print("theta difference",mp.nstr(abs(ans["theta"]-previous["theta"]),6))
        previous=ans
