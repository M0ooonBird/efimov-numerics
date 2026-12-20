"""Independent, multiprecision, real-rapidity STM scattering calculation.

No Mellin factorization, threshold series or spectral fits are used. The
last equation matches to a standing wave. High precision residuals use
byte-wise FFT convolution and iterative refinement. Memory scales as O(N^2)
for the double precision LU. Requires mpmath, NumPy, SciPy.
"""
import argparse
import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(name,"2")

import mpmath as mp
import numpy as np
from scipy.fft import rfft2, irfft2, next_fast_len
from scipy.linalg import lu_factor, lu_solve


class FixedConvolution:
    """Convolve K[-2N-1:2N+1] with an odd vector supported on [-N,N].

    Each integer is decomposed into base-256 digits. Both sample and digit
    indices are convolved. A guard checks rounding to an integer, with
    independent arbitrary-precision checks on selected rows in solve().
    """
    def __init__(self,K,N,dps):
        self.N = N
        self.width = int(dps/2.4)+5
        self.scale = 1 << (8*(self.width-2))
        self.shape = (next_fast_len(4*N+3),next_fast_len(2*self.width))
        self.kernel = rfft2(self.digits(K[:0:-1]+K),s=self.shape)
        self.weights = [1 << (8*i) for i in range(2*self.width-1)]
        self.roundoff = 0.

    def digits(self,v):
        data = b''.join(int(abs(x)*self.scale).to_bytes(self.width,'little') for x in v)
        return np.frombuffer(data,dtype=np.uint8).reshape(len(v),self.width).astype(float)

    def __call__(self,v):
        d = self.digits(v)
        d *= np.array([mp.sign(x) for x in v],dtype=float)[:,None]
        ext = np.vstack((-d[::-1],np.zeros((1,self.width)),d))
        y = irfft2(self.kernel*rfft2(ext,s=self.shape),s=self.shape)
        # Circular wraparound cannot reach these rows.
        y = y[3*self.N+2:4*self.N+3,:len(self.weights)]
        rounded = np.rint(y)
        self.roundoff = max(self.roundoff,np.max(abs(rounded-y)))
        if self.roundoff > .05:
            raise ArithmeticError("insufficient FFT rounding margin")
        scale2 = mp.mpf(self.scale)**2
        return [sum(a*b for a,b in zip(row,self.weights))/scale2
                for row in rounded.astype(np.int64).tolist()]


class Rapidity:
    def __init__(self,spacing,limit):
        self.s = mp.findroot(lambda u: 8*mp.sinh(mp.pi*u/6)
                             -mp.sqrt(3)*u*mp.cosh(mp.pi*u/2),1)
        self.dx = dx = mp.mpf(spacing)
        self.N = N = int(mp.ceil(mp.mpf(limit)/dx))
        self.cosh = [mp.cosh(j*dx) for j in range(2*N+2)]
        self.K = K = [8*dx/(mp.pi*mp.sqrt(3))*mp.atanh(1/(2*a)) for a in self.cosh]
        self.conv = FixedConvolution(K,N,mp.mp.dps)
        wave = [mp.exp(1j*self.s*j*dx) for j in range(2*N+2)]
        self.edge = wave[N+1]
        suffix = [0]*(2*N+3)
        for k in range(2*N+1,-1,-1):
            suffix[k] = suffix[k+1]+K[k]*wave[k]
        self.tail = [wave[j]*suffix[N+1-j]-mp.conj(wave[j])*suffix[N+1+j]
                     for j in range(1,N+2)]

    def solve(self,theta):
        N = self.N
        theta = mp.mpf(theta)
        # atan(d)=Delta/2 (mod pi) if the tail is sin(s*x+beta)+d*cos(s*x+beta).
        wave = mp.exp(1j*self.s*mp.log(mp.sin(theta)))
        D = [1+mp.cot(theta)/c for c in self.cosh[1:N+2]]
        rhs = [wave*s for s in self.tail]
        rhs[-1] -= D[-1]*wave*self.edge
        cos_rhs = [mp.re(x) for x in rhs]
        sin_rhs = [mp.im(x) for x in rhs]
        # Only the preconditioner is rounded to double.
        k = np.array(self.K,dtype=float)
        M = np.empty((N+1,N+1),order='F')
        j = np.arange(1,N+1)
        for i in range(1,N+2):
            M[i-1,:N] = k[i+j]-k[abs(i-j)]
        M[j-1,j-1] += np.array(D[:-1],dtype=float)
        M[:,N] = -np.array(cos_rhs,dtype=float)
        lu = lu_factor(M,overwrite_a=True,check_finite=False)
        vals = [mp.mpf(0)]*(N+1)
        residual = sin_rhs
        tol = mp.power(10,-mp.mp.dps+7)
        for it in range(1,mp.mp.dps//9+5):
            update = lu_solve(lu,np.array(residual,dtype=float),check_finite=False)
            vals = [a+float(b) for a,b in zip(vals,update)]
            y = self.conv(vals[:-1])
            residual = [a+b*vals[-1]+c-d*u for a,b,c,d,u in
                        zip(sin_rhs,cos_rhs,y,D[:-1]+[0],vals)]
            err = max(map(abs,residual))
            if err < tol:
                break
        else:
            raise ArithmeticError("STM refinement stalled at "+mp.nstr(err,5))
        for i in (1,N//2,N,N+1):
            test = mp.fsum((self.K[abs(i-j)]-self.K[i+j])*vals[j-1]
                           for j in range(1,N+1))
            if abs(test-y[i-1]) >= tol:
                raise ArithmeticError("FFT vs explicit convolution")
        return 2*mp.atan(vals[-1]),it,err


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dx",default="0.065")
    parser.add_argument("--limit",default="104")
    parser.add_argument("--dps",type=int,default=55)
    parser.add_argument("angles",nargs="*",default=["0.1","0.05","0.025"])
    args = parser.parse_args()
    mp.mp.dps = args.dps
    mesh = Rapidity(args.dx,args.limit)
    print("N",mesh.N,"dx",args.dx,"limit",args.limit,"dps",args.dps,flush=True)
    print("theta, Delta, refinements, max residual, FFT rounding")
    for theta in args.angles:
        phase,its,error = mesh.solve(theta)
        print(theta,mp.nstr(phase,args.dps-4),its,mp.nstr(error,5),
              mesh.conv.roundoff,flush=True)
