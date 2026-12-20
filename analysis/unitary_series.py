"""Maclaurin coefficients of the phase in zeta = 1/(kappa*a)."""
import numpy as np
from diagonal_flow import discretize
from radial_fredholm import s0,c


def series(degree=40,end=46,order=18):
    p,w,*_=discretize(end,order)
    x=1/np.cosh(np.pi*p)
    f=np.sqrt(2)*x*np.sinh(np.pi*p/2)
    B=np.outer(f,f)/(x[:,None]+x)
    # S(zeta)=1+2 pi i c zeta [(I-zeta B W)^(-1)B]_{**}.
    reflection=np.zeros(degree+1,dtype=complex)
    reflection[0]=1
    v=B[:,-1].astype(complex)
    for n in range(1,degree+1):
        reflection[n]=2j*np.pi*c*v[-1]
        v=B@(w*v)
    log=np.zeros_like(reflection)
    for n in range(1,degree+1):
        log[n]=reflection[n]-sum(j*log[j]*reflection[n-j] for j in range(1,n))/n
    phase=log.imag.copy()
    for n in range(1,degree//2+1):
        phase[2*n]+=s0*(-1)**(n+1)/n
    return phase,log


if __name__=="__main__":
    a,h=series()
    print("Maximum spurious real part of log S",max(abs(h.real)))
    for n in range(1,13):
        print(n,format(a[n],'.14g'))
