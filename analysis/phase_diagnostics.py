"""Cauchy coefficients, moving pole and direct physical phase checks."""
from paths import DATA
import numpy as np
from scipy.linalg import expm
from phase_roots import Transfer, pole
from compare_expansion import terms


class Circle:
    def __init__(self,n,r,count):
        path=DATA/f'circle-{n}-{r}-{count}.npz'
        self.r,self.n=r,n
        self.theta=r*np.exp(.5j*np.arange(count+1)*np.pi/count)
        with np.load(path, allow_pickle=False) as data:
            self.B,self.M,self.factor=data['B'],data['M'],data['factor']
        self.odd=np.vstack((np.eye(n),-np.eye(n)))

    def amplitude(self,x):
        y=np.array([expm(m*(np.log(q)-np.log(x)))@self.odd
                    for m,q in zip(self.M,self.theta)])
        det=np.linalg.det(y[:,None,:self.n]-self.B@y[:,None,self.n:])
        upper=self.factor*det[:,1]/det[:,0]
        return np.r_[upper,1/upper[-2:0:-1].conj()]

    def coefficients(self,x):
        values=self.amplitude(x)
        phase=-1j*np.log(abs(values))+np.unwrap(np.angle(values))
        coeff=np.fft.fft(phase)/len(phase)
        return coeff.real,np.max(abs(coeff[-100:]))

    def pole_test(self,x):
        values=self.amplitude(x)
        a=np.fft.fft(values)/len(values)
        ratio=a[-2]/a[-1]
        defect=max(abs(a[-j]-a[-1]*ratio**(j-1)) for j in range(1,21))
        return self.r*np.sqrt(ratio),abs(a[-1]),defect


def physical(t,x):
    lam=np.tan(complex(x))
    B,integral=t.exterior(lam)
    det=np.linalg.det(t.odd[:len(t.m)]+B)
    return det[1]/det[0]*np.exp(integral-2j*t.s*np.log(lam/2)
                               +1j*t.s*np.log(1+lam**2))


def diagnostics():
    inner=Circle(18,.524,384)
    outer=Circle(14,.539,256)
    t=Transfer(18,3e-10)
    singular=pole(t)
    critical=abs(singular)
    print("18-mode boundary",singular,critical,flush=True)
    s=Transfer(14,3e-10)
    root=pole(s)
    print("outer circle pole check",root,outer.pole_test(abs(root)),flush=True)
    step=1e-6
    def den(q):
        return t.determinants(q,np.log(critical))[0][0]
    print("derivative",abs((den(singular+step)-den(singular-step))/(2*step)))
    phase0=physical(t,1e-4)*np.exp(1.040026854e-8j)
    def exact(x):
        return np.angle(physical(t,x)/phase0)
    print("phase change at boundary",exact(critical),
          "length ratio",np.exp(-exact(critical)/(2*t.s))/np.cos(critical),flush=True)
    theta,delta=np.loadtxt(DATA/"comparison-7.txt").T
    for n in [9,14,20]:
        test=Transfer(n,1e-10)
        a=physical(test,.1)
        differences=[]
        for x in [.2,.4,.5,.53,.55]:
            diff=np.interp(x,theta,delta)-np.interp(.1,theta,delta)
            differences.append(abs(np.angle(physical(test,x)/a)-diff))
        print("physical phase check",n,max(differences),flush=True)
    order=np.arange(1,201)
    for x in [.4,.5,.525,critical,.54,.55]:
        coeff,noise=inner.coefficients(x)
        series=coeff[order]*(x/inner.r)**(2*order)
        sums=np.cumsum(series)
        target=exact(x)
        print("x, negative modes, direct phase, sums N=6/20/40/80/120/160",
              x,noise,target,sums[[5,19,39,79,119,159]],flush=True)
        np.savetxt(DATA/f"partial-{x:.6f}.txt",np.c_[order,series,sums,sums-target],
                   header="n term partial_phase_change error")
        if x==critical:
            predicted=np.array([np.polynomial.polynomial.polyval(np.log(x),p) for p in terms])
            computed=series[:6]/x**(2*order[:6])
            print("relative errors at orders 2 to 12",abs(computed/predicted-1))
            asymptote=-2*np.sin(2*order*np.angle(singular))
            np.savetxt(DATA/"large-order.txt",np.c_[order,order*series,asymptote],
                       header="n scaled_term leading_asymptote")
    path=DATA/'moving-pole.txt'
    track=[]
    for points in [np.linspace(.533108,.41,10),np.linspace(.54,.64,9)]:
        seed=root
        for x in points:
            seed=pole(s,x,seed)
            track.append((x,seed.real,seed.imag,abs(seed)))
    track=np.array(sorted(track))
    np.savetxt(path,track,header='x real_theta imag_theta radius')
    print("track",track,flush=True)


if __name__ == "__main__":
    diagnostics()
