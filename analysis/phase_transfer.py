"""Transfer calculation for the logarithmic lift of the Efimov phase.

Each retained pair represents exp(-m |x|) in the rapidity kernel. The
binomial taper averages Taylor partial sums and tends to one at fixed m.
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.linalg import eig, expm, logm
from scipy.special import bdtr


def modes(n, center):
    m = np.arange(1,2*n,2)
    residue = -16*np.sin(np.pi*m/6)/(np.sqrt(3)*np.pi*m*np.sin(np.pi*m/2))
    return m, residue*bdtr(n-1-np.arange(n), n-1, center)


class Transfer:
    def __init__(self, n=14, tol=2e-9, center=.45):
        self.tol = tol
        self.m, self.r = modes(n,center)
        self.d = np.r_[self.m,-self.m]
        self.c = np.r_[self.r,-self.r]
        vals,vec = eig(np.diag(self.d)+self.c[:,None])
        self.s = vals.imag.max()
        decaying = vec[:,vals.real < -.01]
        if decaying.shape[1] != n-1:
            raise ArithmeticError("Expected one oscillatory channel")
        graphs = []
        for sign in [1,-1]:
            wave = vec[:,np.argmax(sign*vals.imag)]
            wave /= wave.sum()
            basis = np.column_stack((decaying,wave))
            graphs.append(basis[:n] @ np.linalg.inv(basis[n:]))
        self.base = np.array(graphs)
        self.odd = np.vstack((np.eye(n),-np.eye(n)))
        # Root refinement often repeats a trial point while estimating a Jacobian.
        self._last_point = None
        self._last_prepared = None

    def integrate(self, rhs, interval, initial):
        sol = solve_ivp(rhs,interval,initial,method='DOP853',
                        atol=self.tol*.02,rtol=self.tol)
        if not sol.success:
            raise ArithmeticError(sol.message)
        return sol.y[:,-1]

    def monodromy(self,lam):
        # Remove the integer diagonal while following x=i phi for one period.
        n = len(self.d)
        def rhs(phi,flat):
            a = np.exp(1j*phi*self.d)
            b = lam*np.cos(phi)
            return (1j*b/(1+b)*(self.c/a)[:,None]*(a@flat.reshape(n,n))).ravel()
        result = self.integrate(rhs,(0,2*np.pi),np.eye(n,dtype=complex).ravel())
        return result.reshape(n,n)

    def exterior(self,lam):
        # Propagate two graphs containing the decaying modes and one wave.
        # Their complementary determinants acquire a relative trace factor.
        n = len(self.m)
        diag = self.m[:,None]+self.m
        def rhs(x,flat):
            B = flat[:-1].reshape(2,n,n)
            v = lam*np.cosh(x)
            w = v/(1+v)
            change = w*(self.r+B@self.r)[:,:,None]*(1+B.sum(axis=1))[:,None,:]
            diff = w*np.sum((B[1]-B[0])@self.r)-2j*self.s
            out = np.empty_like(flat)
            out[:-1] = (diag*B+change).ravel()
            out[-1] = -diff
            return out
        stop = 32-np.log(abs(lam))
        result = self.integrate(rhs,(stop,0),np.r_[self.base.ravel(),0j])
        return result[:-1].reshape(2,n,n),result[-1]

    def prepare(self,theta):
        lam = np.tan(theta+0j)
        period = self.monodromy(lam)
        B,phase = self.exterior(lam)
        M = logm(period)/(2j*np.pi)
        factor = np.exp(phase-2j*self.s*np.log(lam/2)+1j*self.s*np.log(1+lam**2))
        return M,B,factor

    def determinants(self,theta,L,prepared=None):
        if prepared is None:
            point = (complex(theta),self.tol)
            if point != self._last_point:
                self._last_prepared = self.prepare(theta)
                self._last_point = point
            prepared = self._last_prepared
        M,B,factor = prepared
        y = expm(M*(np.log(theta+0j)-L))@self.odd
        a,b = np.vsplit(y,2)
        return np.linalg.det(a-B@b),factor

    def phase(self,theta,L,prepared=None):
        # exp(i Delta) up to a constant phase independent of theta and L.
        det,factor = self.determinants(theta,L,prepared)
        return factor*det[1]/det[0]
