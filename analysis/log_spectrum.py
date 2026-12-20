"""Shared log-grid eigensolver for the two STM spectrum workflows.

Decimal arithmetic constructs the kernel. Double precision is used only for
preconditioning. All residual products and the final Rayleigh numerator are
computed with the same integer scaling as in the reference scripts.
"""
from decimal import Context, Decimal as D, localcontext

import mpmath as mp
import numpy as np
from scipy.linalg import eigh, lu_factor, lu_solve

from paths import DATA


class LogSpectrum:
    """One precision profile; do not mutate the caller's arithmetic context."""
    def __init__(self, *, digits, pi_digits, scale, terms_stop, iterations,
                 refactors, tolerance, depth, end_log, prefix):
        self.context = Context(prec=digits)
        self.unit = 10**scale
        self.terms_stop = terms_stop
        self.iterations = iterations
        self.refactors = refactors
        self.tolerance = tolerance
        self.depth, self.end_log, self.prefix = depth, end_log, prefix
        with localcontext(self.context), mp.workdps(pi_digits):
            self.s = D(3).sqrt()/2
            self.pi = D(str(mp.pi))

    def _atanh(self, z):
        if z > D('.0001'):
            return ((1+z)/(1-z)).ln()/2
        zz = z*z
        value = term = z
        for n in range(3, self.terms_stop, 2):
            term *= zz
            updated = value + term/n
            # Positive decreasing terms: once an addition rounds away, so
            # do all later additions in this same Decimal context.
            if updated == value:
                break
            value = updated
        return value

    def atanh(self, z):
        with localcontext(self.context):
            return self._atanh(z)

    def kernel(self, step, low, high, finite):
        """Integer matrix in units of the binding momentum or cutoff."""
        with localcontext(self.context):
            q = [(-step*i).exp() for i in range(low,high)]
            squares = [p*p for p in q]
            diag = [int((p2+finite).sqrt()*self.unit) for p2 in squares]
            coeff = 4*step/(self.pi*self.s)
            gap = self.s*self.s*finite
            roots = [p.sqrt() for p in q]
            rows = []
            for i,p in enumerate(q):
                row = [rows[j][i] for j in range(i)]
                left = coeff*roots[i]
                p2 = squares[i]
                for j in range(i,len(q)):
                    z = p*q[j]/(p2+squares[j]+gap)
                    entry = left*roots[j]*self._atanh(z)
                    row.append(int(entry*self.unit))
                row[i] -= diag[i]
                rows.append(row)
            return np.array(rows,dtype=object)

    def approximate(self, matrix):
        """The float matrix is independent of the shift and the eigenvector."""
        result = matrix.astype(float)
        result /= float(self.unit)
        return result

    def eigen(self, matrix, guess, level=None, vector=None, *, approx=None):
        with localcontext(self.context):
            if approx is None:
                approx = self.approximate(matrix)
            return self._eigen(matrix, approx, guess, level, vector)

    def _eigen(self, matrix, approx, guess, level, vector):
        n = len(approx)
        unit = self.unit
        shift = float(guess)
        scale = 1/np.sqrt(np.maximum(abs(np.diag(approx)), shift))
        balanced = approx.copy()
        balanced.flat[::n+1] -= shift
        balanced *= np.outer(scale,scale)
        if level is not None:
            _,vec = eigh(balanced,subset_by_index=[n-level-1,n-level-1])
            v = scale*vec[:,0]
        else:
            v = vector
        v = v/np.linalg.norm(v)
        state = np.array([int(D(float(x))*unit) for x in v],dtype=object)
        energy = int(D(shift)*unit)
        # Reuse a single LAPACK work matrix; refill before each factorization.
        L = np.empty((n+1,n+1),order="F")
        for iteration in range(self.iterations):
            residual = matrix@state - energy*state
            rhs = np.r_[-residual.astype(float)/float(unit**2)*scale,0.]
            if iteration < self.refactors:
                L[:n,:n] = balanced
                L[:n,:n].flat[::n+1] -= (energy/unit-shift)*scale**2
                L[-1,:n] = L[:n,-1] = -scale*state.astype(float)/float(unit)
                L[-1,-1] = 0
                factor = lu_factor(L,overwrite_a=True)
            corr = lu_solve(factor,rhs)
            delta = scale*corr[:-1]
            if (np.linalg.norm(delta) < self.tolerance and
                abs(corr[-1]) < self.tolerance*abs(shift)):
                break
            state += np.array([int(D(float(x))*unit) for x in delta],dtype=object)
            energy += int(D(float(corr[-1]))*unit)
        else:
            raise ArithmeticError("residual failed to converge")
        value = D(int(state@(residual+energy*state)))/D(int(state@state)*unit)
        return value,state.astype(float)/float(unit)

    def run(self, level, spacing, stride=None):
        with localcontext(self.context):
            step = D(spacing)
            if not step.is_finite() or step<=0 or level<0:
                raise ValueError("Use a positive log step and a nonnegative branch")
            if stride is None:
                stride = max(1,round(.26/float(step)))
            if stride < 1:
                raise ValueError("The stride must be positive")
            rough = D('0.14')*D('22.69438')**(-level)
            n = int((self.depth-float(rough.ln()))/float(step))
            zero,vec = self.eigen(self.kernel(step,0,n,0),rough,level)
            print("gamma",zero,"grid",n,flush=True)
            start = int((2.5-float(zero.ln()))/float(step))
            orders = range(start,int((self.end_log-float(zero.ln()))/float(step)),stride)
            end = orders[-1]
            mat = self.kernel(step,-end,n-start,1)
            # Shift the two views together. Never substitute the float view in
            # the residual, even when the requested energy is very small.
            approx = self.approximate(mat)
            dest = DATA/f"{self.prefix}-{level}-{spacing}.txt"
            partial = dest.with_suffix(".txt.part")
            with partial.open("w",encoding="ascii") as out:
                print("# sqrt_b  mu",file=out)
                for m in orders:
                    k = (-step*m).exp()
                    block = slice(end-m,end-m+n)
                    value,_ = self.eigen(mat[block,block],zero/k,vector=vec,
                                         approx=approx[block,block])
                    x = k/zero
                    mu = 1-value*x
                    print(x,mu,file=out,flush=True)
                    print(float(x),float(mu),flush=True)
            partial.replace(dest)
