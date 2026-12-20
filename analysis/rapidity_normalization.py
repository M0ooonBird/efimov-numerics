"""Checks for the rapidity derivation. No fitted phase coefficients are inputs.

Run 'python analysis/rapidity_normalization.py' for the Mellin and spectral
tests, or add --transfer to propagate the zero-energy outgoing graph as well.
"""
import argparse
import os
from paths import DATA

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"
import mpmath as mp



def mellin(digits):
    with mp.workdps(digits):
        pi = mp.pi
        u = 2 / (pi * mp.sqrt(3))
        v = 4 * pi / (3 * mp.sqrt(3)) - 1

        def L(z):
            return 8 * mp.sin(pi*z/6) / (mp.sqrt(3)*z*mp.cos(pi*z/2)) - 1

        s = mp.findroot(lambda x: L(1j*x).real, 1)
        ch = mp.cosh(2*pi*s)
        F02 = 64*v / (3*pi**2 * (ch-1))
        I = s / (pi*mp.sinh(2*pi*s))
        J = mp.quad(lambda x: abs(L(-mp.mpf('0.5')+1j*x))**2 /
                    (ch+mp.cosh(2*pi*x)), [0, 1, 2, 4, 8, mp.inf]) / pi
        c2 = s + s*(J-F02/(4*u))/(2*I)
        c4L = -3*s*F02/(4*I)
        assert mp.almosteq(c4L, -16*v*mp.coth(pi*s)/pi,
                           rel_eps=mp.mpf(10)**(4-digits))
        g = [mp.mpf(0),mp.mpf(1)]
        for j in range(1,5):
            g.append((2*g[j]+6*v*sum(g[k]*g[j-k] for k in range(1,j)))/(j+1))
        coeff = {(2, 0): c2, **{(2*n,n-1): c4L*u**(n-2)*g[n-1]
                                for n in range(2,7)}}
        S = 2*s/(s-c2)
        W0 = -pi*S**3*c4L/(2*s)
        print('dps',digits)
        for k,value in dict(I=I,J=J,F02=F02,c2=c2,c4L=c4L,S=S,W0=W0,
                            transmission=-pi*c4L).items():
            print(k,mp.nstr(value,22))
        return coeff


@mp.workdps(150)
def spectral_check(prediction):
    # All coefficients in the QR fits float, including the diagonal entries.
    from twelfth_fit import extract, rows
    odd = [(k,j) for k in [5,7,9] for j in range((k-3)//2)]
    windows = []
    for filename,start,stop in [('deep-8-0.10.txt',5,65),('deep-8-0.10.txt',8,68),
                               ('deep-9-0.085.txt',2,57),('deep-9-0.085.txt',4,59)]:
        data = rows(DATA / filename)[start:stop]
        free = extract(data,18,11,odd=odd)
        windows.append(free)
        print(filename,'indices',start,'to',stop-1)
        for k in (2,4,6,8,10,12):
            print(k,*(mp.nstr(free[k,j],17) for j in range(k//2)))
        err = max(abs(free[key]-value) for key,value in prediction.items())
        print('largest error among c2 and the five highest logs',mp.nstr(err,8))
        assert err < mp.mpf('1.e-10')
        # Fit one extra power of the logarithm at each of the first three
        # even angular orders, using exactly the same spectra and weights.
        extra = [(2,1), (4,2), (6,3)]
        wide = extract(data,18,11,odd=odd+extra)
        retained = [(2,0), (4,1), (6,2)]
        changes = [abs(wide[k]-free[k]) for k in retained]
        print('rows, columns, residual degrees of freedom',len(data),len(wide),len(data)-len(wide))
        print('extra logs',*(mp.nstr(wide[k],8) for k in extra))
        print('retained c2 c4L c6LL',*(mp.nstr(wide[k],16) for k in retained))
        print('changes from original basis',*(mp.nstr(v,8) for v in changes))
        assert len(wide) == 54 and max(abs(wide[k]-prediction[k]) for k in retained) < mp.mpf('1e-10')

    # Each row corresponds to one angular power and one logarithm power.
    # Keep all four fits. Their spread is useful for assessing sensitivity.
    with (DATA / "threshold-coefficients.csv").open("w", encoding="utf-8") as out:
        print("power,log_power,analytic,fit8_5_65,fit8_8_68,fit9_2_57,fit9_4_59", file=out)
        for power in range(2, 13, 2):
            for j in range(power // 2):
                key = (power, j)
                exact = mp.nstr(prediction[key], 18) if key in prediction else ""
                print(power, j, exact, *(mp.nstr(w[key], 17) for w in windows), sep=",", file=out)


def check_graph():
    """Outgoing graph on the translated axis, weight p/(1+p), p=exp(X)."""
    import numpy as np
    from scipy.integrate import solve_ivp
    from scipy.special import expit
    from phase_transfer import Transfer
    u = 2/(np.pi*np.sqrt(3))
    eta = np.array([1.e-5,1.e-7,1.e-9])
    for n in (9,14,20,26):
        model = Transfer(n,2.e-12,.45)
        d = model.m[:,None]+model.m
        r = model.r

        def rhs(x,y):
            B = y.reshape(n,n)
            return (d*B+expit(x)*np.outer(r+B@r,1+B.sum(axis=0))).ravel()

        sol = solve_ivp(rhs,(32.,-24.),model.base[0].ravel(),
                        method='DOP853',t_eval=np.log(eta),rtol=1.e-12,atol=2.e-29)
        if not sol.success:
            raise ArithmeticError(sol.message)
        estimate = -3*u*sol.y[0].imag/eta**2
        print('pairs',n,'eta',eta,'estimates',np.array2string(estimate,precision=12))
    return estimate[-1]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--transfer',action='store_true',help='also check the outgoing graph')
    args = parser.parse_args()
    first = mellin(40)
    coeff = mellin(65)
    assert max(abs(first[k]-coeff[k]) for k in coeff) < mp.mpf('1e-34')
    spectral_check(coeff)
    if args.transfer:
        assert abs(check_graph()-float(coeff[4,1])) < 5e-8
    print('Checks passed')
