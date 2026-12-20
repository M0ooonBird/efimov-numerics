"""Contact response, energy derivatives and breakup-width checks. Run with python analysis/check.py."""
from solve import Branch, crossing
from paths import DATA
import numpy as np
from numpy.testing import assert_allclose
from scipy.special import digamma
from table_iii import GRIDS, fit_width, grid_fits, check_reference


def endpoint():
    """Independent input from Driscoll (2020), Eqs. (4.42)-(4.43)."""
    s0 = 1.0062378251027815
    k = np.arange(6)
    pi = np.pi
    x = pi*s0
    c = (4*(-1)**(k+1) + 3*np.cos(pi*(2*k-1j*s0)/3)
         + np.cos(pi*(k-2j*s0)/3))
    J = 2*np.sqrt(3)*pi**3/(9*np.sinh(x)*np.sinh(2*x))*(
        6*(np.log(256/27)-1)*np.cosh(x) + 9*np.cosh(x/3)
        - 3*np.cosh(2*x/3) + 2*(c @ digamma((k+1j*s0)/6)).real)
    contact = (2*pi)**4*s0/(J*np.sinh(2*x))
    S = contact/(8*pi)
    c2 = s0*(1-2/S)
    print('Driscoll: L C2, S, c2', contact, S, c2)
    assert_allclose(c2, -1.0400268540013, atol=1e-12, rtol=0)
    transmission = 16*(4*pi-3*np.sqrt(3))/(3*np.sqrt(3)*np.tanh(x))
    factor = 12*np.sqrt(3)*pi**2
    print('Transmission for 4590, phase prediction, implied rate coefficient',
          4590/factor, transmission, transmission*factor)
    b_minus = pi/np.tanh(x)
    rate = 64*pi*(4*pi-3*np.sqrt(3))*b_minus
    assert_allclose(rate, transmission*factor, rtol=1e-14)
    print('Hypervolume b_minus, event-rate C_minus, percent above 4590',
          b_minus, rate, 100*(rate/4590-1))
    A = S**3*transmission/(4*pi*s0)
    iteration = 2*A**2/S
    P = iteration-A*S/(pi*np.sqrt(3))
    for name, value in [('iteration only', iteration), ('both terms', P)]:
        print(name, 'P, W1, K1', value, 4*pi*value, 48*pi*value)
    slope = 2*A/S**2 - 2/(pi*np.sqrt(3))
    assert_allclose(slope, 2*P/(S*A)-2*A/S**2, rtol=1e-12)
    print('Predicted energy intercept and relative log', 2*pi*A/S**2, slope)
    return slope, 2*pi*A


def literature_widths(delta, width, limit):
    """Evaluate the published fit functions, without refitting their data."""
    y = -np.expm1(-delta)
    xa = np.expm1(delta)
    yamashita = 2*3.58*y**2
    deltuva_lo = 2*.9766*xa**1.5
    # Deltuva, Eqs. (7), (9), (11), third excited branch.
    pr = np.sqrt(.7416*xa+.0525*xa**(2/3))
    pi_abs = xa*(.5671-.4751*np.exp(-4.1714*np.sqrt(xa)))
    values = np.array([width, yamashita, deltuva_lo, 4*pr*pi_abs])/delta**2
    print('Yamashita full-width coefficient, percent below W0', 7.16, 100*(1-7.16/limit))
    print('delta, w/delta^2 for sharp 7, Yamashita, Deltuva LO and HO', delta, *values)
    assert_allclose(values, [8.9004, 7.0888, 19.6792, 10.1737], atol=5.e-5, rtol=0)


def extrapolation(d, w, e, c, chi, limit):
    f = 10
    gain = np.sqrt(1+(f+1)**2+f**2)/(8*(1-1/f)*np.log(f))
    print('Three-contact noise gain times t, sigma_c at 1% and t=1e-4',
          gain, 0.01*limit*1e-4/gain)
    print('t, K10/8, w/t^2, fractional lifetime bias, three-contact W0, fractional W0 bias')
    for t in (1e-3, 1e-4, 1e-5):
        i = np.argmin(abs(d-t))
        j = np.argmin(abs(e-t))
        assert_allclose([d[i], e[j], e[j-4], e[j-8]], [t,t,t/f,t/f**2], atol=0)
        estimate = (chi[j-4]-chi[j])/(8*np.log(f))
        actual = w[i]/t**2
        triple = ((f+1)*c[j-4]-f*c[j-8]-c[j])/(8*t*(1-1/f)*np.log(f))
        bias = triple/limit-1
        print(t, estimate, actual, actual/estimate-1, triple, bias)
        if t == 1e-4:
            print('Relative RMS error at 1% relative SD', np.hypot(bias, .01))
            assert_allclose(bias, -.010913, atol=1e-6)


def width_exponents(delta, width):
    """Adjacent decades in delta, with slopes taken in Deltuva's variable."""
    t = delta[::4]
    assert_allclose(t, np.logspace(-6, -2, 5), rtol=1e-12, atol=0)
    return (np.diff(np.log(width[::4])) / np.diff(np.log(np.expm1(t))))[::-1]


def check():
    slope, limit = endpoint()
    check_reference((label, nw, nk, row) for model, label in GRIDS
                    for nw, nk, row in grid_fits(model))
    obj=Branch(crossing(12,6,False),12,False,0)
    for e in (1e-3,1e-4):
        step=e*.004
        b,p,pp,*_=obj.solve(e,False)
        a,c,d,f=[obj.solve(e+i*step,False)[0] for i in (-2,-1,1,2)]
        dp=(a-8*c+8*d-f)/(12*step)
        dd=(-a+16*c-30*b+16*d-f)/(12*step**2)
        print('epsilon, b prime, FD, b second, FD',e,p,dp,pp,dd)
        assert_allclose([dp,dd],[p,pp],rtol=3e-6)
    for model in ('sharp','smooth','fine'):
        d,r,w=np.loadtxt(DATA/('pole-'+model+'.txt')).T
        e,b,p,pp,c,h,z=np.loadtxt(DATA/('bound-'+model+'.txt')).T
        assert len(w)==17 and len(c)==33 and min(w)>0 and min(r)>0
        assert_allclose(z,8*np.pi*np.exp(e)*(p+pp))
        assert_allclose(h,b+np.exp(-e)*c/(16*np.pi))
        W=(z[0]-z[4])/(8*np.log(10))
        J=(c[4:]-c[:-4])/(e[4:]-e[:-4])
        W3=(J[0]-J[4])/(8*np.log(10))
        print(model,'response estimate, three-contact estimate, first reduced pole width',W,W3,w[0]/d[0]**2)
        assert_allclose([W,W3,w[0]/d[0]**2],10.765990419,rtol=1.e-4)
        powers = width_exponents(d, w)
        print(model, 'two-point exponents from the outer to the inner decade', powers)
        assert_allclose(powers, [1.92868, 1.98670, 1.99806, 1.99975], atol=5e-6, rtol=0)
        for count in (9, 11, 13):
            W0, W1, W2 = fit_width(d[:count], w[:count])[:3]
            flexible = fit_width(d[:count], w[:count], extra_sqrt=True)
            print(model, count, 'W1 with a free sqrt(delta) term', flexible[1])
            intercept, log_term = fit_width(r[:count], w[:count])[:2]
            print(model, count, 'W0 W1 W2, energy intercept, relative log',
                  W0, W1, W2, intercept, log_term/intercept)
            assert_allclose(log_term/intercept, slope, atol=1e-3, rtol=0)
        if model == 'fine':
            literature_widths(d[-1], w[-1], limit)
            extrapolation(d, w, e, c, z, limit)
    print('Checks passed')
if __name__=='__main__':
    check()
