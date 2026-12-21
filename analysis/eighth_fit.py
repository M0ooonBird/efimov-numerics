"""Fit free endpoint coefficients. Use --odd-only to check Sec. S4.C."""
import argparse
from paths import DATA
import mpmath as mp

def _exponent():
    return mp.findroot(lambda s: s*mp.cosh(mp.pi*s/2)
                       -8/mp.sqrt(3)*mp.sinh(mp.pi*s/6), 1)


with mp.workdps(96):
    s0 = _exponent()


@mp.workdps(96)
def leading(highest):
    """Coefficients of theta^(2n) log(theta)^(n-1), n >= 2."""
    u = 2/(mp.pi*mp.sqrt(3))
    v = 4*mp.pi/(3*mp.sqrt(3))-1
    c4 = -16*(4*mp.pi-3*mp.sqrt(3))/(3*mp.sqrt(3)*mp.pi)*mp.coth(mp.pi*s0)
    g = [mp.mpf(0), mp.mpf(1)]
    for j in range(1, highest-1):
        square = sum(g[k]*g[j-k] for k in range(1,j))
        g.append((2*g[j]+6*v*square)/(j+1))
    return {2*n:c4*u**(n-2)*g[n-1] for n in range(2,highest+1)}


def rows(path, *, digits=96):
    # Conversion loses precision if postponed until after log and atan.
    with mp.workdps(digits):
        return _read_spectrum(path, _exponent())


def _read_spectrum(path, exponent):
    data = []
    for line in path.read_text().splitlines()[1:]:
        x, mu = map(mp.mpf,line.split())
        t = mp.atan(x/(1-mu))
        y = exponent*mp.log((1-mu)**2+x*x)
        data.append((t,y))
    return data


@mp.workdps(96)
def fit(data, top=14, weight=7, stress=False):
    terms = [(k,j) for k in range(2,top+1,2) for j in range(k//2)]
    terms.append((7,0))
    if stress:
        terms.extend([(3,0),(5,0),(5,1),(7,1),(7,2),(7,3),(9,0),(9,1)])
    design = mp.matrix([[t**(k-weight)*mp.log(t)**j for k,j in terms] for t,y in data])
    rhs = mp.matrix([y/t**weight for t,y in data])
    coeff,_ = mp.qr_solve(design,rhs)
    return dict(zip(terms,coeff))


@mp.workdps(96)
def value(coeff,t,top):
    return sum(c*t**k*mp.log(t)**j for (k,j),c in coeff.items() if k<=top and k%2==0)


@mp.workdps(96)
def odd_windows(data):
    """Supplemental Sec. S4.C. Zero-based indices, 28 even and 9 odd columns."""
    print("branch 9: indices, points, columns, residual dof, theta^7, theta^7 log^3, C4")
    for start in (5,3):
        window = data[start:42]
        result = fit(window,14,8,True)
        assert len(window) == 42-start and len(result) == 37
        assert (3,0) in result and (3,1) not in result
        print(f"{start}-41", len(window), len(result), len(window)-len(result),
              *(mp.nstr(result[k],14) for k in [(7,0),(7,3),(8,3)]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--odd-only",action="store_true",
                        help="print the two odd-power fits")
    if parser.parse_args().odd_only:
        odd_windows(rows(DATA/"high-9-0.08.txt"))
        raise SystemExit
    for k,v in leading(7).items():
        print("prediction",k,mp.nstr(v,18))
    # Do not mix earlier exploratory runs into the published scan.
    spectra = [DATA/f"high-{level}-{step}.txt"
               for level,step in [(5,"0.13"),(7,"0.105"),(8,"0.09"),(9,"0.08")]]
    if not all(path.is_file() for path in spectra):
        raise FileNotFoundError("Run python run.py eighth first to generate all four spectra.")
    for path in spectra:
        data = rows(path)
        if len(data)<38:
            raise ValueError(f"Incomplete spectrum: {path}")
        print(path.name,len(data))
        for start,end,top,weight,stress in [(0,38,14,7,False),(3,38,14,8,False),
                                             (6,38,12,7,False),(0,38,14,7,True)]:
            coeff = fit(data[start:end],top,weight,stress)
            print("window/order/weight/stress",start,end,top,weight,stress)
            print(" ".join(f"{k}:{mp.nstr(v,14)}" for k,v in coeff.items()
                           if k[0]<=8 or k==(10,4)))
        if path.name=="high-9-0.08.txt":
            odd_windows(data)
            other=fit(rows(DATA/"high-8-0.09.txt")[:38])
            for t,y in data[:12:3]:
                print("cross-grid angle/errors",mp.nstr(t,9),
                      *[mp.nstr(abs(y-value(other,t,k)),7) for k in (4,6,8)])
        if path.name=="high-8-0.09.txt":
            coeff=fit(data[:38])
            for t,y in data[::5]:
                print("angle/errors",mp.nstr(t,7),*[mp.nstr(abs(y-value(coeff,t,k)),6)
                                                   for k in (4,6,8)])
