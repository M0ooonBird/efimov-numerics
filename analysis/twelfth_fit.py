"""Extract angular polynomials from the bound spectrum, testing leading logs."""
from paths import DATA
import mpmath as mp
from eighth_fit import leading, rows as _rows

FIT_DIGITS = 150


def rows(path):
    return _rows(path, digits=FIT_DIGITS)


@mp.workdps(FIT_DIGITS)
def extract(data, top, weight, odd=()):
    # Leave even the leading logarithms free so the recursion is testable.
    terms = [(k,j) for k in range(2,top+1,2) for j in range(k//2)] + list(odd)
    design = mp.matrix([[t**(k-weight)*mp.log(t)**j for k,j in terms] for t,y in data])
    rhs = mp.matrix([y/t**weight for t,y in data])
    result,_ = mp.qr_solve(design,rhs)
    return dict(zip(terms,result))


@mp.workdps(FIT_DIGITS)
def grid_fit(data,start,end,top,weight,odd_depth):
    # The log mesh weakly breaks continuous momentum identities. Permit odd
    # nuisance terms separately on each grid and test that they shrink.
    odd = [(k,j) for k in range(5,odd_depth+1,2) for j in range((k-3)//2)]
    if not 0 <= start < end <= len(data):
        raise ValueError(f"Window [{start}:{end}] outside spectrum with {len(data)} rows")
    select = data[start:end]
    coeff = extract(select,top,weight,odd=odd)
    print("indices (zero based, last excluded)",start,end,"top",top,
          "weight",weight,"odd through",odd_depth)
    print("angular interval",mp.nstr(select[-1][0],9),mp.nstr(select[0][0],9))
    for n in [8,10,12]:
        print(n,*(mp.nstr(coeff[n,j],17) for j in range(n//2)))
    print("odd nuisance",*[mp.nstr(coeff[k],5) for k in odd])
    return coeff


if __name__ == '__main__':
    print("Leading-log predictions")
    for k,v in leading(7).items():
        print(k,mp.nstr(v,19))
    windows = {
        'deep-8-0.10.txt': [(5,65,18,11,9),(8,68,18,11,9),(4,69,20,11,9)],
        'deep-9-0.085.txt': [(2,57,18,11,9),(4,59,18,11,9),(4,57,18,11,7),(2,60,18,11,11),(4,61,18,11,11)]
    }
    for name,cases in windows.items():
        print(name)
        data = rows(DATA/name)
        for case in cases:
            grid_fit(data,*case)
