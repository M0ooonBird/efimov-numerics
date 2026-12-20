"""Sample one circle of the frozen-log Taylor variable z=theta^2."""
from phase_transfer import Transfer
from paths import DATA
import numpy as np
import argparse

def sample(n,r,count,tol):
    t=Transfer(n,tol)
    blocks=[]
    for phi in np.arange(count+1)*np.pi/count:
        angle=r*np.exp(.5j*phi)
        blocks.append(t.prepare(angle))
    path=DATA / f'circle-{n}-{r}-{count}.npz'
    np.savez(path,M=[p[0] for p in blocks],B=[p[1] for p in blocks],factor=[p[2] for p in blocks])
    print(path,t.s,flush=True)

if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("modes", type=int)
    parser.add_argument("radius", type=float)
    parser.add_argument("count", type=int)
    parser.add_argument("tolerance", type=float)
    args = parser.parse_args()
    sample(args.modes, args.radius, args.count, args.tolerance)
