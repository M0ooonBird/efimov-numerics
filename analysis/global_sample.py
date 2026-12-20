"""Generate independent Fredholm and angular-grid tests for the global law."""
import argparse
from paths import DATA
import numpy as np
from radial_fredholm import Fredholm, inverse_length, edge

sigma=1.28


def reference_spectra():
    from spectrum import radial_law
    angles=np.unique(np.r_[np.linspace(0,edge,121),np.linspace(.02,2.34,53),
                           edge-10.**np.arange(-2.,-10.,-1),np.geomspace(.00001,.03,9)])
    for level,order in [(8,12),(9,13)]:
        data=radial_law(level,order,angles)
        np.savetxt(DATA/f"global-stm-{level}.txt",data,header="theta Delta")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stm",action="store_true",help="Also regenerate independent STM spectra")
    if parser.parse_args().stm:
        reference_spectra()
    f=Fredholm(n=12,limit=40,step=.0015,shift=.76)
    pole=f.pole()
    print("zero of D+",pole,"theta",-np.arctan(1/pole),flush=True)
    for n in [192,257]:
        w=np.cos(np.pi*(np.arange(n)+.5)/n)
        b=1-(sigma*(1-w)/(1+w))**2
        phase=f.phase(b)
        np.savetxt(DATA/f"fredholm-nodes-{n}.txt",np.c_[w,b,phase],
                   fmt="%.17g",header="w inverse_length Delta")
        print("nodes",n,flush=True)
    theta,stm=np.loadtxt(DATA/"global-stm-9.txt").T
    b=inverse_length(theta)
    phase=f.phase(b)
    np.savetxt(DATA/"fredholm-check.txt",np.c_[theta,b,phase,stm,phase-stm],
               fmt="%.17g",header="theta inverse_length Fredholm STM difference")
    print("endpoints",phase[0],phase[-1],"max STM difference",max(abs(phase-stm)),flush=True)
    g=Fredholm(n=10,limit=38,step=.0025,shift=.57)
    print("alternate pole",g.pole(),flush=True)
    check=g.phase(b)
    print("max quadrature change",max(abs(check-phase)),flush=True)
    np.savetxt(DATA/"fredholm-refinement.txt",np.c_[theta,phase,check,phase-check],
               fmt="%.17g",header="theta fine coarse difference")


if __name__=="__main__":
    main()
