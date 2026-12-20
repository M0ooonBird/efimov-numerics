"""Fourier tests for additional singularities. A finite scan cannot exclude all poles."""
from phase_diagnostics import Circle
from paths import DATA
import numpy as np

def scan():
    inner=Circle(18,.524,384)
    outer=Circle(14,.539,256)
    rows=[]
    for x in np.r_[np.geomspace(.01,.39,17),np.linspace(.40,.55,31)]:
        _,negative=inner.coefficients(x)
        rows.append((x,negative))
    np.savetxt(DATA/"inner-scan.txt",rows,header="x max_abs_negative_1_to_100")
    print("inner negative modes",max(r[1] for r in rows),flush=True)
    rows=[]
    for x in np.r_[np.linspace(.41,.56,76),np.linspace(.57,3*np.pi/4,64)]:
        q,strength,defect=outer.pole_test(x)
        rows.append((x,q.real,q.imag,abs(q),strength,defect))
    np.savetxt(DATA/"outer-scan.txt",rows,header="x real_q imag_q modulus first_moment max_defect")
    print("near crossing",min(rows,key=lambda r:abs(r[0]-r[3])))
    print("outer maximum moment defect",max(r[-1] for r in rows))
    print("largest radius above .54",max(r[3] for r in rows if r[0]>=.54))

if __name__=="__main__":
    scan()
