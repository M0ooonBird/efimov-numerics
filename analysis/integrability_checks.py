"""Independent tests of the IIKS form, Cauchy readout and diagonal evolution."""
from paths import DATA
import numpy as np
from radial_fredholm import Fredholm,s0,c,multiplier
from cauchy_phase import solve_grid,flow
from diagonal_flow import discretize,diagonal_flow
from unitary_series import series

pi=np.pi


def sinh_ratio(a,p):
    out=np.empty_like(p,dtype=complex)
    nz=p!=0
    out[~nz]=a/pi
    out[nz]=np.sinh(a*p[nz])/np.sinh(pi*p[nz])
    return out


def transformed_det(z,p,weight):
    # weight carries the boundary value W=(1-k-i0)^(-1).
    # Multiplying by k gives W-1, including the outgoing delta mass.
    r=weight*multiplier(p)
    a=np.arccos(complex(-z))
    H=z/np.sin(a)*(sinh_ratio(a,p[:,None]-p)-sinh_ratio(a,p[:,None]+p))
    sign,logabs=np.linalg.slogdet(np.eye(len(p))-H*r)
    return sign*np.exp(logabs)


def phase_error(S,z,reference):
    return abs(np.angle(S*np.exp(1j*(s0*np.log1p(z*z)-reference))))


def main():
    f=Fredholm(12,40,.0015,.76)
    p,w,*_=discretize(36,18)
    for z in [-3.,-.7,.5,.95]:
        sign,logabs=f.det(z)
        original=sign*np.exp(logabs)
        new=transformed_det(z,p,w)
        print("full determinant",z,original,new,"difference",abs(new-original),flush=True)
    positive=np.array([.05,.1,.2,.3,.4,.5,.6,.7,.8])
    z=np.r_[positive,-positive]
    ref=f.phase(z)
    errors=[]
    for end,n in [(14,10),(18,16),(22,20)]:
        S=diagonal_flow(positive,end,n,tol=2e-11).ravel()
        errors.append(phase_error(S,z,ref))
        print("diagonal flow",end,n,"max phase error",max(errors[-1]),
              "max modulus error",max(abs(abs(S)-1)),flush=True)
    S=flow(positive,end=18,order=18,depth=.30,tol=2e-11).ravel()
    print("two-field check",max(phase_error(S,z,ref)),flush=True)
    np.savetxt(DATA/"flow-check.txt",np.column_stack([z,ref,*errors]),header="zeta reference error_14 error_18 error_22")
    test=np.array([-100.,-10.,-3.,-1.,-.5,.5,.8,.9,.95,.99])
    reference=f.phase(test)
    rows=[]
    for end,n in [(30,18),(48,20),(80,18)]:
        p,w,*_=discretize(end,n)
        x=1/np.cosh(pi*p)
        leg=np.sqrt(x*(1-x))
        for b,d in zip(test,reference):
            if end==80 and b<.95:
                continue
            S,defect=solve_grid(b,x,leg,w)
            rows.append((b,end,n,phase_error(S,b,d),defect))
    np.savetxt(DATA/"cauchy-check.txt",rows,header="zeta cutoff order phase_error diagonal_identity_defect")
    print("Cauchy tests",rows[-2:],flush=True)
    a,h=series(100,64,18)
    np.savetxt(DATA/"unitary-coefficients.txt",np.c_[np.arange(101),a,h.imag,h.real],
               header="power phase reflection_phase spurious_real_log_S")
    print("unitarity",a[1:7],"second derivative",2*a[2],"unitarity defect",max(abs(h.real)))
    print("scaled coefficients",[(n,n**1.5*h[n].imag) for n in [10,20,40,60,80,100]])
    for b in [.1,.3,.5,.7,.8]:
        print("Maclaurin",b,np.polynomial.polynomial.polyval(b,a),float(f.phase(b)))


if __name__ == "__main__":
    main()
