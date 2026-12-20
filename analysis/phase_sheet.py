"""Continue the physical logarithm to the left half-plane."""
import numpy as np
from phase_roots import Transfer, complex_root


def left_pole(t):
    # theta=-q below the negative real axis, Re q and Im q positive.
    def det(q):
        return t.determinants(q,np.log(q)-1j*np.pi)[0]
    q=complex_root(lambda v:det(v)[0],.343+.284j)
    step=1e-6
    derivative=(det(q+step)[0]-det(q-step)[0])/(2*step)
    print("left sheet",len(t.m),-q,abs(q),abs(det(q)[1]),abs(derivative),flush=True)


if __name__=="__main__":
    for n in (9,14,20,26):
        left_pole(Transfer(n,3e-10))
