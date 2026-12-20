"""Twelfth-order STM spectrum with a local precision profile."""
import argparse
from log_spectrum import LogSpectrum

profile = LogSpectrum(
    digits=104, pi_digits=115, scale=130, terms_stop=29, iterations=14,
    refactors=5, tolerance=1e-49, depth=79, end_log=18.2, prefix="deep",
)
atanh, kernel, eigen, run = profile.atanh, profile.kernel, profile.eigen, profile.run
unit, s, pi = profile.unit, profile.s, profile.pi


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--level',type=int,default=8)
    parser.add_argument('--step',default='0.10')
    parser.add_argument('--stride',type=int,default=2)
    args=parser.parse_args()
    run(args.level,args.step,args.stride)
