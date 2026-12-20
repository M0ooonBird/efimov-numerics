"""Eighth-order STM spectrum with a local precision profile."""
import argparse
from log_spectrum import LogSpectrum

profile = LogSpectrum(
    digits=67, pi_digits=75, scale=92, terms_stop=19, iterations=12,
    refactors=4, tolerance=1e-27, depth=56, end_log=12.6, prefix="high",
)
atanh, kernel, eigen, run = profile.atanh, profile.kernel, profile.eigen, profile.run
unit, s, pi = profile.unit, profile.s, profile.pi


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--level',type=int,default=5)
    parser.add_argument('--step',default='0.13')
    args=parser.parse_args()
    run(args.level,args.step)
