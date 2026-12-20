"""Run numerical calculations with all their prerequisites in separate Python processes."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
ANALYSIS = ROOT / "analysis"
RESULTS = ROOT / "results"

# Every named calculation includes its input generators, in execution order.
# Isolating processes also isolates the different mpmath and decimal precisions.
LOCAL_GRID = "compare_expansion.py --compute"
JOBS = {
    "demo": (
        "delta_example.py",
        "radial_demo.py",
    ),
    "threshold": (
        "twelfth_spectrum.py --level 8 --step 0.10 --stride 2",
        "twelfth_spectrum.py --level 9 --step 0.085 --stride 3",
        "twelfth_fit.py",
        "rapidity_normalization.py --transfer",
    ),
    "angles": (
        LOCAL_GRID,
        "compare_threshold_fits.py",
        "range_check.py",
    ),
    "poles": (
        "solve.py",
        "table_iii.py",
        "check.py",
    ),
    "contours": (
        "solve.py fine",
        "track_poles.py",
        "track_poles.py --cutoff",
    ),
    "eighth": (
        "eighth_spectrum.py --level 5 --step 0.13",
        "eighth_spectrum.py --level 7 --step 0.105",
        "eighth_spectrum.py --level 8 --step 0.09",
        "eighth_spectrum.py --level 9 --step 0.08",
        "eighth_fit.py",
        "eighth_fit.py --odd-only",
    ),
    "global": (
        "global_sample.py --stm",
        "global_checks.py",
        "edge_check.py",
    ),
    "singularities": (
        "angular_pole.py --ultra",
        "angular_diagnostics.py --fixed",
    ),
    "modes": (
        LOCAL_GRID,
        "phase_circle.py 18 0.524 384 3e-10",
        "phase_circle.py 14 0.539 256 3e-10",
        "phase_diagnostics.py",
        "phase_scan.py",
    ),
    "kernel": (
        "integrability_checks.py",
        "jacobi_phase.py",
    ),
}
GROUPS = {
    "tables": ("threshold", "angles", "poles"),
    "all": tuple(JOBS),
}


def plan(names):
    groups = [item for name in names for item in GROUPS.get(name, (name,))]
    # The full pole calculation also generates the fine grid for contour tests.
    steps = ("solve.py" if step == "solve.py fine" and "poles" in groups else step
             for group in groups for step in JOBS[group])
    return list(dict.fromkeys(steps))


def run(step):
    script, *args = step.split()
    env = os.environ.copy()
    for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        env[name] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    cmd = [sys.executable, "-B", "-u", str(ANALYSIS / script), *args]
    log = RESULTS / (step.replace(".py", "").replace(" ", "_") + ".log")
    print(f"\n>>> python analysis/{step}", flush=True)
    start = time.perf_counter()
    with log.open("w", encoding="utf-8") as stream:
        with subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding="utf-8") as proc:
            for line in proc.stdout:
                stream.write(line)
                stream.flush()
                print(line, end="", flush=True)
    print(f"{script}: {time.perf_counter()-start:.2f} s, exit {proc.returncode}", flush=True)
    if proc.returncode:
        raise SystemExit(f"{script} stopped with exit code {proc.returncode}. See {log}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", nargs="+", choices=(*JOBS, *GROUPS))
    parser.add_argument("--list", action="store_true", help="show the commands without running them")
    args = parser.parse_args()
    steps = plan(args.jobs)
    if args.list:
        for step in steps:
            print(f"python analysis/{step}")
        return
    if not __debug__:
        parser.error("Run without -O so the numerical checks remain enabled.")
    RESULTS.mkdir(exist_ok=True)
    for step in steps:
        run(step)
    print(f"\nCompleted {len(steps)} steps. Results in {RESULTS}")


if __name__ == "__main__":
    main()
