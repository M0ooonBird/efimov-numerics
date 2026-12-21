"""Smoke and regression tests. From the package root run
python -B -m unittest discover -s tests -v
The first group does not require computed results. The data-dependent tests
skip missing inputs; run python run.py all for all of them.
"""
from pathlib import Path
from decimal import Decimal, getcontext, localcontext
import math
import os
import sys
import tempfile
import unittest
from unittest.mock import patch

for name in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS"):
    os.environ[name] = "1"

import mpmath as mp
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))
sys.path.insert(0, str(ROOT))
import run
import compare_expansion as ce
import efimov_delta as fast
import spectrum
import table_iii
from paths import DATA


class NumericalTests(unittest.TestCase):
    def test_plan_no_duplicate_solve(self):
        plan = run.plan(["poles","contours","angles","modes"])
        self.assertEqual(plan.count("solve.py"),1)
        self.assertNotIn("solve.py fine", plan)
        self.assertEqual(plan.count(run.LOCAL_GRID),1)

    def test_first_crossing(self):
        x = [.1,.2,.3]
        self.assertAlmostEqual(ce.first_crossing(x, x, .15), .15)
        self.assertEqual(ce.first_crossing(x, x, .1), .1)
        for y in ([.3,.1,.1], [.01,.02,.03], [.1,np.nan,.3]):
            with self.assertRaises(ValueError):
                ce.first_crossing(x, y, .2)

    def test_efimov_endpoints(self):
        self.assertAlmostEqual(fast.delta(-math.pi),fast.DELTA_ZERO,places=13)
        self.assertEqual(fast.delta(-math.pi/2),0.)
        self.assertAlmostEqual(fast.delta(-math.pi/4),6.027306782,places=9)
        self.assertAlmostEqual(fast.phase_change(1e-10)/1e-20,-1.040026854001315,places=12)
        edge = -math.pi/4
        interior = math.nextafter(edge,-math.inf)
        slope = (fast.delta(edge)-fast.delta(interior))/math.sqrt(edge-interior)
        self.assertAlmostEqual(slope,9.5531861,delta=2e-6)
        with self.assertRaises(ValueError):
            fast.delta(math.nextafter(edge, math.inf))

    def test_sparse_angular_grid(self):
        y=spectrum.radial_law(6,10,[3*math.pi/4])
        self.assertEqual(y.shape,(3,2))
        import radial_demo
        _,ref=radial_demo.radial(y[:,0]-math.pi, branch=6, order=10)
        np.testing.assert_allclose(y[:,1],ref,atol=2e-12,rtol=0)
        np.testing.assert_allclose(y[:,1],[-.82619948,0.,6.02730678],atol=2e-7,rtol=0)

    def test_reference_ratios(self):
        p=np.array(table_iii.prediction())
        table_iii.check_reference([("test",11,25,p)])
        for changed in ([0.,0.,0.,0.,151.], [0.,4.,0.,0.,48.], [0.,0.,0.,0.,np.nan]):
            with self.assertRaises(AssertionError):
                table_iii.check_reference([("test",11,25,p+changed)])
        # A small absolute K1 shift can still fail the tighter central ratio test.
        with self.assertRaises(AssertionError):
            table_iii.check_reference([("test",11,25,p+[0,0,0,0,1])])

    def test_missing_or_invalid_data(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(table_iii,"DATA",Path(folder)):
            pole=np.ones((17,3))
            pole[:,0]=np.logspace(-6,-2,17)
            bound=np.ones((33,7))
            bound[:,0]=np.logspace(-10,-2,33)
            np.savetxt(Path(folder)/"pole-model.txt",pole)
            for error in ["nan","wrong spacing","missing row"]:
                a=bound.copy()
                if error=="nan":
                    a[7,-1]=np.nan
                elif error=="wrong spacing":
                    a[7,0]*=1.05
                else:
                    a=a[:-1]
                np.savetxt(Path(folder)/"bound-model.txt",a)
                with self.assertRaises(ValueError):
                    list(table_iii.grid_fits("model"))

    def test_precision_context(self):
        with localcontext() as ctx,mp.workdps(31):
            ctx.prec=33
            import twelfth_spectrum as deep
            import eighth_spectrum as coarse
            import twelfth_fit
            self.assertEqual((mp.mp.dps,getcontext().prec),(31,33))
            a=deep.kernel(Decimal(".1"),-6,10,1)
            coarse.kernel(Decimal(".1"),-6,10,1)
            with localcontext() as small,mp.workdps(18):
                small.prec=21
                b=deep.kernel(Decimal(".1"),-6,10,1)
                self.assertEqual((mp.mp.dps,getcontext().prec),(18,21))
            np.testing.assert_array_equal(a,b)
            self.assertEqual((mp.mp.dps,getcontext().prec),(31,33))

    def test_log_grid_cache(self):
        import eighth_spectrum as coarse
        for finite in (1,0):
            mat = coarse.kernel(Decimal("0.13"),-10,32,finite)
            cached = coarse.profile.approximate(mat)
            for j in [0,3,6]:
                sl = slice(j,j+32)
                np.testing.assert_array_equal(cached[sl,sl], coarse.profile.approximate(mat[sl,sl]))
                np.testing.assert_array_equal(mat[sl,sl],mat[sl,sl].T)

    def test_fixed_point_terms(self):
        import eighth_spectrum as coarse, twelfth_spectrum as deep
        # Cover both series and log forms on the two sides of 1e-4.
        with mp.workdps(130):
            for solver, digits in ((coarse,67), (deep,104)):
                for sample in ("1e-60", "0.00009999", "0.0001", "0.000100001", "0.25", "0.5"):
                    exact=mp.atanh(mp.mpf(sample))
                    got=mp.mpf(str(solver.atanh(Decimal(sample))))
                    self.assertLess(abs(got/exact-1),mp.mpf(10)**(5-digits))

    def test_newton_zero(self):
        from solve import Branch
        branch=Branch(1e-7,4,False,0)
        with self.assertRaises(ValueError):
            branch.solve(0.,False)
        self.assertTrue(np.isfinite(branch.threshold_slope()))


class WorkflowTests(unittest.TestCase):
    @unittest.skipUnless((DATA/"deep-9-0.085.txt").exists(),"run threshold first")
    def test_twelfth_fit(self):
        import twelfth_fit
        odd=[(k,j) for k in (5,7,9) for j in range((k-3)//2)]
        filename=DATA/"deep-9-0.085.txt"
        values=[]
        for digits in (15,75):
            with mp.workdps(digits):
                data=twelfth_fit.rows(filename)
                c=twelfth_fit.extract(data[4:59],18,11,odd=odd)
                self.assertAlmostEqual(float(c[12,0]),-170.49753465,delta=1e-7)
                self.assertAlmostEqual(float(c[12,5]),-2.1211543057151,delta=1e-10)
                self.assertEqual(mp.mp.dps,digits)
                values.append(c)
        self.assertEqual(values[0],values[1])

    @unittest.skipUnless((DATA/"comparison-7.txt").exists(),"run angles first")
    def test_angular_grid_errors(self):
        # Recompute Table II and the phase-error crossings in Table S5 (Sec. S4.F).
        for branch in (6,7):
            t,delta=np.loadtxt(DATA/f"comparison-{branch}.txt").T
            keep=(t>=.01) & (t<=.55)
            x=t[keep]
            errors=abs(ce.change(x,6)-(delta[keep]-delta[0]))
            for hi, count, expected in ((.2,51,1.90e-7),(.3,101,4.18e-5)):
                select=(x>=.1)&(x<=hi)
                self.assertEqual(int(select.sum()),count)
                self.assertAlmostEqual(max(errors[select]),expected,delta=0.005*expected)
            crossing=ce.first_crossing(x,errors,1e-4)
            self.assertAlmostEqual(crossing,.320869,delta=2e-6)

    @unittest.skipUnless((DATA/"inner-scan.txt").exists(),"run modes first")
    def test_cauchy_samples(self):
        inner=np.loadtxt(DATA/"inner-scan.txt")
        outer=np.loadtxt(DATA/"outer-scan.txt")
        self.assertEqual(inner.shape,(48,2))
        self.assertEqual(outer.shape,(140,6))
        self.assertTrue(np.isfinite(inner).all() and np.isfinite(outer).all())
        self.assertLess(np.max(inner[:,1]),1e-10)
        self.assertLess(np.max(outer[:,-1]),2e-6)
        self.assertLess(np.max(outer[outer[:,0]>=.54,3]),.533)

    @unittest.skipUnless((DATA/"bound-fine.txt").exists(),"run poles first")
    def test_paper_windows(self):
        rows=[(label,nw,nk,row) for key,label in table_iii.GRIDS
              for nw,nk,row in table_iii.grid_fits(key)]
        self.assertEqual(len(rows),9)
        table_iii.check_reference(rows)

    @unittest.skipUnless((DATA/"global-stm-9.txt").exists(),"run global first")
    def test_independent_stm(self):
        theta,ref=np.loadtxt(DATA/"global-stm-9.txt").T
        self.assertEqual(len(theta),191)
        got=np.array([fast.delta_from_theta(t) for t in theta])
        np.testing.assert_allclose(got,ref,atol=2e-10,rtol=0,equal_nan=False)


if __name__=="__main__":
    unittest.main()
