"""Compare the matched radial law and pole-subtracted expansions with STM data."""
import numpy as np
from global_radial import wp, pole, s0, coefficients, evaluate
from radial_fredholm import Fredholm, c
from efimov_delta import delta_from_theta, conformal_phase
from paths import DATA


def main():
    theta,_,exact,stm,difference=np.loadtxt(DATA/"fredholm-check.txt").T
    if len(theta) != 191:
        raise ValueError("Expected the 191-angle global grid")
    print("Independent angular points",len(theta))
    print("Fredholm vs STM maximum",max(abs(difference)))
    print("pole",pole,"mapped",wp)
    print("unitary derivative",np.pi*c*(1-1/np.cosh(np.pi*s0)))
    print("atom-dimer cusp coefficient",Fredholm(12,40,.0015,.76).dimer_cusp())
    raw=np.array([conformal_phase(x) for x in theta])
    matched=np.array([delta_from_theta(x) for x in theta])
    print("raw and matched errors",max(abs(raw-stm)),max(abs(matched-stm)))
    print("matched endpoints",matched[0],matched[-1])
    print("raw endpoints",raw[0],raw[-1])
    # Regression budgets for these specific samples, not a uniform error bound.
    other = np.loadtxt(DATA / "global-stm-8.txt")
    np.testing.assert_array_equal(other[:,0], theta)
    for name, values, reference, tol in (
        ("two STM branches", other[:,1], stm, 5e-11),
        ("direct determinant", exact, stm, 2e-11),
        ("raw global fit", raw, stm, 1e-10),
        ("matched phase", matched, stm, 2e-10),
    ):
        if not (np.all(np.isfinite(values)) and np.all(np.isfinite(reference))):
            raise ValueError(f"Nonfinite values: {name}")
        np.testing.assert_allclose(values, reference, atol=tol, rtol=0,
                                   err_msg=name, equal_nan=False)
    np.savetxt(DATA/"global-errors.txt",np.c_[theta,stm,exact,raw,matched,raw-stm,matched-stm],
               header="theta STM Fredholm raw matched raw_minus_STM matched_minus_STM")
    orders = np.arange(49)
    errors = [orders]
    for method in ('plain', 'kinematic', 'pole'):
        coeff = coefficients(192, method)
        maximum = np.array([max(abs(evaluate(theta, n, coeff, method) - stm)) for n in orders])
        print(method, [(n, float(maximum[n])) for n in [4, 6, 8, 10, 12, 16, 20, 32, 48]])
        errors.append(maximum)
    np.savetxt(DATA / 'degree-errors.txt', np.column_stack(errors),
               header='degree plain kinematic pole')


if __name__ == "__main__":
    main()
