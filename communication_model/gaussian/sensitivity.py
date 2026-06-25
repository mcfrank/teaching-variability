"""Calibration sweeps for the Gaussian teaching game.

The uncertain teacher's optimal number of assessments (the Fig-1 peak) is set by two
parameters: how much a student learns from one teaching example (the observation
precision TAU) and how informative one assessment is (ASSESS_QUERY_PREC). This script
sweeps each (holding the other at its default) for the sortedUncertain condition at the
example regime target = .6, 5 teachers, and writes:

    sensitivity_tau.csv         -- IG vs numAssessments for several TAU
    sensitivity_assessprec.csv  -- IG vs numAssessments for several assessment precisions
"""
import numpy as np
import pandas as pd
import teaching_model_gaussian as g

TARGET, N_TEACHERS, TRIALS = 0.6, 5, 50


def sweep(param, values, default_tau=2.0, default_qp=g.ASSESS_QUERY_PREC):
    rows = []
    for v in values:
        g.TAU = v if param == "tau" else default_tau
        g.ASSESS_QUERY_PREC = v if param == "query_prec" else default_qp
        rng = np.random.default_rng(0)
        acc = {na: 0.0 for na in g.NUM_ASSESSMENTS_ARRAY}
        for _ in range(TRIALS):
            m0, lam0 = g.generate_school(rng)
            for na in g.NUM_ASSESSMENTS_ARRAY:
                est = g.assess(m0, na, rng)
                acc[na] += g._admin_ig(m0, lam0, est, N_TEACHERS, TARGET, 12 - na,
                                       g.LAMBDA_T, g.TAU, g.EXAMPLE_BOUNDS,
                                       "uncertain", "est", rng)
        for na, val in acc.items():
            rows.append({param: v, "numAssessments": na, "IG": val / TRIALS})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    sweep("tau", [1.0, 2.0, 4.0, 8.0, 16.0]).to_csv("sensitivity_tau.csv", index=False)
    print("wrote sensitivity_tau.csv")
    sweep("query_prec", [2.0, 4.0, 8.0, 16.0, 32.0]).to_csv("sensitivity_assessprec.csv", index=False)
    print("wrote sensitivity_assessprec.csv")
