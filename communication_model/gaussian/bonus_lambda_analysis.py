"""Bonus analysis: prior precision (confidence / stubbornness) as a teaching axis.

The Gaussian model exposes a dimension the coin model cannot naturally express:
each student's prior *precision* lambda0 -- how confident (or stubborn) they are,
independent of whether their belief is correct. This script produces two tidy CSVs:

1. bonus_perstudent.csv  -- per-student information gain in a single mixed class as a
   function of (prior-mean error |m0 - target|, prior precision lambda0). Shows that
   the least teachable students are the confident-AND-wrong ones.

2. bonus_grouping.csv  -- summed IG vs number of classes under four grouping strategies
   when confidence varies: random, by ability (m0), by confidence (lambda0), and by the
   precision-weighted prior mean (the natural sufficient statistic). Shows which
   tracking criterion recovers the most learning when students differ in confidence.

Uses a perfect-knowledge teacher throughout to isolate the structural effect of
confidence heterogeneity from assessment noise.
"""
import numpy as np
import pandas as pd
import teaching_model_gaussian as g

TARGET = 0.6
M_EXAMPLES = 12          # 0 assessments
LAM_T, TAU, BOUNDS = g.LAMBDA_T, g.TAU, g.EXAMPLE_BOUNDS
SPREAD = 5.0             # lambda0 ranges over a factor of 5 around the nominal value


def per_student_ig(m0, lam0, xbar):
    """Per-student IG (nats) for a class shown lecture mean xbar."""
    vT = 1.0 / LAM_T
    old = g.kl_gauss(TARGET, vT, m0, 1.0 / lam0)
    lam_n = lam0 + M_EXAMPLES * TAU
    m_n = (lam0 * m0 + M_EXAMPLES * TAU * xbar) / lam_n
    new = g.kl_gauss(TARGET, vT, m_n, 1.0 / lam_n)
    return old - new


def main():
    # ---- 1. per-student teachability in one mixed class (perfect teacher) ----
    rng = np.random.default_rng(0)
    rows = []
    for trial in range(40):
        m0, lam0 = g.generate_school(rng, lambda0=g.LAMBDA0, lambda0_spread=SPREAD)
        xbar = g.optimal_xbar(m0, lam0, M_EXAMPLES, TARGET, TAU, BOUNDS)  # one class of 100
        ig = per_student_ig(m0, lam0, xbar)
        for j in range(len(m0)):
            rows.append(dict(trial=trial, m0=m0[j], lam0=lam0[j],
                             mean_error=abs(m0[j] - TARGET), prior_sd=1.0 / np.sqrt(lam0[j]),
                             IG=ig[j]))
    pd.DataFrame(rows).to_csv("bonus_perstudent.csv", index=False)
    print("wrote bonus_perstudent.csv")

    # ---- 2. grouping-strategy comparison under confidence heterogeneity ----
    def grouped_ig(m0, lam0, n_teachers, key):
        order = np.argsort(key, kind="stable")
        tm, tl = m0[order], lam0[order]
        total = 0.0
        for lo, hi in g.distribute_indices(len(tm), n_teachers):
            xbar = g.optimal_xbar(tm[lo:hi], tl[lo:hi], M_EXAMPLES, TARGET, TAU, BOUNDS)
            total += float(per_student_ig(tm[lo:hi], tl[lo:hi], xbar).sum())
        return total

    rng = np.random.default_rng(0)
    rows = []
    for trial in range(100):
        m0, lam0 = g.generate_school(rng, lambda0=g.LAMBDA0, lambda0_spread=SPREAD)
        # precision-weighted prior mean is the per-student quantity the lecture acts on
        pw = (lam0 * m0)
        keys = {"random": np.arange(len(m0)), "by ability (m0)": m0,
                "by confidence (lambda0)": lam0, "by weighted prior": pw}
        for n_teachers in g.NUM_TEACHERS_ARRAY:
            for name, key in keys.items():
                rows.append(dict(trial=trial, numTeachers=n_teachers, grouping=name,
                                 IG=grouped_ig(m0, lam0, n_teachers, key)))
    pd.DataFrame(rows).to_csv("bonus_grouping.csv", index=False)
    print("wrote bonus_grouping.csv")


if __name__ == "__main__":
    main()
