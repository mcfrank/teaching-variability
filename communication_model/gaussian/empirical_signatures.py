"""Empirical signatures of the Gaussian teaching model, for grounding in education data.

Produces three tidy CSVs that connect the model to patterns documented in LMIC
classrooms (Ganimian, Jacobs Foundation 2026; Djaker, Ganimian et al.; Muralidharan
et al.). Figures are formatted so real data can be overlaid later (collaboration).

1. sig_est_actual.csv  -- the teacher's assessed estimate of each student's level vs the
   student's true level, at several assessment amounts. Without assessment the estimate
   is the population mean (predicts everyone is average -> "explains ~0% of variance",
   cf. Ganimian slide 7); assessment recovers the identity line. The compression toward
   the mean overestimates low students and underestimates high ones (cf. slide 8).

2. sig_assess_value.csv -- the gain from assessment (informed minus uninformed teacher)
   for each student, by true baseline level. The value of assessment concentrates on the
   students the uninformed teacher is most wrong about (the tails), mirroring the larger
   estimation gaps and larger diagnostic-feedback effects for low achievers (slides 8, 14).

3. sig_ig_mastery.csv -- the Fig-1 regime scored three ways: information gain (nats),
   reduction in squared error of belief, and "mastery" (fraction of students whose belief
   lands within epsilon of the concept). Shows the IG-based conclusions also hold under a
   test-score-like mastery metric (addresses Reviewer #1's request).
"""
import numpy as np
import pandas as pd
import teaching_model_gaussian as g

TARGET = 0.6
N_TEACHERS = 5
EPS = 0.1                      # "mastery" = belief mean within EPS of the concept value
LAM_T, TAU, BOUNDS = g.LAMBDA_T, g.TAU, g.EXAMPLE_BOUNDS


def per_student(true_m0, true_lam0, xbar, m, target):
    """Per-student IG (nats), squared errors before/after, and post belief mean."""
    vT = 1.0 / LAM_T
    old = g.kl_gauss(target, vT, true_m0, 1.0 / true_lam0)
    if m == 0:
        m_n = true_m0.copy()
        ig = np.zeros_like(true_m0)
    else:
        lam_n = true_lam0 + m * TAU
        m_n = (true_lam0 * true_m0 + m * TAU * xbar) / lam_n
        ig = old - g.kl_gauss(target, vT, m_n, 1.0 / lam_n)
    sq_pre = (true_m0 - target) ** 2
    sq_post = (m_n - target) ** 2
    return ig, sq_pre, sq_post, m_n


def class_xbar(believed_m0, lam0, m, target, mode, rng):
    if mode == "naive":
        if m == 0:
            return 0.0
        draws = rng.normal(target, 1.0 / np.sqrt(TAU), size=m)
        return float(np.clip(draws.mean(), BOUNDS[0], BOUNDS[1]))
    return g.optimal_xbar(believed_m0, lam0, m, target, TAU, BOUNDS)


def run_condition(m0, lam0, est, n_teachers, m, target, mode, sort_by, rng):
    """Per-student outcomes for one condition over a whole school (returns arrays)."""
    if sort_by == "true":
        order = np.argsort(m0, kind="stable")
    elif sort_by == "est":
        order = np.argsort(est, kind="stable")
    else:
        order = np.arange(len(m0))
    tm, tl, em = m0[order], lam0[order], est[order]
    ig = np.zeros(len(tm)); sqpre = np.zeros(len(tm)); sqpost = np.zeros(len(tm))
    for lo, hi in g.distribute_indices(len(tm), n_teachers):
        believed = tm[lo:hi] if mode == "perfect" else em[lo:hi]
        xbar = class_xbar(believed, tl[lo:hi], m, target, mode, rng)
        i, a, b, _ = per_student(tm[lo:hi], tl[lo:hi], xbar, m, target)
        ig[lo:hi] = i; sqpre[lo:hi] = a; sqpost[lo:hi] = b
    # undo ordering so arrays align with the input student index
    inv = np.argsort(order)
    return ig[inv], sqpre[inv], sqpost[inv]


def main():
    # ---------- 1. estimated vs actual level (slides 7-8) ----------
    rng = np.random.default_rng(0)
    rows = []
    for trial in range(30):
        m0, _ = g.generate_school(rng)
        for na in [0, 1, 2, 3, 4, 6, 8]:
            est = g.assess(m0, na, rng)
            for j in range(len(m0)):
                rows.append(dict(trial=trial, numAssessments=na,
                                 actual=m0[j], estimated=est[j]))
    pd.DataFrame(rows).to_csv("sig_est_actual.csv", index=False)
    print("wrote sig_est_actual.csv")

    # ---------- 2. value of diagnostic information by baseline level (slides 8, 14) -----
    # Like the diagnostic-feedback RCTs, the teacher gets student information WITHOUT
    # sacrificing teaching time: compare an informed teacher (knows levels) to an
    # uninformed one (assumes everyone is average), holding teaching time fixed.
    M_FIXED = 12
    rng = np.random.default_rng(0)
    rows = []
    for trial in range(60):
        m0, lam0 = g.generate_school(rng)
        est0 = g.assess(m0, 0, rng)   # uninformed: estimate == population mean
        est_known = m0                # informed: knows true levels (diagnostic report)
        _, pre0, post0 = run_condition(m0, lam0, est0, N_TEACHERS, M_FIXED, TARGET,
                                       "uncertain", "est", rng)
        _, pre1, post1 = run_condition(m0, lam0, est_known, N_TEACHERS, M_FIXED, TARGET,
                                       "uncertain", "est", rng)
        gain_uninf = pre0 - post0
        gain_inf = pre1 - post1
        for j in range(len(m0)):
            rows.append(dict(trial=trial, actual=m0[j],
                             assess_value=gain_inf[j] - gain_uninf[j]))
    pd.DataFrame(rows).to_csv("sig_assess_value.csv", index=False)
    print("wrote sig_assess_value.csv")

    # ---------- 3. IG vs mastery metric across the Fig-1 regime ----------
    conds = {
        "unsortedUncertainTeachers": ("uncertain", "none"),
        "sortedUncertainTeachers":   ("uncertain", "est"),
        "unsortedPerfectTeachers":   ("perfect", "none"),
        "sortedPerfectTeachers":     ("perfect", "true"),
    }
    rng = np.random.default_rng(0)
    acc = {}
    n_trials = 60
    for trial in range(n_trials):
        m0, lam0 = g.generate_school(rng)
        for na in g.NUM_ASSESSMENTS_ARRAY:
            est = g.assess(m0, na, rng); m = 12 - na
            for st, (mode, sort_by) in conds.items():
                ig, pre, post = run_condition(m0, lam0, est, N_TEACHERS, m, TARGET,
                                              mode, sort_by, rng)
                key = (st, na)
                d = acc.setdefault(key, dict(ig=0.0, sqred=0.0, mastery=0.0))
                d["ig"] += ig.sum()
                d["sqred"] += (pre - post).sum()
                # post is squared error (m_n - target)^2; mastery = belief within EPS.
                d["mastery"] += np.mean(post < EPS ** 2)
    rows = []
    for (st, na), d in acc.items():
        rows.append(dict(simType=st, numAssessments=na,
                         IG=d["ig"] / n_trials,
                         sqerr_reduction=d["sqred"] / n_trials,
                         mastery=d["mastery"] / n_trials))
    pd.DataFrame(rows).to_csv("sig_ig_mastery.csv", index=False)
    print("wrote sig_ig_mastery.csv")

    # ---------- 4. TaRL mechanism: assessment only matters if it regroups ----------
    # Maps to the Banerjee et al. (2016) Haryana contrast: business-as-usual (control),
    # assess-but-don't-regroup (CCE), assess + regroup by level (TaRL). All assessed
    # conditions use the same 3 assessments, so the only difference is the regrouping.
    tarl = {
        "Business as usual\n(control)":  ("naive", "none", 0),
        "Assess only\n(CCE)":            ("uncertain", "none", 3),
        "Assess + regroup\n(TaRL)":      ("uncertain", "est", 3),
    }
    rng = np.random.default_rng(0)
    acc = {k: dict(ig=0.0, sqred=0.0) for k in tarl}
    n_trials = 80
    for _ in range(n_trials):
        m0, lam0 = g.generate_school(rng)
        for label, (mode, sort_by, na) in tarl.items():
            est = g.assess(m0, na, rng); m = 12 - na
            ig, pre, post = run_condition(m0, lam0, est, N_TEACHERS, m, TARGET,
                                          mode, sort_by, rng)
            acc[label]["ig"] += ig.sum()
            acc[label]["sqred"] += (pre - post).mean()   # per-student learning
    pd.DataFrame([dict(condition=k, IG=v["ig"]/n_trials, learning=v["sqred"]/n_trials)
                  for k, v in acc.items()]).to_csv("sig_tarl.csv", index=False)
    print("wrote sig_tarl.csv")


if __name__ == "__main__":
    main()
