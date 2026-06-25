"""Gaussian analog of the classroom-teaching simulation.

A continuous-concept version of `teaching_model.py`. Instead of teaching the
weight of a biased coin (Beta-Bernoulli), the teacher teaches the value of a
continuous quantity mu* (Gaussian, known observation precision). Everything maps
one-to-one via Gaussian conjugacy:

    coin                          gaussian
    ----                          --------
    concept = coin weight         concept = mean mu*
    target  Beta(nu*mu, nu*(1-mu))target  N(m_T, 1/lam_T)
    student prior Beta(a, b)      student prior N(m0, 1/lam0)
    prior strength nu = a+b       prior precision lam0
    example = coin flip (0/1)     example = a value x in R (bounded |x| in [B_lo,B_hi])
    teacher picks h heads of m    teacher picks lecture mean xbar
    posterior Beta(a+h, b+t)      posterior  lam_n=lam0+m*tau, m_n=(lam0*m0+m*tau*xbar)/lam_n
    IG = KL(T||prior) - KL(T||post), summed over students   <- identical objective

Two simplifications vs the coin model: (1) KL between Gaussians is elementary
(no digamma / log-beta); (2) a whole lecture of m examples reduces to a single
sufficient statistic (the lecture mean xbar), and summed IG is quadratic in xbar,
so the optimal lecture has a closed form (clipped to the example bound).

Key analytic result (verified): the optimal lecture targets the class-average
prior, and the achievable IG = baseline - (heterogeneity penalty proportional to
the within-class variance of student prior means). This turns the paper's central
claim ("variance between students limits information gain") into an identity.

Output schema parallels the coin CSV:
    trialNum, numTeachers, numAssessments, numExamples, targetMean, simType, IG
"""

import numpy as np

# ---------------------------------------------------------------------------
# Constants (chosen to mirror the coin model's structure; tuned for dynamics)
# ---------------------------------------------------------------------------
NUM_STUDENTS = 100
NUM_TIME_STEPS = 12                       # examples + assessments, as in the coin model
NUM_QUESTIONS_PER_ASSESSMENT = 3
NUM_TEACHERS_ARRAY = [1, 2, 3, 5, 10]
NUM_ASSESSMENTS_ARRAY = list(range(0, 13))
TARGET_MEANS = [0.5, 0.6, 0.7, 0.8, 0.9]  # target location; student priors ~ U[0,1]
                                          # 0.5 = students straddle target (hard, like C=.5)
                                          # 0.9 = target in the tail (aligned, like C=.9)

# Student prior means drawn ~ U[PRIOR_MEAN_LO, PRIOR_MEAN_HI], then shifted by a
# school-level offset (see BETWEEN_CLASS_SD).
PRIOR_MEAN_LO, PRIOR_MEAN_HI = 0.0, 1.0
# Between-class variance in average level. Each school/class gets a mean offset
# ~ N(0, BETWEEN_CLASS_SD), so classes sit at different average levels (some ahead, some
# behind) -- as real classrooms do (e.g. Ganimian slides 5-6). The teacher's assessment
# prior stays at the GRAND population mean, so it is genuinely uncertain whether a given
# class is ahead or behind, and assessment is valuable even without ability grouping.
# 0.15 corresponds to an intraclass correlation of ~0.2 (a realistic value). Set to 0 to
# recover the old i.i.d.-classes model (assessment then only matters for sorting).
BETWEEN_CLASS_SD = 0.15
# Scaled to mirror the coin model: prior strength ~ target concentration, and each
# example adds a small fraction of the target precision (12 examples ~ 1x target
# precision, so the posterior reaches ~2x target concentration -- mild over-
# concentration, as in the coin model where prior 11, target 10, +1 per example).
LAMBDA0 = 55.0           # student prior precision (prior std ~ 0.135); fixed in main analysis
TAU = 2.0                # observation precision per example. Chosen so the per-example
                         # learning rate matches the coin model's "weak example" regime
                         # (prior strength ~11, +1 per flip): this puts the optimal-
                         # assessment peak at ~3, as in the coin game. See the sensitivity
                         # analysis in writeup/comparison/teaching_comparison.Rmd.
LAMBDA_T = 50.0          # target precision (target std ~ 0.14); plays the role of teacherNu
EXAMPLE_BOUNDS = (-1.0, 2.0)   # each example x is bounded; hence lecture mean xbar is too

# Assessment (teacher's estimate of each student's prior mean m0); mirrors assess().
ASSESS_PRIOR_MEAN = 0.5  # teacher's prior guess for a student = the population mean of m0
ASSESS_PRIOR_PREC = 12.0 # strength of that population prior. Set to the precision of the
                         # population of student levels (Var(U[0,1]) = 1/12 -> precision 12),
                         # i.e. proper empirical-Bayes shrinkage toward the class distribution.
                         # This makes the teacher's estimate COMPRESS toward the class mean
                         # (overestimate low students, underestimate high ones) and de-bias
                         # gradually as data accumulate -- slope of estimate-vs-true = k/(k+1)
                         # after k assessments (cf. Ganimian slide 8). A weak prior (->0)
                         # instead gives an essentially unbiased but noisy estimate.
ASSESS_QUERY_PREC = 4.0  # precision of each noisy query of a student's belief mean.
                         # Set so an assessment is about as informative about a student as
                         # the coin model's 3-Bernoulli-flip assessment: the teacher's
                         # R^2(estimate, true level) after k assessments tracks the coin
                         # (~0.50/0.67/0.75 for k=1,2,3, vs coin 0.46/0.63/0.72). A higher
                         # value makes one assessment near-diagnostic; see the assessment-
                         # precision sweep in writeup/comparison/teaching_comparison.Rmd.

SIM_TYPES = [
    "unsortedNaiveTeachers",
    "unsortedUncertainTeachers",
    "sortedUncertainTeachers",
    "unsortedPerfectTeachers",
    "sortedPerfectTeachers",
]


# ---------------------------------------------------------------------------
# KL divergence between two Gaussians (elementary closed form).
#   kl_gauss(mP, vP, mQ, vQ) == KL( N(mP, vP) || N(mQ, vQ) ).
# In our usage P is the TARGET and Q is the STUDENT, i.e. KL(target || student),
# matching the coin model's D_KL(B_T || B_S) convention.
# ---------------------------------------------------------------------------
def kl_gauss(mP, vP, mQ, vQ):
    return 0.5 * (np.log(vQ / vP) + (vP + (mP - mQ) ** 2) / vQ - 1.0)


# ---------------------------------------------------------------------------
# School / student generation and assessment.
# ---------------------------------------------------------------------------
def generate_school(rng, lambda0=LAMBDA0, lambda0_spread=0.0,
                    between_class_sd=BETWEEN_CLASS_SD):
    """100 students. Prior means ~ U[lo, hi] plus a school-level offset ~ N(0, between_class_sd),
    so different schools/classes sit at different average levels. Prior precision lam0
    (optionally varied).

    lambda0_spread > 0 enables the bonus analysis: each student's prior precision is
    drawn log-uniformly within a factor of `lambda0_spread` of `lambda0`, so some
    students are far more confident/stubborn than others.
    """
    offset = rng.normal(0.0, between_class_sd) if between_class_sd > 0 else 0.0
    m0 = np.clip(rng.uniform(PRIOR_MEAN_LO, PRIOR_MEAN_HI, size=NUM_STUDENTS) + offset,
                 0.0, 1.0)
    if lambda0_spread > 0:
        lo, hi = np.log(lambda0 / lambda0_spread), np.log(lambda0 * lambda0_spread)
        lam0 = np.exp(rng.uniform(lo, hi, size=NUM_STUDENTS))
    else:
        lam0 = np.full(NUM_STUDENTS, float(lambda0))
    return m0, lam0


def assess(m0, num_assessments, rng):
    """Teacher's estimate of each student's prior mean after num_assessments rounds.

    Each round = NUM_QUESTIONS_PER_ASSESSMENT noisy queries of the student's belief
    mean (u ~ N(m0, 1/ASSESS_QUERY_PREC)); the teacher does a conjugate Gaussian
    update. With 0 assessments the estimate is the uninformative ASSESS_PRIOR_MEAN
    (analogous to the coin model's Beta(1,1) guess of mean .5).
    """
    q = num_assessments * NUM_QUESTIONS_PER_ASSESSMENT
    if q == 0:
        return np.full(NUM_STUDENTS, ASSESS_PRIOR_MEAN)
    noise = rng.normal(0.0, 1.0 / np.sqrt(ASSESS_QUERY_PREC), size=(NUM_STUDENTS, q))
    sums = (m0[:, None] + noise).sum(axis=1)
    post_prec = ASSESS_PRIOR_PREC + q * ASSESS_QUERY_PREC
    return (ASSESS_PRIOR_PREC * ASSESS_PRIOR_MEAN + ASSESS_QUERY_PREC * sums) / post_prec


# ---------------------------------------------------------------------------
# Classroom partitioning (identical recursive split as the coin model).
# ---------------------------------------------------------------------------
def distribute_indices(n_students, n_teachers):
    def split(start, length, n):
        if n < 2:
            return [(start, start + length)]
        size = length // n if length % n == 0 else -(-length // n)
        return [(start, start + size)] + split(start + size, length - size, n - 1)
    return split(0, n_students, n_teachers)


# ---------------------------------------------------------------------------
# Optimal lecture and information gain.
# ---------------------------------------------------------------------------
def optimal_xbar(believed_m0, lam0, m, target_mean, tau, bounds):
    """Closed-form lecture mean maximizing summed IG over a class, clipped to bounds.

    First-order condition reduces to sum_j (m_T - m_n_j) = 0, i.e. drive the class's
    *mean* posterior to the target. With heterogeneous lam0 this is a weighted form;
    the per-student KL weight and update slope cancel, leaving:

        xbar* = ( n*m_T - sum_j lam0_j*m0_j/lam_n_j ) / ( m*tau * sum_j 1/lam_n_j )
    """
    if m == 0:
        return 0.0  # no examples shown; xbar irrelevant (posterior == prior)
    lam_n = lam0 + m * tau
    num = len(believed_m0) * target_mean - np.sum(lam0 * believed_m0 / lam_n)
    den = m * tau * np.sum(1.0 / lam_n)
    xbar = num / den
    return float(np.clip(xbar, bounds[0], bounds[1]))


def summed_ig(true_m0, true_lam0, xbar, m, target_mean, lam_T, tau):
    """Actual summed information gain over a class, given the chosen lecture xbar.

    IG = sum_j [ KL(target || prior_j) - KL(target || posterior_j) ], real nats.
    """
    vT = 1.0 / lam_T
    old = kl_gauss(target_mean, vT, true_m0, 1.0 / true_lam0)
    if m == 0:
        return 0.0  # posterior == prior -> IG == 0
    lam_n = true_lam0 + m * tau
    m_n = (true_lam0 * true_m0 + m * tau * xbar) / lam_n
    new = kl_gauss(target_mean, vT, m_n, 1.0 / lam_n)
    return float(np.sum(old - new))


def _admin_ig(true_m0, true_lam0, est_m0, n_teachers, target_mean, m,
              lam_T, tau, bounds, mode, sort_by, rng):
    """Total IG across a school for one condition.

    mode: 'perfect' (teacher uses true m0), 'uncertain' (uses assessed estimate),
          'naive' (honest target-centred examples, ignores student priors).
    sort_by: 'none' | 'true' | 'est' -- ability grouping order (by true or estimated m0).
    """
    if sort_by == "true":
        order = np.argsort(true_m0, kind="stable")
    elif sort_by == "est":
        order = np.argsort(est_m0, kind="stable")
    else:
        order = np.arange(len(true_m0))
    tm, tl, em = true_m0[order], true_lam0[order], est_m0[order]

    total = 0.0
    for lo, hi in distribute_indices(len(tm), n_teachers):
        if mode == "naive":
            # Honest examples ~ N(target, 1/tau); lecture mean is their (bounded) average.
            if m == 0:
                xbar = 0.0
            else:
                draws = rng.normal(target_mean, 1.0 / np.sqrt(tau), size=m)
                xbar = float(np.clip(draws.mean(), bounds[0], bounds[1]))
        elif mode == "perfect":
            xbar = optimal_xbar(tm[lo:hi], tl[lo:hi], m, target_mean, tau, bounds)
        else:  # uncertain: choose lecture using the assessed estimate of priors
            xbar = optimal_xbar(em[lo:hi], tl[lo:hi], m, target_mean, tau, bounds)
        total += summed_ig(tm[lo:hi], tl[lo:hi], xbar, m, target_mean, lam_T, tau)
    return total


# ---------------------------------------------------------------------------
# Top-level simulation.
# ---------------------------------------------------------------------------
def run_trial(trial_num, rng, lambda0=LAMBDA0, lambda0_spread=0.0,
              between_class_sd=BETWEEN_CLASS_SD,
              target_means=TARGET_MEANS, num_teachers_array=NUM_TEACHERS_ARRAY,
              num_assessments_array=NUM_ASSESSMENTS_ARRAY,
              lam_T=LAMBDA_T, tau=TAU, bounds=EXAMPLE_BOUNDS):
    m0, lam0 = generate_school(rng, lambda0=lambda0, lambda0_spread=lambda0_spread,
                               between_class_sd=between_class_sd)

    for num_assessments in num_assessments_array:
        est_m0 = assess(m0, num_assessments, rng)
        m = NUM_TIME_STEPS - num_assessments
        for target in target_means:
            for n_teachers in num_teachers_array:
                conds = {
                    "unsortedNaiveTeachers": ("naive", "none"),
                    "unsortedUncertainTeachers": ("uncertain", "none"),
                    "sortedUncertainTeachers": ("uncertain", "est"),
                    "unsortedPerfectTeachers": ("perfect", "none"),
                    "sortedPerfectTeachers": ("perfect", "true"),
                }
                for sim_type, (mode, sort_by) in conds.items():
                    ig = _admin_ig(m0, lam0, est_m0, n_teachers, target, m,
                                   lam_T, tau, bounds, mode, sort_by, rng)
                    yield {
                        "trialNum": float(trial_num),
                        "numTeachers": n_teachers,
                        "numAssessments": num_assessments,
                        "numExamples": m,
                        "targetMean": target,
                        "simType": sim_type,
                        "IG": ig,
                    }


def run(num_trials=100, seed=0, **kwargs):
    import pandas as pd
    rng = np.random.default_rng(seed)
    rows = []
    for trial in range(num_trials):
        rows.extend(run_trial(trial, rng, **kwargs))
    return pd.DataFrame(rows, columns=[
        "trialNum", "numTeachers", "numAssessments", "numExamples",
        "targetMean", "simType", "IG",
    ])


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Run the Gaussian classroom teaching simulation.")
    p.add_argument("--trials", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, default="gaussian_data.csv")
    p.add_argument("--lambda0", type=float, default=LAMBDA0)
    p.add_argument("--lambda0-spread", type=float, default=0.0,
                   help="factor for log-uniform prior-precision heterogeneity (bonus analysis)")
    p.add_argument("--query-prec", type=float, default=ASSESS_QUERY_PREC,
                   help="precision of each assessment query (higher = more informative)")
    p.add_argument("--between-class-sd", type=float, default=BETWEEN_CLASS_SD,
                   help="SD of the school-level mean offset (between-class variance in level)")
    args = p.parse_args()
    ASSESS_QUERY_PREC = args.query_prec   # module global read by assess()
    df = run(num_trials=args.trials, seed=args.seed,
             lambda0=args.lambda0, lambda0_spread=args.lambda0_spread,
             between_class_sd=args.between_class_sd)
    df.to_csv(args.out, index=False)
    print(f"wrote {len(df)} rows to {args.out}")
