"""Python reimplementation of the classroom-teaching simulation.

Faithful port of ``sims_admin/bayesianTeacher.js`` (originally WebPPL). The model
is fully closed-form: students hold Beta(alpha, beta) beliefs, the target concept
is a Beta, and "information gain" is the reduction in KL(target || student) after
the teacher shows ``h`` heads and ``t`` tails. The original WebPPL
``Infer(enumerate) + factor + MAP`` reduces to: pick the example split (h, t) that
maximizes the teacher's *believed* IG, then report the *actual* IG at that split.

See ``writeup/journal/supplemental.Rmd`` for the closed-form IG derivation, and
``sims_admin/node_modules/webppl-compute-digamma/src/library.wppl`` for the
original ``DKL`` definition this matches.

Outputs the same CSV schema as the cached data:
    trialNum, numTeachers, numAssessments, numExamples, teacherMu, exponent, simType, IG
"""

import numpy as np
from scipy.special import digamma, betaln

# ---------------------------------------------------------------------------
# Constants (match bayesianTeacher.js lines 1-8)
# ---------------------------------------------------------------------------
STUDENT_INITIAL_NU = 11          # alpha + beta for every student's true prior
NUM_QUESTIONS_PER_ASSESSMENT = 3
NUM_TIME_STEPS = 12
TEACHER_MUS = [0.5, 0.6, 0.7, 0.8, 0.9]
TEACHER_NU = 10
NUM_TEACHERS_ARRAY = [1, 2, 3, 5, 10]
NUM_ASSESSMENTS_ARRAY = list(range(0, 13))
EXPONENTS_ARRAY = [0.8, 0.9, 1.0, 1.1, 1.2]
NUM_STUDENTS = 100

SIM_TYPES = [
    "unsortedNaiveTeachers",
    "unsortedUncertainTeachers",
    "sortedUncertainTeachers",
    "unsortedPerfectTeachers",
    "sortedPerfectTeachers",
]

NAIVE_FORWARD_SAMPLES = 20       # getNaiveTeacherIG uses Infer({forward, samples:20})


# ---------------------------------------------------------------------------
# Closed-form KL divergence between two Beta distributions.
#
# dkl(a_prime, b_prime, a, b) == D_KL( Beta(a, b) || Beta(a_prime, b_prime) ).
# In our usage (a, b) is the TARGET concept and (a_prime, b_prime) is the STUDENT,
# so this is KL(target || student) -- matching the call convention in
# bayesianTeacher.js: DKL(studentAlpha, studentBeta, targetAlpha, targetBeta).
# Broadcasts: a_prime/b_prime may be arrays, a/b are scalars.
#
# NOTE: this is the CORRECT KL formula, which is what the cached data
# (raw_data_041017_3Per11Nu_exp_large.csv) was generated with. The vendored
# library.wppl `DKL` and the supplemental.Rmd derivation both carry a sign error
# in the final term -- coefficient (a - a' + b - b') instead of (a' - a + b' - b),
# which makes them negative and not a valid divergence. We use the correct sign.
# ---------------------------------------------------------------------------
def dkl(a_prime, b_prime, a, b):
    return (
        betaln(a_prime, b_prime) - betaln(a, b)
        + (a - a_prime) * digamma(a)
        + (b - b_prime) * digamma(b)
        + (a_prime - a + b_prime - b) * digamma(a + b)
    )


def _exp_transform(ig, exponent):
    """sign(IG) * |IG|^exponent  (bayesianTeacher.js line 144)."""
    return np.sign(ig) * np.power(np.abs(ig), exponent)


def _ig_per_split(student_a, student_b, target_a, target_b, num_examples, exponent):
    """IG (exponent-transformed, summed over students) for every split h in {0..E}.

    Returns a length-(E+1) array indexed by number of heads h shown (t = E - h).
    """
    h = np.arange(num_examples + 1)
    t = num_examples - h
    old = dkl(student_a[:, None], student_b[:, None], target_a, target_b)
    new = dkl(student_a[:, None] + h, student_b[:, None] + t, target_a, target_b)
    return _exp_transform(old - new, exponent).sum(axis=0)


# ---------------------------------------------------------------------------
# School / student generation  (generateStudentsArray, assess)
# ---------------------------------------------------------------------------
def generate_school(rng):
    """100 students with true priors. priorAlpha ~ Uniform{1..9}, priorBeta = 11 - alpha.

    Matches generateSequence(numStudents, 1, studentInitialNu - 1) ==
    uniformDraw(_.range(1, 10)) -> integers 1..9.
    """
    prior_alpha = rng.integers(1, STUDENT_INITIAL_NU - 1, size=NUM_STUDENTS).astype(float)
    prior_beta = STUDENT_INITIAL_NU - prior_alpha
    return prior_alpha, prior_beta


def assess(prior_alpha, prior_beta, num_assessments, rng):
    """Teacher's guessed beliefs after num_assessments rounds of 3 questions each.

    answers ~ Binomial(numQuestionsToAsk, studentMu); add-one smoothing.
    """
    num_questions = num_assessments * NUM_QUESTIONS_PER_ASSESSMENT
    student_mu = prior_alpha / (prior_alpha + prior_beta)
    answers = rng.binomial(num_questions, student_mu)
    guess_alpha = answers + 1.0
    guess_beta = num_questions - answers + 1.0
    return guess_alpha, guess_beta


# ---------------------------------------------------------------------------
# Classroom partitioning  (distributeStudents)
# ---------------------------------------------------------------------------
def distribute_indices(n_students, n_teachers):
    """Recursively split [0..n_students) into n_teachers contiguous chunks.

    Matches distributeStudents: ceil/floor sizing that yields e.g. [34,33,33] for 3.
    Operates on a contiguous index range so the caller can pre-sort students.
    """
    def split(start, length, n):
        if n < 2:
            return [(start, start + length)]
        if length % n == 0:
            size = length // n
        else:
            size = -(-length // n)  # ceil
        return [(start, start + size)] + split(start + size, length - size, n - 1)
    return split(0, n_students, n_teachers)


def _order(prior_alpha, prior_beta, guess_alpha, guess_beta, sort_by):
    """Return an index order: 'none', 'true' (sort by true mean), or 'guess'.

    sortOn is a stable ascending sort by Beta mean.
    """
    if sort_by == "none":
        return np.arange(len(prior_alpha))
    if sort_by == "true":
        key = prior_alpha / (prior_alpha + prior_beta)
    else:  # guess
        key = guess_alpha / (guess_alpha + guess_beta)
    return np.argsort(key, kind="stable")


def _admin_ig(prior_alpha, prior_beta, guess_alpha, guess_beta,
              n_teachers, target_a, target_b, num_examples, exponent,
              mode, sort_by, rng):
    """Total IG across a school for one condition.

    mode: 'uncertain' (believe=guess, actual=true), 'perfect' (believe=actual=true),
          'naive' (forward-sampled split from target, actual=true).
    sort_by: 'none' | 'true' | 'guess' -- ability grouping order.
    """
    order = _order(prior_alpha, prior_beta, guess_alpha, guess_beta, sort_by)
    pa, pb = prior_alpha[order], prior_beta[order]
    ga, gb = guess_alpha[order], guess_beta[order]

    target_mu = target_a / (target_a + target_b)
    total = 0.0
    for lo, hi in distribute_indices(len(pa), n_teachers):
        # Actual IG per split, computed from students' true priors (drives the report).
        actual_per_h = _ig_per_split(pa[lo:hi], pb[lo:hi],
                                     target_a, target_b, num_examples, exponent)
        if mode == "perfect":
            # Teacher knows priors: choose split maximizing true IG.
            total += float(actual_per_h[int(np.argmax(actual_per_h))])
        elif mode == "uncertain":
            # Teacher chooses split maximizing IG under guessed beliefs.
            believed_per_h = _ig_per_split(ga[lo:hi], gb[lo:hi],
                                           target_a, target_b, num_examples, exponent)
            total += float(actual_per_h[int(np.argmax(believed_per_h))])
        else:  # naive: forward-sample 20 splits ~ Binomial(E, target_mu); MAP = mode.
            samples = rng.binomial(num_examples, target_mu, size=NAIVE_FORWARD_SAMPLES)
            vals, counts = np.unique(samples, return_counts=True)
            modal = vals[counts == counts.max()]   # most-frequent split(s)
            # WebPPL's forward+MAP resolves frequency ties toward the higher-IG split
            # (its empirical distribution is keyed on the returned IG value).
            total += float(actual_per_h[modal].max())
    return total


# ---------------------------------------------------------------------------
# Top-level simulation
# ---------------------------------------------------------------------------
def run_trial(trial_num, rng,
              teacher_mus=TEACHER_MUS,
              num_teachers_array=NUM_TEACHERS_ARRAY,
              num_assessments_array=NUM_ASSESSMENTS_ARRAY,
              exponents_array=EXPONENTS_ARRAY):
    """Run one school across all parameter combinations; yield result rows (dicts)."""
    prior_alpha, prior_beta = generate_school(rng)

    for num_assessments in num_assessments_array:
        guess_alpha, guess_beta = assess(prior_alpha, prior_beta, num_assessments, rng)
        num_examples = NUM_TIME_STEPS - num_assessments

        for mu in teacher_mus:
            target_a = TEACHER_NU * mu
            target_b = TEACHER_NU - target_a

            for n_teachers in num_teachers_array:
                for exponent in exponents_array:
                    conds = {
                        "unsortedNaiveTeachers": ("naive", "none"),
                        "unsortedUncertainTeachers": ("uncertain", "none"),
                        "sortedUncertainTeachers": ("uncertain", "guess"),
                        "unsortedPerfectTeachers": ("perfect", "none"),
                        "sortedPerfectTeachers": ("perfect", "true"),
                    }
                    for sim_type, (mode, sort_by) in conds.items():
                        ig = _admin_ig(prior_alpha, prior_beta, guess_alpha, guess_beta,
                                       n_teachers, target_a, target_b, num_examples,
                                       exponent, mode, sort_by, rng)
                        yield {
                            "trialNum": float(trial_num),
                            "numTeachers": n_teachers,
                            "numAssessments": num_assessments,
                            "numExamples": num_examples,
                            "teacherMu": mu,
                            "exponent": exponent,
                            "simType": sim_type,
                            "IG": ig,
                        }


def run(num_trials=100, seed=0, **kwargs):
    """Run all trials, return a pandas DataFrame with the cached-CSV schema."""
    import pandas as pd
    rng = np.random.default_rng(seed)
    rows = []
    for trial in range(num_trials):
        rows.extend(run_trial(trial, rng, **kwargs))
    return pd.DataFrame(rows, columns=[
        "trialNum", "numTeachers", "numAssessments", "numExamples",
        "teacherMu", "exponent", "simType", "IG",
    ])


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Run the classroom teaching simulation.")
    p.add_argument("--trials", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=str, default="raw_data_python.csv")
    args = p.parse_args()

    df = run(num_trials=args.trials, seed=args.seed)
    df.to_csv(args.out, index=False)
    print(f"wrote {len(df)} rows to {args.out}")
