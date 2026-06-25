# Python reimplementation of the classroom-teaching simulation

This directory contains a from-scratch Python port of the WebPPL simulation in
`../bayesianTeacher.js`, which generated the cached data used by the paper
(`../../writeup/journal/teaching_admin.Rmd`). The original WebPPL toolchain is
unmaintained and no longer installed (only two helper packages survive under
`../node_modules/`; the `webppl` core binary is a dangling symlink). This port
removes that dependency entirely.

## Why a reimplementation rather than reviving WebPPL

The model is fully closed-form. Despite using WebPPL's `Infer`/`factor`/`MAP`,
the computation reduces to: the teacher picks the example split (h heads, t tails)
that maximizes information gain, then we report the realized gain. Information
gain is the reduction in KL divergence between two Beta distributions, which needs
only the digamma function and the log-beta function (`scipy.special.digamma`,
`scipy.special.betaln`). The custom `webppl-compute-digamma` C-port is unnecessary.

## Layout

The two models are kept in separate subdirectories that share one virtualenv
(`.venv/`) and `requirements.txt` at this level:

```
sims_admin/python/
  .venv/  requirements.txt  README.md      # shared environment
  coin/        OLD model — Python reproduction of the published coin sims
  gaussian/    NEW model — the Gaussian continuous-concept extension + analyses
```

Run a script from inside its subdirectory so it finds the shared venv and writes its
CSVs locally, e.g. `cd gaussian && ../.venv/bin/python teaching_model_gaussian.py`.

## Files

### `coin/` — reproduction of the published simulations
- `teaching_model.py` — the model + a CLI runner. `cd coin && ../.venv/bin/python teaching_model.py --trials 100 --out raw_data_python.csv`
- `validate.py` — compares per-cell mean IG against the cached CSV (`../.venv/bin/python validate.py raw_data_python.csv`)
- `compare_figures.py` — visual validation: per-cell agreement scatter + Figure 1 reproduction (`validation_figures.png`)

### `gaussian/` — continuous-concept extension
- `teaching_model_gaussian.py` — a continuous-concept analog of the coin game: the teacher
  teaches the value of a quantity μ* to a heterogeneous Gaussian-conjugate classroom, with
  **bounded** examples, a distributional target N(m_T, 1/λ_T), and the *same* summed-KL
  information-gain objective. KL between Gaussians is elementary (no digamma), and a whole
  lecture collapses to one sufficient statistic (the lecture mean x̄), so the optimal lecture
  is closed-form. `python teaching_model_gaussian.py --trials 100 --out gaussian_data.csv`
  (~12 s). Use `--lambda0-spread F` to make student prior precision (confidence)
  heterogeneous, and `--query-prec P` to set how informative one assessment is (default
  4.0, calibrated so an assessment is about as informative as the coin model's 3 flips —
  R²(estimate, true level) ≈ 0.50/0.67/0.75 over assessments 1–3, vs coin 0.46/0.63/0.72).
- `bonus_lambda_analysis.py` — the prior-precision (confidence/stubbornness) bonus analysis;
  emits `bonus_perstudent.csv` and `bonus_grouping.csv`.
- `sensitivity.py` — calibration sweeps showing the optimal-assessment peak is set jointly
  by example strength τ and assessment precision; emits `sensitivity_tau.csv` and
  `sensitivity_assessprec.csv`.
- `ddk_analysis.py` — confronts the model with the Duflo-Dupas-Kremer (2011) Kenya tracking
  RCT: replicates the tracking effect (~0.14 SD), tests whether within-class *variance*
  (not just peer mean) predicts learning, and computes the model's predicted learning per
  actual section. Reads `../../../data/ddk_data/student_test_data.dta` (git-ignored;
  see that folder's README) and writes tidy `ddk_*.csv` there. Needs `statsmodels`.
- `djaker_analysis.py` — confronts the model's *uncertain teacher* with Djaker, Ganimian &
  Sabarwal (2024) Bangladesh teacher-estimation data: estimate~actual slope = the model's
  shrinkage weight (teachers ≈ 0.05–0.1 effective assessments), tercile compression
  (Signature 1), the signal-vs-noise / overconfidence wedge, and the ICC. Reads
  `../../../data/djaker_data/*.dta` (git-ignored) and writes tidy `djaker_*.csv` there.
- `empirical_signatures.py` — model fingerprints for grounding in education data (cf. the
  Ganimian / Jacobs Foundation 2026 deck): teacher-estimate compression toward the mean
  (slides 7–8), the value of diagnostic information by student level (slides 8, 14), and a
  test-score-like **mastery** metric shown to agree with information gain (Reviewer #1).
  Emits `sig_est_actual.csv`, `sig_assess_value.csv`, `sig_ig_mastery.csv`. Figures are
  formatted so real data can be overlaid in a future data-grounded version.
- Two companion notebooks live in `../../comparison/` (separate from the paper draft):
  - `teaching_comparison.Rmd` — the coin-vs-Gaussian model comparison (reads the canonical cached
    coin CSV, `gaussian_data.csv`, the two bonus CSVs, and the two `sensitivity_*.csv` sweeps).
  - `teaching_empirical.Rmd` — links the model to classroom data and the mastery metric (reads the
    three `sig_*.csv` files from `empirical_signatures.py`).
  - `teaching_dupas.Rmd` — confronts the model with the DDK (2011) Kenya tracking experiment
    (reads the `ddk_*.csv` files from `ddk_analysis.py`). Requires the gated DDK data first
    (see `../../data/ddk_data/README.md`).
  - `teaching_djaker.Rmd` — confronts the model with the Djaker et al. (2024) teacher-estimation
    data (reads the `djaker_*.csv` files from `djaker_analysis.py`). Requires the by-request
    Djaker data first (see `../../data/djaker_data/README.md`).

To regenerate everything for the report:
```bash
cd gaussian && ../.venv/bin/python teaching_model_gaussian.py --trials 100 --out gaussian_data.csv
../.venv/bin/python bonus_lambda_analysis.py
../.venv/bin/python empirical_signatures.py
../.venv/bin/python sensitivity.py
# then render the ../../comparison/*.Rmd notebooks in R
```

## Setup & run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cd coin && ../.venv/bin/python teaching_model.py --trials 100 --seed 0 --out raw_data_python.csv  # ~2.5 min
../.venv/bin/python validate.py raw_data_python.csv
../.venv/bin/python compare_figures.py
```

Output CSV schema matches the cached file exactly:
`trialNum, numTeachers, numAssessments, numExamples, teacherMu, exponent, simType, IG`.

## Reproduction fidelity

The cached CSV cannot be reproduced bit-for-bit: student priors and assessment
samples are random draws with no saved RNG seed. We validate instead that the
**mean IG in every parameter cell agrees within Monte-Carlo error** over 100 trials.

Results (8125 cells, this port vs cached):

- Per-cell mean IG correlation: **r = 0.9997** (see `validation_figures.png`).
- The four deterministic conditions (`*Perfect*`, `*Uncertain*`): mean |z| ≈ 0.67,
  ~1% relative error — i.e. indistinguishable from sampling noise.
- `unsortedNaiveTeachers`: ~4.5% residual. This is the only genuinely stochastic
  condition — the original "naive" teacher draws 20 forward samples and takes the
  MAP (mode) split. We replicate that (mode of 20 `Binomial(E, target)` draws, ties
  broken toward the higher-IG split, matching WebPPL's empirical-distribution MAP),
  but with a different RNG the exact value can't be recovered. It affects only the
  single "naive" line in Figure 1.

## ⚠️ Sign error found in the KL derivation (does NOT affect any result)

While porting, we found that the vendored `library.wppl` `DKL` function and the
typeset derivation in `../../writeup/journal/supplemental.Rmd` both carry a **sign
error in the final ψ(α+β) term**: they write the coefficient as
`(α_T − α_S + β_T − β_S)` where the correct KL divergence requires
`(α_S − α_T + β_S − β_T)` (i.e. the term should be negated). The buggy version is
not a valid divergence (it can be negative) and inflates IG by roughly 78×.

The cached simulation data matches the **correct** formula — verified against
numerical integration of the Beta densities, and by reproducing cached cell means
to within Monte-Carlo error (e.g. unsortedPerfect, μ=.5, 5 teachers, 0 assessments:
cached 70.17 vs this port 70.43; the buggy formula gives ~5475). So every figure in
the paper used the correct math; only the *typeset derivation and the vendored
`.wppl` source* are wrong. Fixing those two for consistency is recommended but
optional, and changes no results. `teaching_model.py:dkl` uses the correct sign and
documents this.
