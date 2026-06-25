"""Confront the model's *uncertain teacher* with Djaker, Ganimian & Sabarwal (2024).

Bangladesh teacher-estimation data (data/djaker_data/, by request — git-ignored). For each
of 403 teachers (= classes) we have full class rosters of actual scores plus the teacher's
estimate of 3 students. We test four predictions of the uncertain-teacher mechanism:

  A1  slope of (estimate ~ actual) = the model's shrinkage weight w. In the model an
      estimate after k assessments has slope w = k/(k+1), so the observed slope says how
      many "assessments" of student-specific information a real teacher effectively has.
  A2  signal vs noise: a rational shrinker with weight w would show estimate spread
      = w * SD(actual) (it compresses toward the mean). Observed spread is far larger and
      uncorrelated with achievement -> "confidently wrong" noise, a departure from the
      rational teacher (the behavioral wedge behind why teachers under-assess).
  A3  tercile bias (overestimate low / underestimate high) = our Signature 1 / slide-8,
      compared to the model's class-mean shrinkage at the fitted w.
  A4  between-class variance (ICC) of actual level. Reported as a Bangladesh-specific
      observation; we do NOT change the model's between_class_sd default from it.

Writes tidy CSVs to data/djaker_data/ (git-ignored). Run from this directory:
    ../.venv/bin/python djaker_analysis.py
"""
import numpy as np
import pandas as pd

DJ = "../../../data/djaker_data"


def load():
    d = pd.read_stata(f"{DJ}/djakeretal2024_20260606.dta", convert_categoricals=False)
    # true class mean from the FULL roster (all students), per teacher x subject
    d["class_mean"] = d.groupby(["teacher_id", "subject"]).pct_correct_score.transform("mean")
    return d


def main():
    d = load()
    est = d[(d.selected_for_estimate == 1) & d.est_pct_correct_score.notna()].copy()
    est["bias"] = est.est_pct_correct_score - est.pct_correct_score

    # ---- dyads (scatter + tercile) ----
    est.rename(columns={"pct_correct_score": "actual", "est_pct_correct_score": "estimated",
                        "within_class_tercile": "tercile"})[
        ["teacher_id", "subject", "actual", "estimated", "tercile", "bias", "class_mean"]
    ].to_csv(f"{DJ}/djaker_dyads.csv", index=False)

    # ---- per-subject summary: A1 slope, A2 signal/noise, A4 ICC ----
    rows = []
    for subj, g in est.groupby("subject"):
        x, y = g.pct_correct_score.values, g.est_pct_correct_score.values
        w, b = np.polyfit(x, y, 1)
        r2 = np.corrcoef(x, y)[0, 1] ** 2
        sd_est, sd_act = y.std(ddof=1), x.std(ddof=1)
        rational_sd = abs(w) * sd_act                       # spread a rational shrinker shows
        noise_sd = np.sqrt(max(sd_est ** 2 - rational_sd ** 2, 0.0))
        # ICC of actual level across classes (full roster, this subject)
        full = d[d.subject == subj]
        cm = full.groupby("teacher_id").pct_correct_score.mean()
        btw = cm.var(ddof=1)
        wth = full.groupby("teacher_id").pct_correct_score.var(ddof=1).mean()
        rows.append(dict(
            subject=subj, n=len(g), slope_w=w, intercept=b, r2=r2,
            implied_k=w / (1 - w), mean_actual=x.mean(), mean_est=y.mean(),
            optimism=y.mean() - x.mean(), sd_actual=sd_act, sd_est=sd_est,
            sd_ratio=sd_est / sd_act, rational_sd=rational_sd, noise_sd=noise_sd,
            signal_frac=r2, between_sd=np.sqrt(btw), within_sd=np.sqrt(wth),
            icc=btw / (btw + wth),
            sigma_between_implied=(1 / np.sqrt(12)) * np.sqrt(btw / wth),  # on U[0,1] within-SD scale
        ))
    summary = pd.DataFrame(rows)
    summary.to_csv(f"{DJ}/djaker_summary.csv", index=False)

    # ---- tercile bias: data vs model class-mean shrinkage at fitted w ----
    wmap = summary.set_index("subject").slope_w.to_dict()
    est["model_est"] = wmap_apply(est, wmap)
    est["model_bias"] = est.model_est - est.pct_correct_score
    (est.groupby(["subject", "within_class_tercile"])
        .agg(data_bias=("bias", "mean"), model_bias=("model_bias", "mean"))
        .reset_index().rename(columns={"within_class_tercile": "tercile"})
        .to_csv(f"{DJ}/djaker_tercile.csv", index=False))

    print("wrote djaker_dyads.csv, djaker_summary.csv, djaker_tercile.csv")
    print(summary[["subject", "n", "slope_w", "r2", "implied_k", "optimism",
                   "sd_ratio", "noise_sd", "icc", "sigma_between_implied"]].round(3).to_string(index=False))


def wmap_apply(est, wmap):
    w = est.subject.map(wmap)
    return w * est.pct_correct_score + (1 - w) * est.class_mean


if __name__ == "__main__":
    main()
