"""Confront the teaching model with the Duflo-Dupas-Kremer (2011) Kenya tracking RCT.

DDK randomized 121 schools: each split grade 1 into two sections; in tracked schools
students were assigned by baseline score (low within-section variance), in non-tracked
schools randomly (high within-section variance). We test the model's core prediction:
learning falls with within-class variance of student levels.

Reads data/ddk_data/student_test_data.dta (git-ignored; see that folder's
README). Writes tidy CSVs next to it for the teaching_dupas.Rmd notebook:
  ddk_student.csv    student-level analysis sample
  ddk_section.csv    one row per section (stream): within-section baseline SD, mean endline
  ddk_quartile.csv   tracking effect on endline by baseline quartile
  ddk_results.csv    key regression coefficients (clustered SEs)
  ddk_model_section.csv  model-predicted learning per actual section (for the shape overlay)
"""
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

DDK = "../../../data/ddk_data"


def load():
    d = pd.read_stata(f"{DDK}/student_test_data.dta", convert_categoricals=False)
    d = d[d.attrition == 0].copy()                                  # endline test-takers
    d = d.dropna(subset=["totalscore", "std_mark", "SDstream_std_mark",
                         "MEANstream_std_mark", "tracking", "sbm", "schoolid"])
    # standardize endline by the comparison (non-tracking) group, DDK-style
    comp = d.loc[d.tracking == 0, "totalscore"]
    d["endline_z"] = (d.totalscore - comp.mean()) / comp.std()
    # recover the section (stream) from school + its baseline stream stats
    d["section"] = (d.schoolid.astype("Int64").astype(str) + "_" +
                    d.MEANstream_std_mark.round(5).astype(str))
    d["base_q"] = pd.qcut(d.std_mark, 4, labels=["Q1 (low)", "Q2", "Q3", "Q4 (high)"])
    return d


def regressions(d):
    rows = []
    def add(name, fit, term):
        rows.append(dict(model=name, term=term, coef=fit.params[term],
                         se=fit.bse[term], p=fit.pvalues[term]))
    cl = dict(cov_type="cluster", cov_kwds={"groups": d.schoolid})
    # (1) DDK replication: tracking effect on endline, controlling own baseline + SBM
    add("ITT (tracking)", smf.ols("endline_z ~ tracking + std_mark + sbm", d).fit(**cl), "tracking")
    # (2) variance channel: within-section baseline SD, holding own baseline AND peer mean
    m2 = smf.ols("endline_z ~ SDstream_std_mark + std_mark + MEANstream_std_mark + sbm", d).fit(**cl)
    add("variance channel", m2, "SDstream_std_mark")
    add("peer-mean channel", m2, "MEANstream_std_mark")
    return pd.DataFrame(rows)


def quartile_effects(d):
    rows = []
    for q, g in d.groupby("base_q", observed=True):
        f = smf.ols("endline_z ~ tracking + sbm", g).fit(
            cov_type="cluster", cov_kwds={"groups": g.schoolid})
        rows.append(dict(base_q=q, effect=f.params["tracking"], se=f.bse["tracking"]))
    return pd.DataFrame(rows)


def section_table(d):
    sec = d.groupby("section").agg(
        endline_z=("endline_z", "mean"), sd_base=("SDstream_std_mark", "first"),
        mean_base=("MEANstream_std_mark", "first"), tracking=("tracking", "first"),
        n=("endline_z", "size")).reset_index()
    return sec[sec.n >= 5]


def model_per_section(d, lam0=4.0, tau=0.5, m=8, muT=1.0, bnd=(-3, 3)):
    """Gaussian model's predicted learning for each ACTUAL section composition, under two
    teacher-knowledge assumptions, to show how much the assumption matters.

    Outcome = the section's mean post-teaching belief level m_n (a test-score analog,
    directly comparable to DDK's endline). Illustrative standardized-scale params.

    - 'perfect'   : the teacher knows the section's true mean and re-centers the lecture to
                    it. Every class is driven to the same target level, so class-level
                    differences are ERASED (no class-mean persistence) -- contradicting the
                    data, where a section's baseline level strongly predicts its endline.
    - 'uncertain' : with between-class variance, a teacher who knows only the grand
                    population mean does NOT know whether this section is ahead or behind,
                    so it aims the lecture at the grand mean and only partially re-targets.
                    The class *mean* therefore PERSISTS to endline -- restoring the
                    dominant signal in the data (see teaching_comparison.Rmd).
    """
    lam_n = lam0 + m * tau
    k = m * tau / lam_n
    grand = d.std_mark.mean()
    rows = []
    for section, g in d.groupby("section"):
        lv = g.std_mark.values
        if len(lv) < 5:
            continue
        xb_p = np.clip((muT - (lam0 / lam_n) * lv.mean()) / k, *bnd)   # re-centered
        xb_u = np.clip((muT - (lam0 / lam_n) * grand) / k, *bnd)        # aimed at grand mean
        rows.append(dict(section=section, sd_base=g.SDstream_std_mark.iloc[0],
                         mean_base=g.MEANstream_std_mark.iloc[0], tracking=g.tracking.iloc[0],
                         endl_perfect=np.mean((lam0 * lv + m * tau * xb_p) / lam_n),
                         endl_uncertain=np.mean((lam0 * lv + m * tau * xb_u) / lam_n)))
    return pd.DataFrame(rows)


def main():
    d = load()
    print(f"sample: {len(d)} students, {d.schoolid.nunique()} schools, {d.section.nunique()} sections")
    print("within-section baseline SD by tracking:")
    print(d.groupby("tracking").SDstream_std_mark.mean().round(3).to_dict())

    keep = ["pupilid", "schoolid", "section", "tracking", "sbm", "girl", "endline_z",
            "std_mark", "SDstream_std_mark", "MEANstream_std_mark", "base_q", "lowstream"]
    d[keep].to_csv(f"{DDK}/ddk_student.csv", index=False)
    section_table(d).to_csv(f"{DDK}/ddk_section.csv", index=False)
    quartile_effects(d).to_csv(f"{DDK}/ddk_quartile.csv", index=False)
    res = regressions(d); res.to_csv(f"{DDK}/ddk_results.csv", index=False)
    model_per_section(d).to_csv(f"{DDK}/ddk_model_section.csv", index=False)
    print("\nkey results:"); print(res.round(3).to_string(index=False))
    print("\nwrote ddk_student.csv, ddk_section.csv, ddk_quartile.csv, ddk_results.csv, ddk_model_section.csv")


if __name__ == "__main__":
    main()
