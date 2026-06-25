"""Validate the Python reimplementation against the cached WebPPL data.

The cached CSV cannot be reproduced bit-for-bit (student priors and assessment
draws are random with no saved seed), so we validate that the mean IG in every
parameter cell agrees within Monte-Carlo error over 100 trials.
"""

import sys
import numpy as np
import pandas as pd

CACHED = "../../raw_data_041017_3Per11Nu_exp_large.csv"
KEYS = ["numTeachers", "numAssessments", "teacherMu", "exponent", "simType"]


def load(path):
    df = pd.read_csv(path)
    df["teacherMu"] = df["teacherMu"].round(6)
    df["exponent"] = df["exponent"].round(6)
    return df


def summarize(df):
    g = df.groupby(KEYS)["IG"]
    return g.agg(mean="mean", sd="std", n="count")


def main(mine_path):
    cached = summarize(load(CACHED))
    mine = summarize(load(mine_path))
    j = cached.join(mine, lsuffix="_cached", rsuffix="_mine", how="inner")

    # Standard error of the difference of two means (independent samples).
    se = np.sqrt(j.sd_cached**2 / j.n_cached + j.sd_mine**2 / j.n_mine)
    se = se.replace(0, np.nan)
    j["abs_diff"] = (j.mean_cached - j.mean_mine).abs()
    j["z"] = j.abs_diff / se
    # Relative difference for context (guard tiny denominators).
    denom = j.mean_cached.abs().clip(lower=1e-6)
    j["rel_diff"] = j.abs_diff / denom

    print(f"cells compared: {len(j)}")
    print(f"mean |z| ........ {j.z.mean():.3f}")
    print(f"median |z| ...... {j.z.median():.3f}")
    print(f"95th pct |z| .... {j.z.quantile(0.95):.3f}")
    print(f"max |z| ......... {j.z.max():.3f}")
    print(f"mean rel_diff ... {j.rel_diff.mean()*100:.2f}%")
    print(f"max rel_diff .... {j.rel_diff.max()*100:.2f}%")

    print("\n--- worst 10 cells by |z| ---")
    worst = j.sort_values("z", ascending=False).head(10)
    print(worst[["mean_cached", "mean_mine", "abs_diff", "z", "rel_diff"]].to_string())

    # By condition: where do discrepancies concentrate?
    print("\n--- mean |z| and mean rel_diff by simType ---")
    by_type = j.reset_index().groupby("simType").agg(
        mean_abs_z=("z", "mean"), mean_rel=("rel_diff", "mean"))
    by_type["mean_rel"] *= 100
    print(by_type.to_string())


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "raw_data_python.csv")
