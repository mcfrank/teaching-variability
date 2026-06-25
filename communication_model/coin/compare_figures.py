"""Visual validation: cached WebPPL data vs the Python reimplementation.

Panel A: every parameter cell's mean IG, cached (x) vs Python (y), against y=x.
Panel B: reproduction of the paper's Figure 1 (mu=.6, 5 teachers) overlaying both.
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

KEYS = ["numTeachers", "numAssessments", "teacherMu", "exponent", "simType"]


def load(path):
    d = pd.read_csv(path)
    d["teacherMu"] = d["teacherMu"].round(6)
    d["exponent"] = d["exponent"].round(6)
    d["grouping"] = np.where(d.simType.str.contains("unsorted"), "random", "by ability")
    d["knowledge"] = np.where(d.simType.str.contains("Perfect"), "perfect", "uncertain")
    d.loc[d.simType.str.contains("Naive"), "knowledge"] = "naive"
    return d


cached = load("../../raw_data_041017_3Per11Nu_exp_large.csv")
mine = load("raw_data_python.csv")

fig, (axA, axB) = plt.subplots(1, 2, figsize=(13, 5.5))

# --- Panel A: all-cell agreement ---
mc = cached.groupby(KEYS).IG.mean().rename("cached")
mm = mine.groupby(KEYS).IG.mean().rename("mine")
j = pd.concat([mc, mm], axis=1).dropna().reset_index()
naive = j.simType == "unsortedNaiveTeachers"
axA.scatter(j.cached[~naive], j.mine[~naive], s=8, alpha=0.4,
            label="deterministic conditions", color="#268bd2")
axA.scatter(j.cached[naive], j.mine[naive], s=8, alpha=0.4,
            label="naive (stochastic)", color="#dc322f")
lim = [0, max(j.cached.max(), j.mine.max()) * 1.02]
axA.plot(lim, lim, "k--", lw=1, label="y = x")
axA.set(xlim=lim, ylim=lim, xlabel="Cached mean IG (WebPPL)",
        ylabel="Python mean IG", title="A. Per-cell mean IG agreement (8125 cells)")
r = np.corrcoef(j.cached, j.mine)[0, 1]
axA.text(0.05, 0.92, f"r = {r:.5f}", transform=axA.transAxes)
axA.legend(loc="lower right", fontsize=9)

# --- Panel B: Figure 1 reproduction (mu=.6, 5 teachers, exponent 1) ---
def fig1(d):
    s = d[(d.exponent == 1.0) & (d.teacherMu == 0.6) & (d.numTeachers == 5)]
    return s.groupby(["grouping", "knowledge", "numAssessments"]).IG.mean().reset_index()

styles = {"perfect": ":", "uncertain": "-", "naive": "--"}
colors = {"random": "#268bd2", "by ability": "#dc322f"}
for src, d, alpha, lw in [("cached", fig1(cached), 0.45, 4.0), ("python", fig1(mine), 1.0, 1.4)]:
    for (g, k), grp in d.groupby(["grouping", "knowledge"]):
        grp = grp.sort_values("numAssessments")
        axB.plot(grp.numAssessments, grp.IG, styles[k], color=colors[g],
                 alpha=alpha, lw=lw)
axB.set(xlabel="Number of Assessments", ylabel="Information Gain (nats)",
        title="B. Figure 1 reproduction (C=.6, 5 teachers)\nthick faded = cached, thin = python")
# legend proxies
from matplotlib.lines import Line2D
leg = [Line2D([0], [0], color=colors["random"], label="random"),
       Line2D([0], [0], color=colors["by ability"], label="by ability"),
       Line2D([0], [0], color="gray", ls=":", label="perfect"),
       Line2D([0], [0], color="gray", ls="-", label="uncertain"),
       Line2D([0], [0], color="gray", ls="--", label="naive")]
axB.legend(handles=leg, fontsize=8, ncol=2)

plt.tight_layout()
plt.savefig("validation_figures.png", dpi=130)
print("wrote validation_figures.png  | panel-A r =", round(r, 5))
