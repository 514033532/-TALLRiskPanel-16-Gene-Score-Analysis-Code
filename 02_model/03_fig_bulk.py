#!/usr/bin/env python3
"""Bulk validation figures (scipilot workflow):
Fig3: (a) ROC (HGB CV OOF + linear engine, TARGET n=265)  (b) linear score vs MRD D29 scatter
      (c) event rate by score tertile
Fig4: Guangzhou n=13: (a) score vs D19 MRD scatter  (b) D19 MRD stripplot by median score split
Reads outputs written by 02_train_model.py (npz + model spec json)."""
import sys, json
sys.path.insert(0, "/home/zhh2/.claude/skills/scipilot-figure-skill/scripts")
from setup_style import setup_style
setup_style(journal="nature", lang="en")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, auc
from layout_tools import add_panel_labels, finalize_figure

BULK = "/home/zhh2/桌面/T-ALL20261108/03_队列验证"
FIG = f"{BULK}/figs"
import os
os.makedirs(FIG, exist_ok=True)
BLUE, ORANGE, GREY = "#0072B2", "#E69F00", "#999999"

res = np.load(f"{BULK}/train_results.npz", allow_pickle=True)
Y = res["Y"]; oof = res["oof"]; score = res["score"]; mrd = res["mrd"]
prob = res["prob"]; score_gz = res["score_gz"]; prob_gz = res["prob_gz"]
d19 = res["d19"]; d46 = res["d46"]; rows_gz = res["rows_gz"]
spec = json.load(open(f"{BULK}/tall_model_params.json"))

# ---- Fig 3 ----
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.5))

ax = axes[0]
for vals, lab, col in [(oof, "HGB 5-fold CV", BLUE), (score, "Linear engine", ORANGE)]:
    fpr, tpr, _ = roc_curve(Y, vals)
    ax.plot(fpr, tpr, lw=1.8, color=col, label=f"{lab} (AUC={auc(fpr,tpr):.3f})")
ax.plot([0,1],[0,1], ls="--", lw=1, color="0.6")
ax.set_xlabel("1 - specificity"); ax.set_ylabel("Sensitivity")
ax.set_xlim(-0.02, 1.02); ax.set_ylim(0, 1.02)
ax.legend(frameon=False, fontsize=7, loc="lower right")

ax = axes[1]
ax.scatter(score, mrd, s=14, alpha=0.6, color=BLUE, rasterized=True)
ax.set_xlabel("Linear risk score (z-panel)")
ax.set_ylabel("MRD day 29 (%)")
ax.set_yscale("symlog", linthresh=0.01)
from scipy.stats import spearmanr
r, p = spearmanr(mrd, score)
ax.text(0.03, 0.95, f"Spearman r={r:.2f}\np={p:.2e}", transform=ax.transAxes,
        va="top", fontsize=7.5)

ax = axes[2]
t = pd.qcut(pd.Series(score), 3, labels=["Low", "Mid", "High"])
ev = pd.DataFrame({"Y": Y, "tertile": t}).groupby("tertile")["Y"].agg(["mean", "count"])
ax.bar(np.arange(3), ev["mean"], color=[GREY, GREY, BLUE], width=0.6)
ax.set_xticks(np.arange(3)); ax.set_xticklabels(ev.index, fontsize=7.5)
ax.set_ylabel("MRD+ rate (day 29)")
ax.set_ylim(0, max(ev["mean"]) * 1.35)
for i, (m, n) in enumerate(zip(ev["mean"], ev["count"])):
    ax.text(i, m + 0.008, f"{m*100:.1f}%\n(n={n})", ha="center", fontsize=6.8)

finalize_figure(fig)
add_panel_labels(fig, style="nature")
fig.savefig(f"{FIG}/fig3_target_model.pdf", dpi=300)
fig.savefig(f"{FIG}/fig3_target_model.png", dpi=300)
print("fig3 saved")

# ---- Fig 4: Guangzhou ----
fig4, axes4 = plt.subplots(1, 2, figsize=(4.6, 2.5), gridspec_kw={"width_ratios": [1.2, 1]})
ax = axes4[0]
ax.scatter(score_gz, d19, s=30, color=BLUE, edgecolor="white", lw=0.8, rasterized=True)
r19, p19 = spearmanr(score_gz, d19, nan_policy="omit")
ax.text(0.03, 0.95, f"Spearman r={r19:.2f}\np={p19:.3f}", transform=ax.transAxes,
        va="top", fontsize=7.5)
ax.set_xlabel("Linear risk score (TARGET-calibrated)")
ax.set_ylabel("D19 MRD (%)")

ax = axes4[1]
hi = score_gz >= np.median(score_gz)
for grp, col, lab in [(False, GREY, "Low score"), (True, BLUE, "High score")]:
    v = d19[hi == grp]
    ax.scatter(np.full(len(v), 0 if not grp else 1) + np.random.uniform(-0.12, 0.12, len(v)),
               v, s=30, color=col, alpha=0.85, edgecolor="white", lw=0.8, zorder=3)
    ax.plot([0 if not grp else 1], [np.median(v)], marker="_", ms=22, mew=2.5, color="0.15")
from scipy.stats import mannwhitneyu
u, pu = mannwhitneyu(d19[hi], d19[~hi])
ax.text(0.5, 0.97, f"Mann-Whitney p={pu:.3f}", ha="center", transform=ax.transAxes, fontsize=7.5)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Low\nscore", "High\nscore"], fontsize=7.5)
ax.set_ylabel("D19 MRD (%)")

finalize_figure(fig4)
add_panel_labels(fig4, style="nature")
fig4.savefig(f"{FIG}/fig4_guangzhou_mrd.pdf", dpi=300)
fig4.savefig(f"{FIG}/fig4_guangzhou_mrd.png", dpi=300)
print("fig4 saved")
