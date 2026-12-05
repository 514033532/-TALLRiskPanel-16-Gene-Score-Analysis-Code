#!/usr/bin/env python3
"""Fig5: independent single-cell validation of the T-ALL panel (GSE248287 + GSE132509).
a) patient Dx panel score by outcome Group, site-coded (BM circle / PB triangle)
b) site effect: BM vs PB patient-level panel score (the honest confound finding)
c) Dx -> Remission paired panel score (malignant cells)
d) specificity: malignant Dx vs normal-donor T vs healthy BM T+NK
"""
import sys
sys.path.insert(0, "/home/zhh2/.claude/skills/scipilot-figure-skill/scripts")
from setup_style import setup_style
setup_style(journal="nature", lang="en")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu, wilcoxon
from layout_tools import add_panel_labels, finalize_figure

D = "/home/zhh2/桌面/T-ALL20261108/02_单细胞挖掘"
FIG = f"{D}/gse248287/figs"
import os
os.makedirs(FIG, exist_ok=True)
BLUE, ORANGE, GREY, GREEN = "#0072B2", "#E69F00", "#999999", "#009E73"

agg = pd.read_csv(f"{D}/gse248287/gse248287_patient_agg.csv", index_col=0)
scores = pd.read_csv(f"{D}/gse248287/gse248287_cell_scores.csv.gz", compression="gzip", index_col=0)

fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6))

# (a) Group comparison, site-coded
ax = axes[0, 0]
g1 = agg[agg["group"] == 1]; g2 = agg[agg["group"] == 2]
for x, grp, lab in [(0, g1, "Group 1\nfavorable"), (1, g2, "Group 2\nadverse")]:
    bm = grp[grp["site"] == "BM"]; pb = grp[grp["site"] == "PB"]
    for sub, mk in [(bm, "o"), (pb, "^")]:
        ax.scatter(np.full(len(sub), x) + np.random.uniform(-0.09, 0.09, len(sub)), sub["panel_mean"],
                   s=52, marker=mk, facecolor=GREY if x == 0 else BLUE, alpha=0.9,
                   edgecolor="white", lw=0.8, zorder=3)
    ax.plot([x], [grp["panel_mean"].median()], marker="_", ms=26, mew=3, color="0.15")
u, p = mannwhitneyu(g2["panel_mean"], g1["panel_mean"])
ax.text(0.5, 0.97, f"MW p={p:.3f} (site-confounded)", ha="center", transform=ax.transAxes, fontsize=7.5)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Group 1\nfavorable (n=10)", "Group 2\nadverse (n=5)"], fontsize=7)
ax.set_ylabel("Patient-level panel score")
import matplotlib.lines as mlines
ax.legend(handles=[mlines.Line2D([], [], marker="o", ls="", color=GREY, label="BM sample"),
                   mlines.Line2D([], [], marker="^", ls="", color=GREY, label="PB sample")],
          frameon=False, fontsize=6.5, loc="lower right", handletextpad=0.1)

# (b) site effect
ax = axes[0, 1]
sbm = agg[agg["site"] == "BM"]["panel_mean"]; spb = agg[agg["site"] == "PB"]["panel_mean"]
u2, p2 = mannwhitneyu(sbm, spb)
for x, v, col, lab in [(0, sbm, BLUE, "BM"), (1, spb, ORANGE, "PB")]:
    ax.scatter(np.full(len(v), x) + np.random.uniform(-0.1, 0.1, len(v)), v,
               s=52, color=col, alpha=0.9, edgecolor="white", lw=0.8, zorder=3)
    ax.plot([x], [v.median()], marker="_", ms=26, mew=3, color="0.15")
ax.text(0.5, 0.97, f"MW p={p2:.3f}", ha="center", transform=ax.transAxes, fontsize=7.5)
ax.set_xticks([0, 1]); ax.set_xticklabels([f"BM (n={len(sbm)})", f"PB (n={len(spb)})"], fontsize=7.5)
ax.set_ylabel("Patient-level panel score")
ax.text(0.5, 0.06, "sampling-site effect -> argues for\nper-reference-cohort standardization",
        ha="center", fontsize=6.5, color="0.35", transform=ax.transAxes)

# (c) Dx -> Remission
ax = axes[1, 0]
cell = scores
mal = cell["Celltypes_initial"] == "Malignant"
dx = cell[mal & (cell["Timepoint"] == "Dx")].copy(); dx["pat"] = dx["orig.ident"].str.replace("_Dx", "")
rem = cell[mal & (cell["Timepoint"] == "Remission")].copy()
rem["pat"] = rem["orig.ident"].str.replace(r"PedTALL_P(\d+)_.*", r"PedTALL_P\1", regex=True)
dxm = dx.groupby("pat")["panel_score"].mean(); remm = rem.groupby("pat")["panel_score"].mean()
common = dxm.index.intersection(remm.index)
paired = pd.DataFrame({"Dx": dxm[common], "Rem": remm[common]})
w, pw = wilcoxon(paired["Dx"], paired["Rem"])
for i, (p_, row) in enumerate(paired.iterrows()):
    ax.plot([0, 1], [row["Dx"], row["Rem"]], color="0.75", lw=1.2, zorder=2)
    ax.scatter([0], [row["Dx"]], s=34, color=BLUE, zorder=3)
    ax.scatter([1], [row["Rem"]], s=34, color=GREEN, zorder=3)
ax.plot([0], [paired["Dx"].median()], marker="_", ms=26, mew=3, color="0.15")
ax.plot([1], [paired["Rem"].median()], marker="_", ms=26, mew=3, color="0.15")
ax.set_xticks([0, 1]); ax.set_xticklabels(["Dx", "Remission"], fontsize=7.5)
ax.set_ylabel("Panel score (malignant cells)")
ax.text(0.5, 0.97, f"paired Wilcoxon p={pw:.3f} (n={len(paired)})", ha="center",
        transform=ax.transAxes, fontsize=7)

# (d) specificity
ax = axes[1, 1]
mal_dx_s = scores[(scores["Celltypes_initial"] == "Malignant") & (scores["Timepoint"] == "Dx")]["panel_score"]
nd_t_s = scores[(scores["Type"] == "Normal") & scores["predicted.celltype.l1"].isin(["CD4 T", "CD8 T", "other T"])]["panel_score"]
g132509 = pd.read_csv(f"{D}/gse132509/gse132509_scores.csv", index_col=0)
g13_t = g132509[g132509["celltype"] == "T cells + NK"]["panel_score"]
groups = [mal_dx_s, nd_t_s, g13_t]
labs = [f"Malignant\nDx (n={len(mal_dx_s):,})", f"Normal-donor\nT (n={len(nd_t_s):,})",
        f"Healthy BM\nT+NK (n={len(g13_t):,})"]
pos = np.arange(3)
for x, v in zip(pos, groups):
    parts = ax.violinplot(v, positions=[x], showextrema=False, widths=0.75)
    for bd in parts["bodies"]:
        bd.set_facecolor([BLUE, GREY, GREEN][x]); bd.set_alpha(0.55)
    q = np.percentile(v, [25, 50, 75])
    ax.plot([x, x], [q[0], q[2]], color="0.2", lw=1.5)
    ax.scatter([x], [q[1]], color="0.1", s=30, zorder=4)
ax.set_xticks(pos); ax.set_xticklabels(labs, fontsize=6.5)
ax.set_ylabel("Panel score (per cell)")
u1, p1v = mannwhitneyu(mal_dx_s, nd_t_s, alternative="greater")
u3, p3v = mannwhitneyu(mal_dx_s, g13_t, alternative="greater")
ax.text(0.5, 0.97, f"MW p(malig>normal-T)={p1v:.1e}\nMW p(malig>healthy-T+NK)={p3v:.1e}",
        ha="center", va="top", transform=ax.transAxes, fontsize=7)

finalize_figure(fig)
add_panel_labels(fig, style="nature")
fig.savefig(f"{FIG}/fig5_validation_gse248287.pdf", dpi=300)
fig.savefig(f"{FIG}/fig5_validation_gse248287.png", dpi=300)
print("fig5 saved")
