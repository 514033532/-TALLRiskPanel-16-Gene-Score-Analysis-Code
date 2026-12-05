#!/usr/bin/env python3
"""T-ALL single-cell figures (scipilot workflow):
Fig1: (a) stem vs mature score scatter by state (n=1493 malignant cells)
      (b) hallmark program scores by state (grouped bars, mean + 95% CI)
      (c) patient x state composition (stacked bars)
Fig2: panel 20 genes log2FC lollipop (stem-like up = blue, mature up = orange)
"""
import sys, json
sys.path.insert(0, "/home/zhh2/.claude/skills/scipilot-figure-skill/scripts")
from setup_style import setup_style
setup_style(journal="nature", lang="en")

import numpy as np
import pandas as pd
import scanpy as sc
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.patches import Patch

SC = "/home/zhh2/桌面/T-ALL20261108/02_单细胞挖掘"
FIG = f"{SC}/figs"
import os
os.makedirs(FIG, exist_ok=True)

CB = sns_cb = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#F0E442", "#D55E00", "#999999"]
BLUE, ORANGE, GREEN = "#0072B2", "#E69F00", "#009E73"

adata = sc.read_h5ad(f"{SC}/gse161895_states.h5ad")
mal = adata.obs["malignant"].values
s = adata.obs[mal].copy()

# ---- Fig 1 ----
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1.15, 1.5, 1.0]})

# (a) state score scatter
ax = axes[0]
state_col = {"mature": ORANGE, "middle": GREEN, "stem_like": BLUE}
order = ["mature", "middle", "stem_like"]
for st in order:
    sub = s[s["state"] == st]
    ax.scatter(sub["mature_score"], sub["stem_score"], s=6, alpha=0.55,
               color=state_col[st], label=st.replace("_", "-"), rasterized=True)
ax.set_xlabel("Mature T program score (z)")
ax.set_ylabel("Stem program score (z)")
ax.legend(frameon=False, fontsize=7, markerscale=1.8, handletextpad=0.2)

# (b) hallmark programs by state
ax = axes[1]
programs = {
    "Stem\n(CD34/KIT/MEF2C)": ["CD34", "KIT", "MEF2C"],
    "PI3K slow-stem\n(EGR1/MAP3K8)": ["EGR1", "MAP3K8"],
    "Notch targets\n(HES1/NOTCH3/DTX1)": ["HES1", "NOTCH3", "DTX1"],
    "Cell cycle\n(MKI67/TOP2A)": ["MKI67", "TOP2A"],
    "LGALS9\n(checkpoint)": ["LGALS9"],
}
sym_to_idx = {}
for g, sy in zip(adata.var_names, adata.var["symbol"]):
    sym_to_idx.setdefault(sy, g)
X = adata.X[mal]
def expr(genes):
    ii = [adata.var_names.get_loc(sym_to_idx[g]) for g in genes if g in sym_to_idx]
    return np.asarray(X[:, ii].mean(1)).ravel()
for k, gs in programs.items():
    s[k] = expr(gs)
means = []; cis = []
labels = list(programs)
for k in labels:
    v = s[k]
    means.append(v.mean()); cis.append(1.96 * v.std() / np.sqrt(len(v)))
xpos = np.arange(len(labels))
w = 0.28
for i, st in enumerate(order):
    sub = s[s["state"] == st]
    m = [sub[k].mean() for k in labels]
    ci = [1.96 * sub[k].std() / np.sqrt(len(sub)) for k in labels]
    ax.bar(xpos + (i - 1) * w, m, w, yerr=ci, capsize=2.5, color=state_col[st],
           label=st.replace("_", "-"), edgecolor="none", error_kw={"lw": 0.7})
ax.set_xticks(xpos); ax.set_xticklabels(labels, fontsize=6.5)
ax.set_ylabel("Mean expression (log2 CPM)")
ax.legend(frameon=False, fontsize=7, handletextpad=0.2)

# (c) patient composition
ax = axes[2]
patients = sorted(s["patient"].unique())
comp = pd.crosstab(s["patient"], s["state"], normalize="index")[order]
comp = comp.loc[patients]
bottom = np.zeros(len(patients))
for st in order:
    ax.bar(np.arange(len(patients)), comp[st], bottom=bottom, width=0.62,
           color=state_col[st], label=st.replace("_", "-"))
    bottom += comp[st].values
ax.set_xticks(np.arange(len(patients))); ax.set_xticklabels(patients, fontsize=7)
ax.set_ylabel("Fraction of malignant cells")
ax.set_ylim(0, 1)
ax.legend(frameon=False, fontsize=7, handletextpad=0.2)

from layout_tools import add_panel_labels, finalize_figure
finalize_figure(fig)
add_panel_labels(fig, style="nature")
fig.savefig(f"{FIG}/fig1_states.pdf", dpi=300)
fig.savefig(f"{FIG}/fig1_states.png", dpi=300)
print("fig1 saved")

# ---- Fig 2: panel gene logFC lollipop ----
panel = json.load(open("/home/zhh2/桌面/T-ALL20261108/03_队列验证/panel_genes.json"))["genes"]
deg = pd.read_csv(f"{SC}/03_deg_stem_vs_mature_all.csv")
deg = deg.set_index("symbol")
rows = deg.loc[[g for g in panel if g in deg.index]]
rows = rows.sort_values("logfoldchanges")
fig2, ax2 = plt.subplots(figsize=(3.5, 3.6))
colors = [BLUE if v > 0 else ORANGE for v in rows["logfoldchanges"]]
ax2.hlines(np.arange(len(rows)), 0, rows["logfoldchanges"], color=colors, lw=2.2, alpha=0.85)
ax2.scatter(rows["logfoldchanges"], np.arange(len(rows)), c=colors, s=26, zorder=3)
ax2.axvline(0, color="0.4", lw=0.8)
ax2.set_yticks(np.arange(len(rows)))
ax2.set_yticklabels(rows.index, fontsize=7)
ax2.set_xlabel("log2 fold change (stem-like vs mature)")
ax2.legend(handles=[Patch(color=BLUE, label="up in stem-like (more malignant)"),
                    Patch(color=ORANGE, label="up in mature (ordinary)")],
           frameon=False, fontsize=6.5, loc="lower right")
finalize_figure(fig2)
fig2.savefig(f"{FIG}/fig2_panel_logfc.pdf", dpi=300)
fig2.savefig(f"{FIG}/fig2_panel_logfc.png", dpi=300)
print("fig2 saved")
