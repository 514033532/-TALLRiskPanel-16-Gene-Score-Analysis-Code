#!/usr/bin/env python3
"""Create publication-oriented composite figures from the source analysis data.

Output:
  Fig1_combined.{png,pdf,svg}
  Fig2_combined.{png,pdf,svg}
  Fig3_combined.{png,pdf,svg}
  Fig4_combined.{png,pdf,svg}

The PDF/SVG files contain vector text and vector geoms. Dense cell-level
scatters are rasterized deliberately to keep file size and display performance
reasonable while preserving 600 dpi output.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon
from sklearn.metrics import auc, roc_curve


ROOT = Path("/home/zhh2/桌面/T-ALL20261108")
OUT = Path("/home/zhh2/桌面/T-ALL20261108/05_文章/修订稿_20261120/figures")
OUT.mkdir(parents=True, exist_ok=True)

BLUE = "#245A8D"
ORANGE = "#D66B3D"
GREY = "#8B8E92"
GREEN = "#2E8B78"
PURPLE = "#72549A"
WHITE = "#FFFFFF"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 7,
            "axes.labelsize": 7,
            "axes.titlesize": 8,
            "axes.titleweight": "bold",
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.3,
            "axes.linewidth": 0.65,
            "axes.edgecolor": "#262626",
            "axes.labelcolor": "#111111",
            "xtick.color": "#262626",
            "ytick.color": "#262626",
            "xtick.major.size": 3,
            "ytick.major.size": 3,
            "xtick.minor.size": 1.5,
            "ytick.minor.size": 1.5,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.minor.width": 0.5,
            "ytick.minor.width": 0.5,
            "xtick.direction": "out",
            "ytick.direction": "out",
            "lines.linewidth": 1.0,
            "patch.linewidth": 0.8,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def polish_axis(ax: plt.Axes, grid: bool = False) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(which="both", pad=2)
    if grid:
        ax.grid(axis="y", color="#E7E7E7", linewidth=0.45, zorder=0)
        ax.set_axisbelow(True)


def panel_title(ax: plt.Axes, label: str, title: str) -> None:
    ax.set_title(f"{label} | {title}", loc="left", pad=7)


def save_figure(fig: plt.Figure, name: str) -> None:
    for ext in ("png", "pdf", "svg"):
        kwargs = {"facecolor": WHITE, "dpi": 600}
        fig.savefig(OUT / f"{name}.{ext}", **kwargs)
    plt.close(fig)
    print(f"saved {name}")


def tidy_p(p: float) -> str:
    if p < 1e-300:
        return r"$P < 10^{-300}$"
    if p < 0.001:
        exp = int(np.floor(np.log10(p)))
        coef = p / (10**exp)
        return rf"$P = {coef:.1f}\times10^{{{exp}}}$"
    return f"P = {p:.3f}"


configure_style()

# ---------------------------------------------------------------------------
# Figure 1: discovery of malignant-cell states
# ---------------------------------------------------------------------------
adata = sc.read_h5ad(ROOT / "02_单细胞挖掘/gse161895_states.h5ad")
malignant = adata.obs["malignant"].astype(bool)
cells = adata.obs.loc[malignant].copy()

fig = plt.figure(figsize=(7.09, 2.75))
gs = fig.add_gridspec(
    1, 3, width_ratios=[1.05, 1.35, 0.82], left=0.065, right=0.985,
    bottom=0.24, top=0.84, wspace=0.58
)

ax = fig.add_subplot(gs[0, 0])
state_style = {
    "mature": (ORANGE, "o", "Mature"),
    "middle": (GREY, "o", "Intermediate"),
    "stem_like": (BLUE, "o", "Stem-like"),
}
for state, (color, marker, label) in state_style.items():
    subset = cells[cells["state"] == state]
    ax.scatter(
        subset["mature_score"], subset["stem_score"],
        s=3.2, marker=marker, c=color, alpha=0.40 if state != "stem_like" else 0.52,
        linewidths=0, rasterized=True, label=f"{label} (n={len(subset):,})",
    )
ax.set_xlabel("Mature program score (z)")
ax.set_ylabel("Stem program score (z)")
ax.legend(
    loc="upper right", frameon=True, framealpha=0.92, facecolor=WHITE,
    edgecolor="none", borderpad=0.2, handletextpad=0.25,
)
polish_axis(ax)
panel_title(ax, "a", "Single-cell state structure")

ax = fig.add_subplot(gs[0, 1])
programs = {
    "Stem\n(CD34/KIT/MEF2C)": ["CD34", "KIT", "MEF2C"],
    "PI3K slow-stem\n(EGR1/MAP3K8)": ["EGR1", "MAP3K8"],
    "Notch targets\n(HES1/NOTCH3/DTX1)": ["HES1", "NOTCH3", "DTX1"],
    "Cell cycle\n(MKI67/TOP2A)": ["MKI67", "TOP2A"],
    "LGALS9\n(checkpoint)": ["LGALS9"],
}
sym_to_idx = {}
for var_name, symbol in zip(adata.var_names, adata.var["symbol"]):
    sym_to_idx.setdefault(symbol, var_name)
matrix = adata[malignant].X


def mean_expression(genes: list[str]) -> np.ndarray:
    idx = [adata.var_names.get_loc(sym_to_idx[g]) for g in genes if g in sym_to_idx]
    return np.asarray(matrix[:, idx].mean(axis=1)).ravel()


for program, genes in programs.items():
    cells[program] = mean_expression(genes)

program_names = list(programs)
y = np.arange(len(program_names))
height = 0.24
state_order = ["mature", "middle", "stem_like"]
for offset, state in zip([-height, 0, height], state_order):
    subset = cells[cells["state"] == state]
    means = np.array([subset[name].mean() for name in program_names])
    ci95 = np.array(
        [1.96 * subset[name].std(ddof=1) / np.sqrt(len(subset)) for name in program_names]
    )
    ax.barh(
        y + offset, means, height=height, color=state_style[state][0],
        edgecolor="none", label=state_style[state][2], xerr=ci95,
        error_kw={"elinewidth": 0.6, "capsize": 1.5, "capthick": 0.6},
    )
ax.set_yticks(y)
ax.set_yticklabels(program_names)
ax.invert_yaxis()
ax.set_xlabel("Mean expression log$_2$(CPM + 1)")
polish_axis(ax, grid=True)
panel_title(ax, "b", "State-associated programs")

ax = fig.add_subplot(gs[0, 2])
patients = sorted(cells["patient"].unique())
composition = pd.crosstab(cells["patient"], cells["state"], normalize="index").reindex(
    patients
)
counts = cells.groupby("patient").size().reindex(patients)
bottom = np.zeros(len(patients))
for state in state_order:
    values = composition[state].values * 100
    ax.bar(
        np.arange(len(patients)), values, bottom=bottom, width=0.66,
        color=state_style[state][0], edgecolor=WHITE, linewidth=0.5,
        label=state_style[state][2],
    )
    bottom += values
ax.set_ylim(0, 100)
ax.set_ylabel("Malignant cells (%)")
ax.set_xticks(np.arange(len(patients)))
ax.set_xticklabels(patients)
polish_axis(ax)
panel_title(ax, "c", "Patient composition")
save_figure(fig, "Fig1_combined")

# ---------------------------------------------------------------------------
# Figure 2: panel and training performance
# ---------------------------------------------------------------------------
panel = json.loads((ROOT / "03_队列验证/panel_genes.json").read_text())["genes"]
deg = pd.read_csv(
    ROOT / "02_单细胞挖掘/03_deg_stem_vs_mature_all.csv"
).set_index("symbol")
rows = deg.loc[[g for g in panel if g in deg.index]].sort_values("logfoldchanges")
train = np.load(ROOT / "03_队列验证/train_results.npz", allow_pickle=True)

fig = plt.figure(figsize=(7.09, 2.80))
gs = fig.add_gridspec(
    1, 3, width_ratios=[1.02, 1.00, 1.16], left=0.12, right=0.975,
    bottom=0.23, top=0.84, wspace=0.58
)

ax = fig.add_subplot(gs[0, 0])
colors = np.where(rows["logfoldchanges"] > 0, BLUE, ORANGE)
yy = np.arange(len(rows))
ax.hlines(yy, 0, rows["logfoldchanges"], colors=colors, linewidth=1.5, alpha=0.9)
ax.scatter(
    rows["logfoldchanges"], yy, c=colors, s=14, edgecolors=WHITE,
    linewidths=0.35, zorder=3,
)
ax.axvline(0, color="#5F5F5F", linewidth=0.7)
ax.set_yticks(yy)
ax.set_yticklabels(rows.index)
ax.set_xlabel("log$_2$ fold change\n(stem-like vs mature)")
ax.legend(
    handles=[
        Line2D([], [], marker="o", linestyle="-", color=BLUE, markersize=4, label="Stem-like"),
        Line2D([], [], marker="o", linestyle="-", color=ORANGE, markersize=4, label="Mature"),
    ],
    loc="lower right", handlelength=1.2,
)
polish_axis(ax)
panel_title(ax, "a", "16-gene panel")

ax = fig.add_subplot(gs[0, 1])
# 嵌套 CV OOF（方向筛选/标准化/拟合均在折内；r6_nested_cv.py 输出）
nest = np.load(ROOT / "07_重分析_20261120/nested_oof.npz")
target = nest["Y"]
for values, color, linestyle, label in [
    (nest["oof_hgb"], BLUE, "-", "HGB (nested CV)"),
    (nest["oof_linear"], ORANGE, "--", "Centroid (nested CV)"),
]:
    fpr, tpr, _ = roc_curve(target, values)
    ax.plot(
        fpr, tpr, color=color, linestyle=linestyle, linewidth=1.25,
        label=f"{label}, AUC {auc(fpr, tpr):.3f}",
    )
ax.plot([0, 1], [0, 1], color="#777777", linestyle=":", linewidth=0.8)
ax.set_xlim(0, 1)
ax.set_ylim(0, 1)
ax.set_aspect("equal", adjustable="box")
ax.set_xlabel("1 - specificity")
ax.set_ylabel("Sensitivity")
ax.legend(loc="lower right")
polish_axis(ax)
panel_title(ax, "b", "Internal discrimination")

ax = fig.add_subplot(gs[0, 2])
mrd = train["mrd"]
score = train["score"]
cohort_color = np.where(target == 1, BLUE, GREY)
ax.scatter(
    score, mrd, s=9, c=cohort_color, alpha=0.56, edgecolors="none",
    rasterized=True,
)
ax.set_yscale("symlog", linthresh=0.01)
ax.set_yticks([0, 0.01, 0.1, 1, 10, 100])
ax.set_yticklabels(["0", "0.01", "0.1", "1", "10", "100"])
rho, pvalue = spearmanr(score, mrd)
ax.text(
    0.04, 0.96, f"Spearman r = {rho:.3f}\n{tidy_p(pvalue)}\nn = {len(score)}",
    transform=ax.transAxes, ha="left", va="top",
)
ax.set_xlabel("Centroid risk score (z)")
ax.set_ylabel("Day-29 MRD (%)")
ax.legend(
    handles=[
        Line2D([], [], marker="o", linestyle="", color=BLUE, markersize=3.5, label="MRD high"),
        Line2D([], [], marker="o", linestyle="", color=GREY, markersize=3.5, label="MRD low"),
    ],
    loc="upper right", bbox_to_anchor=(1.0, 0.92), handletextpad=0.25,
    frameon=True, framealpha=0.88, facecolor=WHITE, edgecolor="none",
)
polish_axis(ax)
panel_title(ax, "c", "Risk score and MRD")
save_figure(fig, "Fig2_combined")

# ---------------------------------------------------------------------------
# Figure 3: local external validation
# ---------------------------------------------------------------------------
cohorts = pd.read_csv(ROOT / "07_重分析_20261120/two_cohort_47_scores_locked.csv")
cohorts["cohort_short"] = cohorts["cohort"].replace(
    {"Nanfang": "Nanfang (n=13)", "Guangzhou": "Guangzhou (n=34)"}
)

fig = plt.figure(figsize=(7.09, 2.75))
gs = fig.add_gridspec(
    1, 3, width_ratios=[1.12, 1.08, 0.90], left=0.075, right=0.985,
    bottom=0.24, top=0.83, wspace=0.56
)

rng = np.random.default_rng(42)
cohort_style = {
    "Guangzhou": (BLUE, "o", "Guangzhou (n=34)"),
    "Nanfang": (ORANGE, "D", "Nanfang (n=13)"),
}

ax = fig.add_subplot(gs[0, 0])
for cohort, (color, marker, label) in cohort_style.items():
    subset = cohorts[cohorts["cohort"] == cohort]
    xj = subset["score"] + rng.normal(0, 0.045, len(subset))
    rho, pvalue = spearmanr(subset["score"], subset["d19_mrd"])
    ax.scatter(
        xj, subset["d19_mrd"], marker=marker, s=18, facecolors=WHITE,
        edgecolors=color, linewidths=1.0,
        label=f"{label}; r={rho:.2f}, {tidy_p(pvalue)}",
    )
ax.set_yscale("symlog", linthresh=0.1)
ax.set_yticks([0, 0.1, 1, 10, 100])
ax.set_yticklabels(["0", "0.1", "1", "10", "100"])
ax.set_xlabel("Centroid score (locked TARGET z)")
ax.set_ylabel("Day-19 MRD (%)")
ax.legend(
    loc="upper left", frameon=True, framealpha=0.92, facecolor=WHITE,
    edgecolor="none", borderpad=0.2, handletextpad=0.25,
)
polish_axis(ax)
panel_title(ax, "a", "Cohort-specific validation")

ax = fig.add_subplot(gs[0, 1])
for cohort, (color, marker, _) in cohort_style.items():
    subset = cohorts[cohorts["cohort"] == cohort]
    xj = subset["score"] + rng.normal(0, 0.045, len(subset))
    ax.scatter(
        xj, subset["d19_mrd"], marker=marker, s=18, facecolors=WHITE,
        edgecolors=color, linewidths=1.0,
    )
rho, pvalue = spearmanr(cohorts["score"], cohorts["d19_mrd"])
ax.text(
    0.04, 0.96,
    f"Spearman r = {rho:.3f}\n{tidy_p(pvalue)}\nn = {len(cohorts)}",
    transform=ax.transAxes, ha="left", va="top",
)
ax.set_yscale("symlog", linthresh=0.1)
ax.set_yticks([0, 0.1, 1, 10, 100])
ax.set_yticklabels(["0", "0.1", "1", "10", "100"])
ax.set_xlabel("Centroid score (locked TARGET z)")
ax.set_ylabel("Day-19 MRD (%)")
polish_axis(ax)
panel_title(ax, "b", "Merged validation")

ax = fig.add_subplot(gs[0, 2])
median_score = cohorts["score"].median()
high = cohorts["score"] >= median_score
for group_value, x in [(False, 0.0), (True, 1.0)]:
    subset = cohorts[high == group_value]
    for cohort, (color, marker, _) in cohort_style.items():
        part = subset[subset["cohort"] == cohort]
        xj = x + rng.normal(0, 0.10, len(part))
        ax.scatter(
            xj, part["d19_mrd"], marker=marker, s=16, facecolors=WHITE,
            edgecolors=color, linewidths=0.9, zorder=3,
        )
    med = subset["d19_mrd"].median()
    ax.hlines(med, x - 0.27, x + 0.27, color="#111111", linewidth=2.0, zorder=4)
    local_medi = med
    if not group_value:
        median_low = local_medi
    else:
        median_high = local_medi
u, pvalue = mannwhitneyu(
    cohorts.loc[high, "d19_mrd"], cohorts.loc[~high, "d19_mrd"]
)
ax.text(
    0.5, 0.90, tidy_p(pvalue), transform=ax.transAxes, ha="center", va="top",
    fontsize=6.5,
    bbox={"facecolor": WHITE, "edgecolor": "none", "alpha": 0.88, "pad": 0.8},
)
ax.set_yscale("symlog", linthresh=0.1)
ax.set_ylim(-0.01, 140)
ax.set_yticks([0, 0.1, 1, 10, 100])
ax.set_yticklabels(["0", "0.1", "1", "10", "100"])
ax.set_xticks([0, 1])
ax.set_xticklabels([f"Low\nMedian {median_low:.1f}%", f"High\nMedian {median_high:.1f}%"])
ax.set_ylabel("Day-19 MRD (%)")
polish_axis(ax)
panel_title(ax, "c", "Median split")
save_figure(fig, "Fig3_combined")

# ---------------------------------------------------------------------------
# Figure 4: cross-platform, ETP, specificity, and treatment dynamics
# ---------------------------------------------------------------------------
# r9 规范口径：16基因z（r9_gse26713_gene_z.csv）+ 权重 → 评分；亚型标签取自存储表
_z = pd.read_csv(ROOT / "07_重分析_20261120/r9_gse26713_gene_z.csv", index_col=0)
_params = json.loads((ROOT / "03_队列验证/tall_model_params.json").read_text())
_panel = _params["genes"]
_w = np.array([_params["weights_mrd"][g] for g in _panel])
_b = _params["intercept_b_mrd"]
_z = _z.reindex(columns=_panel)
_z["score"] = _z[_panel].values @ _w + _b
_z["gsm"] = _z.index
_meta = pd.read_csv(ROOT / "03_队列验证/gse26713_scores.csv").set_index("gsm")
_z["cyto"] = _z["gsm"].map(_meta["cyto"])
immature = ["HOXA", "LMO2", "TLX3", "LYL1", "MYB"]
mature = ["TAL1", "TLX1"]
gse26713 = _z[_z["cyto"].isin(immature + mature)].copy()
gse26713["group"] = np.where(gse26713["cyto"].isin(immature), "Immature", "Mature")

pdx = pd.read_csv(ROOT / "02_单细胞挖掘/gse161896/gse161896_scores.csv")
pdx = pdx[pdx["malignant"].astype(bool)].copy()
pdx["group"] = np.where(pdx["is_etp"].astype(bool), "ETP", "Non-ETP")

scpcp = pd.read_csv(ROOT / "02_单细胞挖掘/scpcp/scpcp_sample_agg.csv")
scpcp_etp = scpcp[scpcp["is_etp"].astype(bool)]["score_median"].to_numpy()
scpcp_non = scpcp[
    scpcp["is_tall"].astype(bool) & ~scpcp["is_etp"].astype(bool)
]["score_median"].to_numpy()

gse248 = pd.read_csv(
    ROOT / "02_单细胞挖掘/gse248287/gse248287_cell_scores.csv.gz",
    compression="gzip", index_col=0,
)
malignant_dx = gse248[
    (gse248["Celltypes_initial"] == "Malignant") & (gse248["Timepoint"] == "Dx")
]["panel_score"].to_numpy()
normal_donor_t = gse248[
    (gse248["Type"] == "Normal")
    & gse248["predicted.celltype.l1"].isin(["CD4 T", "CD8 T", "other T"])
]["panel_score"].to_numpy()
healthy_bm = pd.read_csv(
    ROOT / "02_单细胞挖掘/gse132509/gse132509_scores.csv", index_col=0
)
healthy_bm_t = healthy_bm[healthy_bm["celltype"] == "T cells + NK"][
    "panel_score"
].to_numpy()

agg_227 = pd.read_csv(
    ROOT / "02_单细胞挖掘/gse227122/gse227122_sample_agg.csv", index_col=0
)
pairs: list[tuple[str, float, float]] = []
for patient in sorted(set(agg_227["patient"]), key=lambda value: int(value[1:])):
    dx = agg_227[(agg_227["patient"] == patient) & (agg_227["timepoint"] == "Dx")]
    eoi = agg_227[(agg_227["patient"] == patient) & (agg_227["timepoint"] == "EOI")]
    if len(dx) and len(eoi):
        pairs.append((f"GSE227122-{patient}", dx["mean"].iloc[0], eoi["mean"].iloc[0]))

mal_248 = gse248["Celltypes_initial"] == "Malignant"
dx_248 = gse248[mal_248 & (gse248["Timepoint"] == "Dx")].copy()
dx_248["patient"] = dx_248["orig.ident"].str.replace("_Dx", "", regex=False)
rem_248 = gse248[mal_248 & (gse248["Timepoint"] == "Remission")].copy()
rem_248["patient"] = rem_248["orig.ident"].str.replace(
    r"PedTALL_P(\d+)_.*", r"PedTALL_P\1", regex=True
)
dx_means = dx_248.groupby("patient")["panel_score"].mean()
rem_means = rem_248.groupby("patient")["panel_score"].mean()
for patient in dx_means.index.intersection(rem_means.index):
    pairs.append((f"GSE248287-{patient}", dx_means[patient], rem_means[patient]))

paired_dx = np.array([pair[1] for pair in pairs])
paired_eoi = np.array([pair[2] for pair in pairs])
_, paired_p = wilcoxon(paired_dx, paired_eoi)
decreased = int(np.sum(paired_eoi < paired_dx))

fig = plt.figure(figsize=(7.09, 5.25))
gs = fig.add_gridspec(
    2, 2, left=0.075, right=0.975, bottom=0.08, top=0.93,
    wspace=0.50, hspace=0.62,
)


def box_with_points(
    ax: plt.Axes,
    groups: list[np.ndarray],
    positions: list[float],
    colors: list[str],
    labels: list[str],
    point_sizes: list[float] | None = None,
) -> None:
    bp = ax.boxplot(
        groups, positions=positions, widths=0.48, patch_artist=True,
        showfliers=False, medianprops={"color": "#111111", "linewidth": 1.7},
        whiskerprops={"color": "#555555", "linewidth": 0.7},
        capprops={"color": "#555555", "linewidth": 0.7},
        boxprops={"linewidth": 0.8},
        zorder=2,
    )
    for box, color in zip(bp["boxes"], colors):
        box.set_facecolor(WHITE)
        box.set_edgecolor(color)
    sizes = point_sizes or [5] * len(groups)
    rng_local = np.random.default_rng(2026)
    for values, x, color, size in zip(groups, positions, colors, sizes):
        jitter = rng_local.normal(0, 0.07, len(values))
        ax.scatter(
            x + jitter, values, s=size, color=color, alpha=0.32,
            edgecolors="none", rasterized=True, zorder=3,
        )
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)


ax = fig.add_subplot(gs[0, 0])
g_mature = gse26713[gse26713["group"] == "Mature"]["score"].to_numpy()
g_immature = gse26713[gse26713["group"] == "Immature"]["score"].to_numpy()
_, p_26713 = mannwhitneyu(g_immature, g_mature, alternative="two-sided")
box_with_points(
    ax,
    [g_mature, g_immature],
    [0, 1],
    [ORANGE, BLUE],
    [
        f"Mature\nTAL1/TLX1\nn={len(g_mature)}",
        f"Immature\nHOXA/LMO2/TLX3\nn={len(g_immature)}",
    ],
)
ax.text(
    0.04, 0.96, tidy_p(p_26713), transform=ax.transAxes, ha="left", va="top",
)
ax.set_ylabel("Risk score")
polish_axis(ax)
panel_title(ax, "a", "GSE26713 cross-platform validation")

ax = fig.add_subplot(gs[0, 1])
g_pdx_etp = pdx[pdx["group"] == "ETP"]["score"].to_numpy()
g_pdx_non = pdx[pdx["group"] == "Non-ETP"]["score"].to_numpy()
_, p_pdx = mannwhitneyu(g_pdx_etp, g_pdx_non, alternative="greater")
_, p_scpcp = mannwhitneyu(scpcp_etp, scpcp_non, alternative="greater")
box_with_points(
    ax,
    [g_pdx_non, g_pdx_etp, scpcp_non, scpcp_etp],
    [0.0, 1.0, 2.8, 3.8],
    [ORANGE, BLUE, ORANGE, BLUE],
    ["PDX\nNon-ETP", "PDX\nETP", "SCPCP\nNon-ETP", "SCPCP\nETP"],
    point_sizes=[1.7, 1.7, 10, 10],
)
ax.text(
    0.04, 0.96, f"PDX {tidy_p(p_pdx)}\nSCPCP {tidy_p(p_scpcp)}",
    transform=ax.transAxes, ha="left", va="top", fontsize=6.1,
    bbox={"facecolor": WHITE, "edgecolor": "none", "alpha": 0.88, "pad": 1.0},
)
ax.set_ylabel("Panel score")
polish_axis(ax)
ax.legend(
    handles=[
        Patch(facecolor=WHITE, edgecolor=ORANGE, label="Non-ETP T-ALL"),
        Patch(facecolor=WHITE, edgecolor=BLUE, label="ETP-ALL"),
    ],
    loc="lower right",
)
panel_title(ax, "b", "ETP association in two datasets")


def ecdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    x = np.sort(values)
    y = np.arange(1, len(x) + 1) / len(x)
    if len(x) > 5000:
        idx = np.linspace(0, len(x) - 1, 5000).astype(int)
        x, y = x[idx], y[idx]
    return x, y


ax = fig.add_subplot(gs[1, 0])
for values, color, label in [
    (malignant_dx, BLUE, f"Malignant Dx (n={len(malignant_dx):,})"),
    (normal_donor_t, GREY, f"Normal-donor T (n={len(normal_donor_t):,})"),
    (healthy_bm_t, GREEN, f"Healthy BM T/NK (n={len(healthy_bm_t):,})"),
]:
    x, y = ecdf(values)
    ax.plot(x, y, color=color, linewidth=1.2, label=label)
ax.axvline(0, color="#777777", linewidth=0.6, linestyle=":")
_, p_normal = mannwhitneyu(malignant_dx, normal_donor_t, alternative="greater")
_, p_bm = mannwhitneyu(malignant_dx, healthy_bm_t, alternative="greater")
ax.text(
    0.04, 0.96,
    f"vs normal T: {tidy_p(p_normal)}\nvs healthy BM: {tidy_p(p_bm)}",
    transform=ax.transAxes, ha="left", va="top", fontsize=6.0,
)
ax.set_xlabel("Panel score per cell")
ax.set_ylabel("Cumulative fraction")
ax.set_ylim(0, 1.02)
ax.legend(loc="lower right")
polish_axis(ax)
panel_title(ax, "c", "Normal-cell specificity")

ax = fig.add_subplot(gs[1, 1])
for index, (label, dx, eoi) in enumerate(pairs):
    color = BLUE if "227122" in label else GREY
    ax.plot([0, 1], [dx, eoi], color=color, linewidth=0.75, alpha=0.50, zorder=1)
    ax.scatter([0], [dx], s=14, color=color, zorder=3)
    ax.scatter([1], [eoi], s=14, facecolors=WHITE, edgecolors=color, linewidths=0.9, zorder=3)
ax.annotate(
    f"{tidy_p(paired_p)}\n{decreased}/{len(pairs)} pairs decreased",
    xy=(0.98, 0.95), xycoords="axes fraction", ha="right", va="top",
    fontsize=6.4,
)
ax.set_xticks([0, 1])
ax.set_xticklabels(["Diagnosis", "End of induction"])
ax.set_ylim(-1.05, 2.15)
ax.set_ylabel("Mean panel score\n(malignant cells)")
ax.legend(
    handles=[
        Line2D([], [], color=BLUE, marker="o", markersize=4, markerfacecolor=BLUE,
               linestyle="-", label="GSE227122 (5 pairs)"),
        Line2D([], [], color=GREY, marker="o", markersize=4, markerfacecolor=GREY,
               linestyle="-", label="GSE248287 (6 pairs)"),
    ],
    loc="lower left",
)
polish_axis(ax)
panel_title(ax, "d", "Treatment-associated dynamics")
save_figure(fig, "Fig4_combined")

print("Figure regeneration complete.")
