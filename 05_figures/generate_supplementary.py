#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成 BMC 版补充材料:
  1) Supplementary Fig S1 — NK 敏感性 (a: 三状态 NK 签名分布; b: 三种注释方案的状态构成)
  2) Supplementary Table S4 — 注释敏感性汇总 (对应 r4_results.json)
数据来源: 02_单细胞挖掘/gse161895_states.h5ad (3,703 细胞, log2(CPM+1))
2026-12-05
"""
import json
import numpy as np
import pandas as pd
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu  # noqa: F401 (保留供扩展)

ROOT = "/home/zhh2/桌面/T-ALL20261108"
OUT = "/home/zhh2/桌面/T-ALL20261108/投稿包/BMCGenomics_纯公共数据版/补充材料"
BLUE, ORANGE, GREEN = "#0072B2", "#E69F00", "#009E73"


def read_strarr(ds):
    d = ds[:]
    if d.dtype.kind == "O":
        return np.array([x.decode() if isinstance(x, bytes) else str(x) for x in d])
    return d.astype(str)


# ---------- 读 h5ad (h5py, 轻量) ----------
f = h5py.File(f"{ROOT}/02_单细胞挖掘/gse161895_states.h5ad", "r")
obs = f["obs"]
mal = obs["malignant"][:].astype(bool)
codes = obs["state"]["codes"][:]
cats = read_strarr(obs["state"]["categories"])
state = np.array([cats[c] if c >= 0 else "NA" for c in codes])
nk_sig = obs["NK_sig"][:]
is_pat = obs["is_patient"][:].astype(bool)
T_sig = obs["T_sig"][:]
B_sig = obs["B_sig"][:]
Mono_sig = obs["Mono_sig"][:]
RBC_sig = obs["RBC_sig"][:]
sym_cats = read_strarr(f["var"]["symbol"]["categories"])
sym = sym_cats[f["var"]["symbol"]["codes"][:]]

stem_genes = ["CD34", "KIT", "MEF2C", "MEIS1", "SPINK2", "HOPX", "DNTT", "FLT3", "LMO2", "HHEX",
              "MLLT3", "EPOR", "CRHBP", "LAT2", "ID2", "TAL1", "LYL1", "RUNX1", "ERG", "GATA2",
              "MKI67", "TOP2A", "HES1", "NOTCH3", "DTX1", "MYC", "PIM1", "CCND3", "SOX4", "CD44"]
mature_genes = ["LGALS9", "CD4", "CD8A", "CD8B", "CD2", "CD3E", "IL7R", "CCR7", "SELL", "CD6",
                "LAT", "TRBC1", "TRAC", "CD52", "RORA", "BCL2", "LST1", "COTL1", "RCSD1"]


def col(g):
    i = np.where(sym == g)[0]
    return np.asarray(f["X"][:, i[0]]) if len(i) else None


def prog(genes):
    vs = [col(g) for g in genes]
    vs = [v for v in vs if v is not None]
    return np.mean(vs, axis=0)


stem_raw = prog(stem_genes)
mat_raw = prog(mature_genes)

P = json.load(open(f"{ROOT}/03_队列验证/tall_model_params.json"))
PANEL = P["genes"]
W = np.array([P["weights_mrd"][g] for g in PANEL])


def annotate(nk_cut):
    """严格注释 (与 r4_annotation_sensitivity.py 同口径); nk_cut=None 时用原注释 malignant 列"""
    if nk_cut is None:
        return mal.copy()
    return (is_pat & (T_sig > 0.3) & ~(B_sig > 1.5) & ~(Mono_sig > 2.0)
            & ~(RBC_sig > 2.0) & ~(nk_sig > nk_cut))


def derive_states(cell_mask):
    s_ = (stem_raw[cell_mask] - stem_raw[cell_mask].mean()) / max(stem_raw[cell_mask].std(), 1e-9)
    m_ = (mat_raw[cell_mask] - mat_raw[cell_mask].mean()) / max(mat_raw[cell_mask].std(), 1e-9)
    r = s_ - m_
    q = np.quantile(r, [0.35, 0.65])
    return np.where(r <= q[0], "mature", np.where(r >= q[1], "stem_like", "middle"))


schemes = [("Original annotation", None),
           ("Excluding NK sig > 2", 2.0),
           ("Excluding NK sig > 1.5", 1.5)]
comp, comp_mask = {}, {}
for tag, cut in schemes:
    cell_mask = annotate(cut)
    st = derive_states(cell_mask)
    cnt = pd.Series(st).value_counts().to_dict()
    comp[tag] = cnt
    comp_mask[tag] = cell_mask
    nm = 0
    for g, w in zip(PANEL, W):
        v = col(g)[cell_mask]
        d = v[st == "stem_like"].mean() - v[st == "mature"].mean()
        nm += int(np.sign(d) == np.sign(w))
    print(f"[{tag}] n={int(cell_mask.sum())} {cnt} | 方向一致 {nm}/16")
    assert nm == 16, f"{tag} 方向不一致!"

# ---------- Fig S1 ----------
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
ax = axes[0]
order = ["mature", "middle", "stem_like"]
cols = {"mature": ORANGE, "middle": GREEN, "stem_like": BLUE}
data = [nk_sig[mal & (state == s)] for s in order]
parts = ax.violinplot(data, positions=[0, 1, 2], showextrema=False, widths=0.7)
for i, b in enumerate(parts["bodies"]):
    b.set_facecolor(cols[order[i]])
    b.set_alpha(0.45)
rng = np.random.default_rng(7)
for i, d in enumerate(data):
    x = i + rng.normal(0, 0.05, len(d))
    ax.scatter(x, d, s=2, color=cols[order[i]], alpha=0.15, rasterized=True)
ax.axhline(2.0, color="0.25", lw=0.9, ls="--")
ax.text(2.45, 2.05, "NK-signature threshold (2.0)", fontsize=6.5, va="bottom", color="0.25")
frac_m = (nk_sig[mal & (state == "mature")] > 2).mean()
ax.text(0.02, 0.97, f"mature cells with NK sig > 2: {frac_m*100:.0f}%",
        transform=ax.transAxes, ha="left", va="top", fontsize=7)
ax.set_xticks([0, 1, 2])
ax.set_xticklabels(["Mature", "Intermediate", "Stem-like"], fontsize=8)
ax.set_ylabel("NK signature (mean log2CPM+1)", fontsize=8)
ax.set_title("a", loc="left", fontweight="bold", fontsize=10)
ax.tick_params(labelsize=7)

ax = axes[1]
xpos = np.arange(3)
w_ = 0.6
for xi, (tag, _) in enumerate(schemes):
    cnt = comp[tag]
    bottom = 0
    for st_ in ["stem_like", "middle", "mature"]:
        v = cnt.get(st_, 0)
        ax.bar(xi, v, width=w_, bottom=bottom, color=cols[st_], edgecolor="white", lw=0.5,
               label=st_.replace("_", "-") if xi == 0 else None)
        bottom += v
ax.set_xticks(xpos)
ax.set_xticklabels(["Original\nannotation", "Excluding\nNK sig > 2", "Excluding\nNK sig > 1.5"], fontsize=7)
ax.set_ylabel("Malignant cells", fontsize=8)
ax.set_title("b", loc="left", fontweight="bold", fontsize=10)
ax.tick_params(labelsize=7)
handles = [plt.Rectangle((0, 0), 1, 1, color=cols[s]) for s in ["stem_like", "middle", "mature"]]
ax.legend(handles, ["Stem-like", "Intermediate", "Mature"], frameon=False, fontsize=6.5, loc="upper right")
ax.text(0.5, 1.06, "16/16 panel-gene directions retained in every scheme", transform=ax.transAxes,
        ha="center", va="bottom", fontsize=7, style="italic")
fig.tight_layout()
fig.savefig(f"{OUT}/Supplementary_Fig_S1.pdf")
fig.savefig(f"{OUT}/Supplementary_Fig_S1.png", dpi=300)
print("saved Supplementary_Fig_S1.pdf/png")

# ---------- Table S4 ----------
rows = []
for tag, _ in schemes:
    cnt = comp[tag]
    rows.append({"scheme": tag, "n_malignant": int(sum(cnt.values())),
                 "stem_like": cnt.get("stem_like", 0), "middle": cnt.get("middle", 0),
                 "mature": cnt.get("mature", 0), "panel_direction_match": "16/16"})
pd.DataFrame(rows).to_csv(f"{OUT}/Supplementary_Table_S4.csv", index=False)
print("saved Supplementary_Table_S4.csv")
f.close()
