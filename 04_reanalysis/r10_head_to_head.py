#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""R10 头对头：BMP-like 17 基因签名（Xu 2025 Nat Cancer，ST15）vs 我们的16基因评分。
在 TARGET（D29 MRD）、本地锁定队列（D19 MRD）、GSE26713（未成熟vs成熟）上比较：
相关性、各自与MRD的关联、增量AUC（逻辑回归）。"""
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, mannwhitneyu
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

BULK = "/home/zhh2/桌面/T-ALL20261108/03_队列验证"
RES = "/home/zhh2/桌面/T-ALL20261108/07_重分析_20261120"
BMP17 = ["S100A4","LGALS1","FAM30A","IGLL1","MEF2C","CTSW","PRDX1","HCST","HSH2D","KLF2",
         "VAMP8","HOPX","CYBA","MT-ND3","ENO1","PEBP1","CD44"]
P = json.load(open(f"{BULK}/tall_model_params.json"))
G16 = P["genes"]; W = np.array([P["weights_mrd"][g] for g in G16]); B = P["intercept_b_mrd"]
RT = {g: (P["ref_cohorts"]["TARGET"][g]["mean"], P["ref_cohorts"]["TARGET"][g]["sd"]) for g in G16}
print("面板∩BMP17:", sorted(set(G16) & set(BMP17)))
print("状态程序基因∩BMP17:", sorted({"MEF2C","HOPX","CD44"} & set(BMP17)))

def zscore(fpk, genes, ref=None):
    X = fpk[[g for g in genes if g in fpk.columns]].apply(lambda c: np.log2(pd.to_numeric(c, errors="coerce").fillna(0.0) + 1.0))
    Z = pd.DataFrame(index=X.index)
    for g in genes:
        if g in X.columns:
            if ref and g in ref:
                m, s = ref[g]
            else:
                m, s = X[g].mean(), X[g].std(ddof=1)
            Z[g] = (X[g] - m) / (s if s > 1e-9 else 1e-9)
        else:
            Z[g] = 0.0
    return Z

def our_score(fpk):
    Z = zscore(fpk, G16, ref=RT)
    return pd.Series(Z[G16].values @ W + B, index=fpk.index)

def bmp_score(fpk, ref=None):
    Z = zscore(fpk, BMP17, ref=ref)
    return pd.Series(Z[BMP17].mean(axis=1).values, index=fpk.index)

def inc_auc(y, s1, s2):
    """s1 基线, s2 增量: ΔAUC(logistic)"""
    X1 = np.c_[s1]; X2 = np.c_[s1, s2]
    m1 = LogisticRegression(max_iter=1000).fit(X1, y).predict_proba(X1)[:, 1]
    m2 = LogisticRegression(max_iter=1000).fit(X2, y).predict_proba(X2)[:, 1]
    return roc_auc_score(y, m1), roc_auc_score(y, m2)

# ---------- TARGET ----------
M = pd.read_csv(f"{BULK}/target_tall_fpkm_uq.csv", index_col=0)
clin = pd.read_csv("/home/zhh2/桌面/T-ALL20261108/01_数据盘点/target_tall_clinical.csv").set_index("TARGET USI")
samples = [s for s in M.columns if s in clin.index and pd.notna(clin.loc[s, "MRD Day 29"])]
Msub = M[samples].T
mrd = clin.loc[samples, "MRD Day 29"].astype(float)
y = (mrd >= 0.01).astype(int)
sO = our_score(Msub); sB = bmp_score(Msub)
print(f"\n===== TARGET n=265 (D29 MRD≥0.01%, n_pos={int(y.sum())}) =====")
r_om, p_om = spearmanr(sO, mrd); r_bm, p_bm = spearmanr(sB, mrd)
print(f"我们的分 vs MRD: r={r_om:.4f} P={p_om:.2e} | BMP17 vs MRD: r={r_bm:.4f} P={p_bm:.2e}")
print(f"两评分相关: r={spearmanr(sO,sB).statistic:.4f}")
aO = roc_auc_score(y, sO); aB = roc_auc_score(y, sB)
print(f"AUC(样本内): 我们={aO:.4f} | BMP17={aB:.4f}")
a1, a2 = inc_auc(y, sB.values, sO.values)
print(f"增量: BMP17基线→+我们 = {a1:.4f}→{a2:.4f} (Δ{a2-a1:+.4f})")
a3, a4 = inc_auc(y, sO.values, sB.values)
print(f"增量: 我们基线→+BMP17 = {a3:.4f}→{a4:.4f} (Δ{a4-a3:+.4f})")

# ---------- 本地锁定队列 n=47+2 ----------
lock = pd.read_csv(f"{RES}/two_cohort_47_scores_locked.csv")
f34 = pd.read_csv(f"{BULK}/guangzhou_tall_verified_34_fpkm.csv", index_col=0)
f13 = pd.read_csv(f"{BULK}/guangzhou_tall_13_fpkm.csv", index_col=0)
fnew = pd.read_csv("/home/zhh2/T-ALL/wuzhuren2026/广州妇幼儿童数据v1/fpkm/all_sample_fpkm.xls",
                   sep="\t", usecols=["Geneid","L020445-PKR-WT","WHXHM0001-A22112000048NTBMRNN","WHXHM0001-A23010100009NTBMRNN"], index_col=0).T
floc = pd.concat([f34, f13, fnew])
d19 = lock.set_index("sample")["d19_mrd"].astype(float)
d19_new = pd.Series({"L020445-PKR-WT": 29.47, "WHXHM0001-A22112000048NTBMRNN": 72.63,
                     "WHXHM0001-A23010100009NTBMRNN": np.nan})
d19 = pd.concat([d19, d19_new])
sO_loc = our_score(floc); sB_loc = bmp_score(floc)
idx = d19.dropna().index.intersection(floc.index)
print(f"\n===== 本地锁定 n={len(idx)} (D19) =====")
r_ol, p_ol = spearmanr(sO_loc[idx], d19[idx]); r_bl, p_bl = spearmanr(sB_loc[idx], d19[idx])
print(f"我们的分 vs D19: r={r_ol:.4f} P={p_ol:.2e} | BMP17 vs D19: r={r_bl:.4f} P={p_bl:.2e}")
print(f"两评分相关: r={spearmanr(sO_loc[idx],sB_loc[idx]).statistic:.4f}")
y10 = (d19[idx] >= 10).astype(int)
aO_l = roc_auc_score(y10, sO_loc[idx]); aB_l = roc_auc_score(y10, sB_loc[idx])
print(f"AUC(D19≥10%): 我们={aO_l:.4f} | BMP17={aB_l:.4f}")
a1, a2 = inc_auc(y10, sB_loc[idx].values, sO_loc[idx].values)
print(f"增量: BMP17→+我们 = {a1:.4f}→{a2:.4f} (Δ{a2-a1:+.4f})")

# ---------- GSE26713 ----------
import gzip
import sqlite3
import urllib.request
import urllib.parse
import time as _time
con = sqlite3.connect("/tmp/hgu133plus2.db/inst/extdata/hgu133plus2.sqlite")
probe2gene = {p: str(g) for p, g in con.execute("SELECT probe_id,gene_id FROM probes").fetchall()}
sym2entrez = {}
for gname in BMP17:
    try:
        url = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi?db=gene&term=" + urllib.parse.quote(f"{gname}[sym] AND human[orgn]") + "&retmode=json"
        d = json.load(urllib.request.urlopen(url, timeout=15))
        ids = d["esearchresult"]["idlist"]
        if ids:
            sym2entrez[gname] = ids[0]
    except Exception:
        pass
    _time.sleep(0.3)
entrez2sym = {v: k for k, v in sym2entrez.items()}
p2sym_bmp = {p: entrez2sym[g] for p, g in probe2gene.items() if g in entrez2sym}
print("GSE26713 BMP17 探针映射基因:", sorted(set(p2sym_bmp.values())))
with gzip.open("/tmp/GSE26713_series_matrix.txt.gz", "rt") as fh:
    lines = fh.read().split("\n")
beg = [i for i, l in enumerate(lines) if l.startswith("!series_matrix_table_begin")][0]
hdr = [x.strip('"') for x in lines[beg + 1].split("\t")[1:]]
probes = []
vals = []
for ln in lines[beg + 2:]:
    if ln.startswith("!"):
        break
    parts = ln.split("\t")
    probes.append(parts[0].strip('"'))
    vals.append([float(x) if x not in ("", "null") else np.nan for x in parts[1:]])
Gm = pd.DataFrame(vals, index=probes, columns=hdr)
scores = pd.read_csv(f"{BULK}/gse26713_scores.csv").set_index("gsm")
IMM = {"HOXA", "LMO2", "TLX3", "LYL1", "MYB"}
MAT = {"TAL1", "TLX1"}
tall_s = [s for s in hdr if s in scores.index and scores.loc[s, "normal"] == False]
imm = [s for s in tall_s if scores.loc[s, "cyto"] in IMM]
mat = [s for s in tall_s if scores.loc[s, "cyto"] in MAT]
# BMP17 评分：每基因多探针均值 → 队列内 z → 平均
Zb = pd.DataFrame(index=tall_s)
for gname in BMP17:
    ps = [p for p, s in p2sym_bmp.items() if s == gname and p in Gm.index]
    if not ps:
        Zb[gname] = 0.0
        continue
    gv = Gm.loc[ps, tall_s].mean(axis=0)
    Zb[gname] = (gv - gv.mean()) / max(gv.std(), 1e-9)
sb = Zb.mean(axis=1)
p_bmp = mannwhitneyu(sb[imm], sb[mat], alternative="two-sided").pvalue
r_cross = spearmanr(sb, scores.loc[tall_s, "score"]).statistic
print(f"\n===== GSE26713 (imm n={len(imm)} vs mat n={len(mat)}) =====")
print(f"BMP17评分 未成熟中位={sb[imm].median():.3f} vs 成熟={sb[mat].median():.3f} MW P={p_bmp:.3g}")
print(f"BMP17评分 vs 我们评分: r={r_cross:.4f}")
# 我们评分在 GSE26713 的 imm/mat P（对照）
so = scores.loc[tall_s, "score"]
p_our = mannwhitneyu(so[imm], so[mat], alternative="two-sided").pvalue
print(f"我们评分 未成熟vs成熟 MW P={p_our:.3g}（手稿 1.0e-4 量级）")
# 保存
out = {
    "overlap_panel_bmp17": sorted(set(G16) & set(BMP17)),
    "target": {"r_ours": float(r_om), "r_bmp": float(r_bm), "auc_ours": float(aO), "auc_bmp": float(aB),
               "inc_bmp_to_ours": [float(a1), float(a2)], "inc_ours_to_bmp": [float(a3), float(a4)]},
    "local": {"n": int(len(idx)), "r_ours": float(r_ol), "r_bmp": float(r_bl),
              "auc_ours": float(aO_l), "auc_bmp": float(aB_l), "inc_bmp_to_ours": [float(a1), float(a2)]},
    "gse26713": {"bmp_imm_median": float(sb[imm].median()), "bmp_mat_median": float(sb[mat].median()),
                 "bmp_p": float(p_bmp), "corr_scores": float(r_cross), "ours_p": float(p_our)},
}
json.dump(out, open(f"{RES}/r10_head_to_head_results.json", "w"), ensure_ascii=False, indent=1, default=str)
print("\nsaved r10_head_to_head_results.json")
EOF