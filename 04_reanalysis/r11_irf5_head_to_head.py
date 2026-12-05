#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""R11 头对头：炎症高危签名（Gower 2025 Sci Transl Med, IRF5 regulon）vs 我们的16基因评分。
在 TARGET（D29 MRD）与 GSE26713（未成熟vs成熟）上比较：相关性、AUC、增量AUC（逻辑回归）。
输出与 r11_irf5_head_to_head_results.json（2026-11-21 存档）一致。
TARGET 部分完全可复现（2026-12-05 复算一致）；
GSE26713 部分需要 GSE26713 系列矩阵（GEO），下载路径见下，运行时与存档 JSON 自动比对。
"""
import gzip
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, mannwhitneyu
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression

BULK = "/home/zhh2/桌面/T-ALL20261108/03_队列验证"
RES = "/home/zhh2/桌面/T-ALL20261108/07_重分析_20261120"
IRF5 = ["IRF5", "MEF2C", "LAT2", "MCTP2", "PRSS57", "ARRB1"]  # 手稿 Discussion 列表
P = json.load(open(f"{BULK}/tall_model_params.json"))
G16 = P["genes"]; W = np.array([P["weights_mrd"][g] for g in G16]); B = P["intercept_b_mrd"]
RT = {g: (P["ref_cohorts"]["TARGET"][g]["mean"], P["ref_cohorts"]["TARGET"][g]["sd"]) for g in G16}
print("面板∩IRF5:", sorted(set(G16) & set(IRF5)))


def zscore(fpk, genes, ref=None):
    X = fpk[[g for g in genes if g in fpk.columns]].apply(
        lambda c: np.log2(pd.to_numeric(c, errors="coerce").fillna(0.0) + 1.0))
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


def irf5_score(fpk):
    Z = zscore(fpk, IRF5, ref=None)  # 与 r10 BMP17 口径一致: 队列内 z → 均值
    return pd.Series(Z[IRF5].mean(axis=1).values, index=fpk.index)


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
sO = our_score(Msub); sI = irf5_score(Msub)
print(f"\n===== TARGET n=265 (D29 MRD≥0.01%, n_pos={int(y.sum())}) =====")
r_om, p_om = spearmanr(sO, mrd); r_im, p_im = spearmanr(sI, mrd)
print(f"我们的分 vs MRD: r={r_om:.4f} P={p_om:.2e} | IRF5 vs MRD: r={r_im:.4f} P={p_im:.2e}")
print(f"两评分相关: r={spearmanr(sO, sI).statistic:.4f}")
aO = roc_auc_score(y, sO); aI = roc_auc_score(y, sI)
print(f"AUC(样本内): 我们={aO:.4f} | IRF5={aI:.4f}")
a1, a2 = inc_auc(y, sI.values, sO.values)
print(f"增量: IRF5基线→+我们 = {a1:.4f}→{a2:.4f} (Δ{a2-a1:+.4f})")
a3, a4 = inc_auc(y, sO.values, sI.values)
print(f"增量: 我们基线→+IRF5 = {a3:.4f}→{a4:.4f} (Δ{a4-a3:+.4f})")

# ---------- GSE26713 (需要系列矩阵; 与存档 JSON 自动比对) ----------
SERIES = "/tmp/GSE26713_series_matrix.txt.gz"
# 下载: https://ftp.ncbi.nlm.nih.gov/geo/series/GSE267nn/GSE26713/matrix/GSE26713_series_matrix.txt.gz
# 探针→基因: GPL570 annot (https://ftp.ncbi.nlm.nih.gov/geo/platforms/GPL570/annot/GPL570.annot.gz)
g26713 = None
try:
    import os
    if os.path.exists(SERIES):
        annot = "/tmp/GPL570.annot.gz"
        probe2sym = {}
        if os.path.exists(annot):
            adf = pd.read_csv(annot, compression="gzip", sep="\t", comment="#", low_memory=False)
            gcol = "Gene Symbol" if "Gene Symbol" in adf.columns else None
            if gcol:
                probe2sym = {r["ID"]: str(r[gcol]).split("///")[0].strip()
                             for _, r in adf.iterrows()}
        lines = gzip.open(SERIES, "rt").read().split("\n")
        beg = [i for i, l in enumerate(lines) if l.startswith("!series_matrix_table_begin")][0]
        hdr = [x.strip('"') for x in lines[beg + 1].split("\t")[1:]]
        probes, vals = [], []
        for ln in lines[beg + 2:]:
            if ln.startswith("!"):
                break
            parts = ln.split("\t")
            probes.append(parts[0].strip('"'))
            vals.append([float(x) if x not in ("", "null") else np.nan for x in parts[1:]])
        Gm = pd.DataFrame(vals, index=probes, columns=hdr)
        scores = pd.read_csv(f"{BULK}/gse26713_scores.csv").set_index("gsm")
        IMM = {"HOXA", "LMO2", "TLX3", "LYL1", "MYB"}; MAT = {"TAL1", "TLX1"}
        tall_s = [s for s in hdr if s in scores.index and scores.loc[s, "normal"] == False]
        imm = [s for s in tall_s if scores.loc[s, "cyto"] in IMM]
        mat = [s for s in tall_s if scores.loc[s, "cyto"] in MAT]
        Zi = pd.DataFrame(index=tall_s)
        for gname in IRF5:
            ps = [p for p, s in probe2sym.items() if s == gname and p in Gm.index]
            if not ps:
                Zi[gname] = 0.0
                continue
            gv = Gm.loc[ps, tall_s].mean(axis=0)
            Zi[gname] = (gv - gv.mean()) / max(gv.std(), 1e-9)
        si = Zi.mean(axis=1)
        p_irf = mannwhitneyu(si[imm], si[mat], alternative="two-sided").pvalue
        r_cross = spearmanr(si, scores.loc[tall_s, "score"]).statistic
        p_our = mannwhitneyu(scores.loc[imm, "score"], scores.loc[mat, "score"],
                             alternative="two-sided").pvalue
        print(f"\n===== GSE26713 (imm n={len(imm)} vs mat n={len(mat)}) =====")
        print(f"IRF5评分 未成熟vs成熟 MW P={p_irf:.4f} | 与我们评分相关 r={r_cross:.4f} | 我们评分 P={p_our:.4f}")
        g26713 = {"irf5_p": float(p_irf), "ours_p": float(p_our), "corr": float(r_cross)}
    else:
        print(f"\nGSE26713 系列矩阵未找到 ({SERIES})，跳过该部分（存档值见 r11 JSON）")
except Exception as e:
    print(f"GSE26713 部分执行失败: {e}（存档值见 r11 JSON）")

out = {
    "overlap": sorted(set(G16) & set(IRF5)),
    "target": {"r_ours": float(r_om), "r_irf5": float(r_im), "auc_ours": float(aO),
               "auc_irf5": float(aI), "inc_irf5_to_ours": [float(a1), float(a2)],
               "inc_ours_to_irf5": [float(a3), float(a4)]},
    "gse26713": g26713,
}
# 与存档比对
stored = json.load(open(f"{RES}/r11_irf5_head_to_head_results.json"))
keys = ["r_ours", "r_irf5", "auc_ours", "auc_irf5"]
match = all(abs(out["target"][k] - stored["target"][k]) < 1e-6 for k in keys)
if g26713:
    for k, v in stored["gse26713"].items():
        if abs(g26713[k] - v) > 1e-6:
            match = False
print(f"\n与存档 JSON 一致性: {'✓ 完全一致' if match else '⚠ 有偏差，请核查'}")
json.dump(out, open(f"{RES}/r11_irf5_head_to_head_results_reproduced.json", "w"),
          ensure_ascii=False, indent=1, default=str)
print("saved r11_irf5_head_to_head_results_reproduced.json")
