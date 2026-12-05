#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""R9 GSE26713：全部 16 基因的未成熟 vs 成熟亚型方向表（回应"只报 6/16 的选择性报告"）。
口径与 06b 一致：多探针取均值；T-ALL 样本内 z；权重/截距取 tall_model_params（线性引擎）。"""
import gzip
import json
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, spearmanr

RES = "/home/zhh2/桌面/T-ALL20261108/07_重分析_20261120"
P = json.load(open("/home/zhh2/桌面/T-ALL20261108/03_队列验证/tall_model_params.json"))
GENES = P["genes"]
W = np.array([P["weights_mrd"][g] for g in GENES])
B = P["intercept_b_mrd"]
p2s = json.load(open("/tmp/probe2symbol_16genes.json"))  # probe -> symbol

# ---- 解析系列矩阵 ----
lines = []
with gzip.open("/tmp/GSE26713_series_matrix.txt.gz", "rt") as f:
    started = False
    for line in f:
        if line.startswith("!series_matrix_table_begin"):
            started = True
            continue
        if line.startswith("!series_matrix_table_end"):
            break
        if started:
            lines.append(line.rstrip("\n"))
header = [s.strip('"') for s in lines[0].split("\t")[1:]]  # GSM 列
probes = []
vals = []
for ln in lines[1:]:
    parts = ln.split("\t")
    probes.append(parts[0].strip('"'))
    vals.append([float(x) if x not in ("", "null") else np.nan for x in parts[1:]])
M = pd.DataFrame(vals, index=probes, columns=header)
print("matrix:", M.shape)

scores = pd.read_csv("/home/zhh2/桌面/T-ALL20261108/03_队列验证/gse26713_scores.csv").set_index("gsm")
cyto = scores["cyto"]
stored = scores["score"]

IMM = {"HOXA", "LMO2", "TLX3", "LYL1", "MYB"}
MAT = {"TAL1", "TLX1"}
tall_samples = [s for s in header if s in scores.index and cyto.get(s, "") not in ("BM",) and scores.loc[s, "normal"] == False]
imm = [s for s in tall_samples if cyto.get(s) in IMM]
mat = [s for s in tall_samples if cyto.get(s) in MAT]
print(f"T-ALL={len(tall_samples)} 未成熟={len(imm)} 成熟={len(mat)}")

rows = []
Z = pd.DataFrame(index=tall_samples)
for g, w in zip(GENES, W):
    ps = [p for p, s in p2s.items() if s == g and p in M.index]
    if not ps:
        rows.append([g, 0, np.nan, np.nan, np.nan, np.nan, False, "无探针"])
        Z[g] = 0.0
        continue
    gv = M.loc[ps, tall_samples].mean(axis=0)
    z = (gv - gv.mean()) / max(gv.std(), 1e-9)
    Z[g] = z
    mi, mm_ = z[imm].mean(), z[mat].mean()
    p = mannwhitneyu(z[imm], z[mat], alternative="two-sided").pvalue
    d = mi - mm_
    match = np.sign(d) == np.sign(w) if d != 0 else False
    rows.append([g, len(ps), round(mi, 3), round(mm_, 3), round(d, 3), p, bool(match), ""])

df = pd.DataFrame(rows, columns=["gene", "n_probes", "immature_mean_z", "mature_mean_z", "diff", "P", "方向与面板一致", "note"])
print(df.to_string(index=False))
print(f"\n方向一致: {df['方向与面板一致'].sum()}/{len(GENES)}  | 显著(P<0.05): {(df['P']<0.05).sum()}")

# 线性评分复核（与存储 score 对比 + 未成熟 vs 成熟检验）
S = (Z[GENES] @ W) + B
r = spearmanr(S, stored.reindex(tall_samples)).statistic
p_im = mannwhitneyu(S[imm], S[mat], alternative="two-sided").pvalue
print(f"\n本脚本评分 vs 存储score: Spearman r={r:.4f}")
print(f"未成熟 vs 成熟 评分: MW P={p_im:.3g}（手稿 P=5.8e-5；未成熟中位 {S[imm].median():.3f} vs 成熟 {S[mat].median():.3f}）")

df.to_csv(f"{RES}/r9_gse26713_gene_table.csv", index=False)
Z.to_csv(f"{RES}/r9_gse26713_gene_z.csv")
json.dump({"imm_n": len(imm), "mat_n": len(mat), "n_match": int(df['方向与面板一致'].sum()),
           "n_sig": int((df['P'] < 0.05).sum()), "score_MW_P": float(p_im),
           "score_r_vs_stored": float(r)},
          open(f"{RES}/r9_results.json", "w"), indent=1)
print("saved r9 outputs")
