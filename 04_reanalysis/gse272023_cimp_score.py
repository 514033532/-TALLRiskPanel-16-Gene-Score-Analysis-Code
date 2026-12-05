#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GSE272023 (NOPHO pediatric T-ALL RNA-seq, Schäfer Hackenhaar et al. Blood 2025) CIMP 构念检验
评分口径: 队列内部 z 标准化 (per-gene z across the 108 TALL samples) × TARGET 锁定权重 + 截距
CIMP 标签来源: GEO GSE272023 series matrix (!Sample_characteristics_ch1: "cimp subgroup")
数据来源: GSE272023_MatrixRNAseqVSTcountsFilted.txt.gz (GEO 下载, VST 计数)
2026-12-05 补写（复现 2026-11-21 的分析结果 gse272023_cimp_results.json）
"""
import gzip, json
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

D = "/home/zhh2/桌面/T-ALL20261108/07_重分析_20261120/GSE272023"
ROOT = "/home/zhh2/桌面/T-ALL20261108"

# ---- 1. 标签 (GEO series matrix) ----
labels = json.load(open(f"{D}/gse272023_cimp_labels.json"))
samples = sorted(labels.keys())
print(f"TALL 样本数: {len(samples)} | CIMP low={sum(v=='CIMP low' for v in labels.values())} high={sum(v=='CIMP high' for v in labels.values())}")

# ---- 2. 表达矩阵 (VST) ----
ensg2sym = json.load(open(f"{ROOT}/02_单细胞挖掘/ensg_symbol_v44.json"))
P = json.load(open(f"{ROOT}/03_队列验证/tall_model_params.json"))
GENES = P["genes"]
W = np.array([P["weights_mrd"][g] for g in GENES])
B = P["intercept_b_mrd"]

# Ensembl -> symbol 反向映射 (取第一个匹配)
sym2ensg = {}
for e, v in ensg2sym.items():
    s = v[0] if isinstance(v, list) else v
    if s not in sym2ensg:
        sym2ensg[s] = e
print("面板基因 Ensembl 映射:", {g: sym2ensg.get(g, "MISSING") for g in GENES})

df = pd.read_csv(f"{D}/GSE272023_MatrixRNAseqVSTcountsFilted.txt.gz", sep="\t", index_col=0)
df.columns = [c.strip('"') for c in df.columns]
df = df[samples]  # 仅 108 例 TALL
print("矩阵: ", df.shape)

# ---- 3. 队列内部 z 标准化 + 锁定权重评分 ----
Z = pd.DataFrame(index=df.columns)
rows = []
for g, w in zip(GENES, W):
    e = sym2ensg.get(g)
    if e is None or e not in df.index:
        rows.append({"gene": g, "low_high_diff": np.nan, "P": np.nan, "与面板方向一致": None})
        Z[g] = 0.0
        continue
    v = df.loc[e].astype(float)
    z = (v - v.mean()) / max(v.std(), 1e-9)
    Z[g] = z
    lo = z[[s for s in z.index if labels[s] == "CIMP low"]]
    hi = z[[s for s in z.index if labels[s] == "CIMP high"]]
    p = mannwhitneyu(lo, hi, alternative="two-sided").pvalue
    d = lo.mean() - hi.mean()
    rows.append({"gene": g, "low_high_diff": round(float(d), 4), "P": round(float(p), 4),
                 "与面板方向一致": bool(np.sign(d) == np.sign(w)) if d != 0 else False})
    print(f"  {g}: low-high diff={d:+.3f} P={p:.4f} 一致={np.sign(d)==np.sign(w)}")

# 注: 队列内部 z 标准化会整体平移评分, 截距 b 为 TARGET 参考尺度训练值, 此处按原分析口径省略
# (S = Z@W; 平移常数不影响组间检验与中位数之差; 与 2026-11-21 分析及手稿 -3.14/-0.16 一致)
S = (Z[GENES] @ W)
low_mask = [s for s in S.index if labels[s] == "CIMP low"]
high_mask = [s for s in S.index if labels[s] == "CIMP high"]
mlo, mhi = S[low_mask].median(), S[high_mask].median()
p = mannwhitneyu(S[low_mask], S[high_mask], alternative="two-sided").pvalue
print(f"\n评分: CIMP low 中位={mlo:.4f} (n={len(low_mask)}) | CIMP high 中位={mhi:.4f} (n={len(high_mask)}) | MW P={p:.4e}")
print(f"参照 gse272023_cimp_results.json: low=-3.1387 high=-0.1566 P=4.9544e-4")

out = {
    "cimp_low_n": len(low_mask), "cimp_high_n": len(high_mask),
    "median_low": float(mlo), "median_high": float(mhi), "mw_p": float(p), "genes": rows,
}
json.dump(out, open(f"{D}/gse272023_cimp_results_reproduced.json", "w"), indent=1)
print("saved gse272023_cimp_results_reproduced.json")
