#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""R4 敏感性：严格排除 NK_sig>2 后重算恶性注释→状态→16基因方向一致性（回应 DA C1）。"""
import json
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.stats import mannwhitneyu

OUT = "/home/zhh2/桌面/T-ALL20261108/02_单细胞挖掘"
RES = "/home/zhh2/桌面/T-ALL20261108/07_重分析_20261120"

a = sc.read_h5ad(f"{OUT}/gse161895_states.h5ad")
s = a.obs

def annotate(nk_cut):
    if nk_cut is None:
        return s["malignant"].values.copy()
    return (
        s["is_patient"]
        & (s["T_sig"] > 0.3)
        & ~(s["B_sig"] > 1.5)
        & ~(s["Mono_sig"] > 2.0)
        & ~(s["RBC_sig"] > 2.0)
        & ~(s["NK_sig"] > nk_cut)
    ).values

stem_genes = ["CD34","KIT","MEF2C","MEIS1","SPINK2","HOPX","DNTT","FLT3","LMO2","HHEX",
              "MLLT3","EPOR","CRHBP","LAT2","ID2","TAL1","LYL1","RUNX1","ERG","GATA2",
              "MKI67","TOP2A","HES1","NOTCH3","DTX1","MYC","PIM1","CCND3","SOX4","CD44"]
mature_genes = ["LGALS9","CD4","CD8A","CD8B","CD2","CD3E","IL7R","CCR7","SELL","CD6",
                "LAT","TRBC1","TRAC","CD52","RORA","BCL2","LST1","COTL1","RCSD1"]

sym_to_idx = {}
for g, sy in zip(a.var_names, a.var["symbol"]):
    if sy not in sym_to_idx:
        sym_to_idx[sy] = g
idx_of = {g: i for i, g in enumerate(a.var_names)}

def score(genes):
    ix = [idx_of[sym_to_idx[g]] for g in genes if g in sym_to_idx]
    return np.asarray(a.X[:, ix].mean(axis=1)).ravel()

def zc(v):
    return (v - v.mean()) / max(v.std(), 1e-9)

stem_raw = score(stem_genes)
mat_raw = score(mature_genes)

P = json.load(open(f"{OUT}/../03_队列验证/tall_model_params.json"))
PANEL = P["genes"]
W = np.array([P["weights_mrd"][g] for g in PANEL])  # 符号=scRNA 方向

results = {}
for tag, nk in [("原注释", None), ("严格排除NK_sig>2", 2.0), ("更严NK_sig>1.5", 1.5)]:
    mal = annotate(nk)
    n_mal = int(mal.sum())
    sub = a[mal]
    stem = zc(stem_raw[mal]); mat = zc(mat_raw[mal])
    ratio = stem - mat
    q = np.quantile(ratio, [0.35, 0.65])
    st = np.where(ratio <= q[0], "mature", np.where(ratio >= q[1], "stem_like", "middle"))
    cnt = pd.Series(st).value_counts().to_dict()
    # 16 基因方向一致性：每基因 stem vs mature 的均值差与 Wilcoxon
    rows = []
    for g, w in zip(PANEL, W):
        v = np.asarray(a.X[mal, idx_of[sym_to_idx[g]]]).ravel()
        m_s = v[st == "stem_like"].mean(); m_m = v[st == "mature"].mean()
        d = m_s - m_m
        p = mannwhitneyu(v[st == "stem_like"], v[st == "mature"], alternative="two-sided").pvalue
        rows.append([g, round(m_s, 3), round(m_m, 3), round(d, 3), p, np.sign(d) == np.sign(w)])
    df = pd.DataFrame(rows, columns=["gene", "stem_mean", "mature_mean", "diff", "P", "dir_matches_original"])
    n_match = int(df["dir_matches_original"].sum())
    print(f"[{tag}] 恶性细胞={n_mal} 状态={cnt} | 16基因方向一致 {n_match}/16")
    if tag != "原注释":
        print(df[~df["dir_matches_original"]][["gene", "diff", "P"]].to_string(index=False))
    results[tag] = {"n_malignant": n_mal, "states": cnt,
                    "panel_dir_match": n_match,
                    "genes_flipped": df[~df["dir_matches_original"]]["gene"].tolist()}
json.dump(results, open(f"{RES}/r4_results.json", "w"), ensure_ascii=False, indent=1, default=str)
print("saved r4_results.json")
