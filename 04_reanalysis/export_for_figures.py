#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""导出图件重绘所需数据：
1) two_cohort_47_scores_locked.csv（锁定 TARGET 参数的评分）
2) nested_oof.npz（嵌套 CV 的 HGB 概率与线性评分 OOF，供 Fig2b ROC）
口径与 reanalysis_locked_model.py / r6_nested_cv.py 完全一致（种子 42）。"""
import json
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

BULK = "/home/zhh2/桌面/T-ALL20261108/03_队列验证"
RES = "/home/zhh2/桌面/T-ALL20261108/07_重分析_20261120"

P = json.load(open(f"{BULK}/tall_model_params.json"))
GENES = P["genes"]
W = np.array([P["weights_mrd"][g] for g in GENES])
B = P["intercept_b_mrd"]
REF_T = {g: (P["ref_cohorts"]["TARGET"][g]["mean"], P["ref_cohorts"]["TARGET"][g]["sd"]) for g in GENES}
DROPPED = ["STMN1", "IL32", "TC2N", "SAMD3"]
CAND = GENES + DROPPED
deg = pd.read_csv(f"{BULK}/../02_单细胞挖掘/03_deg_stem_vs_mature_clean.csv")
lf = deg.set_index("symbol")["logfoldchanges"].to_dict()
sc_dir = {g: int(np.sign(P["weights_mrd"][g])) for g in GENES}
for g in DROPPED:
    v = lf.get(g, np.nan)
    sc_dir[g] = int(np.sign(v)) if np.isfinite(v) else None

def locked(fpk):
    X = fpk[[g for g in GENES if g in fpk.columns]].apply(lambda c: np.log2(c + 1.0))
    Z = pd.DataFrame(index=X.index)
    for g in GENES:
        if g in X.columns:
            m, s = REF_T[g]
            Z[g] = (X[g] - m) / s
        else:
            Z[g] = 0.0
    return pd.Series(Z[GENES].values @ W + B, index=fpk.index)

# ---- 1) 锁定评分 CSV（图3用） ----
f34 = pd.read_csv(f"{BULK}/guangzhou_tall_verified_34_fpkm.csv", index_col=0)
f13 = pd.read_csv(f"{BULK}/guangzhou_tall_13_fpkm.csv", index_col=0)
d47 = pd.read_csv(f"{BULK}/two_cohort_47_scores.csv").set_index("sample")
lock = pd.concat([locked(f34), locked(f13)])
out = pd.DataFrame({"sample": lock.index, "cohort": d47.loc[lock.index, "cohort"].values,
                    "score": lock.values, "d19_mrd": d47.loc[lock.index, "d19_mrd"].values})
out.to_csv(f"{RES}/two_cohort_47_scores_locked.csv", index=False)
print("saved two_cohort_47_scores_locked.csv", len(out))

# ---- 2) 嵌套 CV OOF（Fig2b 用，复现 r6 的 0.7539/0.7621） ----
M = pd.read_csv(f"{BULK}/target_tall_fpkm_uq.csv", index_col=0)
clin = pd.read_csv("/home/zhh2/桌面/T-ALL20261108/01_数据盘点/target_tall_clinical.csv").set_index("TARGET USI")
clin["mrd_pos"] = (clin["MRD Day 29"].astype(float) >= 0.01).astype(int)
samples = [s for s in M.columns if s in clin.index and pd.notna(clin.loc[s, "MRD Day 29"])]
X = np.log2(M.loc[[g for g in CAND if g in M.index], samples].T.values + 1)
genes_ok = [g for g in CAND if g in M.index]
Y = clin.loc[samples, "mrd_pos"].values.astype(int)

def standardize(Xtr, Xte):
    mu = Xtr.mean(0); sd = Xtr.std(0); sd[sd < 1e-9] = 1e-9
    return (Xtr - mu) / sd, (Xte - mu) / sd

def select_genes(Z, y):
    keep = []
    for j, g in enumerate(genes_ok):
        r = spearmanr(Z[:, j], y).statistic
        if np.isfinite(r) and sc_dir.get(g) is not None and np.sign(r) == sc_dir[g]:
            keep.append(j)
    return keep

skf = StratifiedKFold(5, shuffle=True, random_state=42)
oof_h = np.full(len(Y), np.nan); oof_l = np.full(len(Y), np.nan)
for tr, te in skf.split(X, Y):
    Ztr, Zte = standardize(X[tr], X[te])
    keep = select_genes(Ztr, Y[tr])
    Ztr, Zte = Ztr[:, keep], Zte[:, keep]
    if Y[tr].sum() in (0, len(tr)):
        continue
    h = HistGradientBoostingClassifier(max_iter=200, max_leaf_nodes=8, learning_rate=0.08,
                                       l2_regularization=1.0, random_state=42)
    h.fit(Ztr, Y[tr])
    oof_h[te] = h.predict_proba(Zte)[:, 1]
    w, b = (Ztr[Y[tr] == 1].mean(0) - Ztr[Y[tr] == 0].mean(0), 0)
    hi = Ztr[Y[tr] == 1].mean(0); lo = Ztr[Y[tr] == 0].mean(0)
    w2 = hi - lo; b2 = (lo @ lo - hi @ hi) / 2
    oof_l[te] = Zte @ w2 + b2
print("nested OOF AUC: HGB=%.4f Linear=%.4f" % (roc_auc_score(Y, oof_h), roc_auc_score(Y, oof_l)))
np.savez(f"{RES}/nested_oof.npz", Y=Y, oof_hgb=oof_h, oof_linear=oof_l, samples=np.array(samples))
print("saved nested_oof.npz")
