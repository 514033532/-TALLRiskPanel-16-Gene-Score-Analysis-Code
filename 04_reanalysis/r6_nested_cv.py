#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""R6 嵌套交叉验证 + bootstrap optimism 校正（回应"方向筛选泄漏/CV乐观"）。
关键修正：原 02_train_model.py 的线性引擎 AUC 是样本内（apparent），此处给出诚实的嵌套 CV。
口径：z 标准化在每折训练集内估计并锁定；方向筛选在每折训练集内进行；HGB 超参数同手稿。"""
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
PANEL = P["genes"]
DROPPED = ["STMN1", "IL32", "TC2N", "SAMD3"]
CAND = PANEL + DROPPED
# scRNA 方向：16基因取自权重符号；4个被剔除基因从 DEG 表取 logFC 符号
deg = pd.read_csv(f"{BULK}/../02_单细胞挖掘/03_deg_stem_vs_mature_clean.csv")
lf = deg.set_index("symbol")["logfoldchanges"].to_dict()
sc_dir = {g: int(np.sign(P["weights_mrd"][g])) for g in PANEL}
for g in DROPPED:
    sc_dir[g] = int(np.sign(lf.get(g, np.nan))) if np.isfinite(lf.get(g, np.nan)) else None
print("scRNA 方向:", sc_dir)

M = pd.read_csv(f"{BULK}/target_tall_fpkm_uq.csv", index_col=0)
clin = pd.read_csv("/home/zhh2/桌面/T-ALL20261108/01_数据盘点/target_tall_clinical.csv").set_index("TARGET USI")
clin["mrd_pos"] = (clin["MRD Day 29"].astype(float) >= 0.01).astype(int)
samples = [s for s in M.columns if s in clin.index and pd.notna(clin.loc[s, "MRD Day 29"])]
X = np.log2(M.loc[[g for g in CAND if g in M.index], samples].T.values + 1)
genes_ok = [g for g in CAND if g in M.index]
Y = clin.loc[samples, "mrd_pos"].values.astype(int)
print(f"TARGET n={len(samples)} MRD+={Y.sum()} 候选基因={len(genes_ok)}")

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

def fit_hgb(Z, y):
    m = HistGradientBoostingClassifier(max_iter=200, max_leaf_nodes=8, learning_rate=0.08,
                                       l2_regularization=1.0, random_state=42)
    m.fit(Z, y)
    return m

def fit_linear(Z, y):
    hi = Z[y == 1].mean(0); lo = Z[y == 0].mean(0)
    w = hi - lo; b = (lo @ lo - hi @ hi) / 2
    return w, b

def panel_auc(Z, y, use_dir_filter):
    """在给定数据上：方向筛选(可选)→HGB与线性 5折OOF AUC + 样本内AUC。返回 oof/score 向量。"""
    skf = StratifiedKFold(5, shuffle=True, random_state=42)
    oof_h = np.full(len(y), np.nan); oof_l = np.full(len(y), np.nan)
    kept_counts = []
    for tr, te in skf.split(Z, y):
        Ztr, Zte = standardize(Z[tr], Z[te])
        if use_dir_filter:
            keep = select_genes(Ztr, y[tr]); kept_counts.append(len(keep))
        else:
            keep = list(range(Ztr.shape[1])); kept_counts.append(len(keep))
        Ztr = Ztr[:, keep]; Zte = Zte[:, keep]
        if y[tr].sum() in (0, len(tr)):
            continue
        h = fit_hgb(Ztr, y[tr]); oof_h[te] = h.predict_proba(Zte)[:, 1]
        w, b = fit_linear(Ztr, y[tr]); oof_l[te] = Zte @ w + b
    ok = np.isfinite(oof_h) & np.isfinite(oof_l)
    # 样本内（apparent）：全数据拟合后同数据预测
    Zz, _ = standardize(Z, Z)
    keep = select_genes(Zz, y) if use_dir_filter else list(range(Zz.shape[1]))
    Zh = fit_hgb(Zz[:, keep], y).predict_proba(Zz[:, keep])[:, 1]
    w, b = fit_linear(Zz[:, keep], y); Zl = Zz[:, keep] @ w + b
    out = {
        "auc_hgb_oof": roc_auc_score(y[ok], oof_h[ok]) if y[ok].sum() not in (0, ok.sum()) else np.nan,
        "auc_lin_oof": roc_auc_score(y[ok], oof_l[ok]) if y[ok].sum() not in (0, ok.sum()) else np.nan,
        "auc_hgb_apparent": roc_auc_score(y, Zh),
        "auc_lin_apparent": roc_auc_score(y, Zl),
        "kept_counts": kept_counts,
    }
    return out

print("\n===== A. 嵌套 CV（方向筛选在折内） vs 20基因不过滤 =====")
r16 = panel_auc(X, Y, use_dir_filter=True)
r20 = panel_auc(X, Y, use_dir_filter=False)
for tag, r in [("16基因_折内方向筛选", r16), ("20基因_不过滤", r20)]:
    print(f"{tag}: HGB OOF AUC={r['auc_hgb_oof']:.4f} | 线性 OOF AUC={r['auc_lin_oof']:.4f} | "
          f"HGB apparent={r['auc_hgb_apparent']:.4f} | 线性 apparent={r['auc_lin_apparent']:.4f} | 各折保留基因数={r['kept_counts']}")

print("\n===== B. Bootstrap optimism 校正（B=300）=====")
B = 300
rng = np.random.default_rng(42)
op_h = []; op_l = []
for i in range(B):
    idx = rng.integers(0, len(Y), len(Y))
    Xb, Yb = X[idx], Y[idx]
    if Yb.sum() in (0, len(Yb)):
        continue
    Zb, Zb_full = standardize(Xb, X)
    keep = select_genes(Zb, Yb)
    if not keep:
        continue
    h = fit_hgb(Zb[:, keep], Yb)
    w, b = fit_linear(Zb[:, keep], Yb)
    a_h = roc_auc_score(Yb, h.predict_proba(Zb[:, keep])[:, 1])
    f_h = roc_auc_score(Y, h.predict_proba(Zb_full[:, keep])[:, 1])
    Zl_b = Zb[:, keep] @ w + b; Zl_f = Zb_full[:, keep] @ w + b
    a_l = roc_auc_score(Yb, Zl_b); f_l = roc_auc_score(Y, Zl_f)
    op_h.append(a_h - f_h); op_l.append(a_l - f_l)
opt_h = np.mean(op_h); opt_l = np.mean(op_l)
corr_h = r16["auc_hgb_apparent"] - opt_h
corr_l = r16["auc_lin_apparent"] - opt_l
print(f"optimism 均值: HGB={opt_h:.4f}  线性={opt_l:.4f}")
print(f"optimism 校正 AUC: HGB={corr_h:.4f}  线性={corr_l:.4f}")
print(f"(对照：手稿报告 HGB CV 0.751 / 线性 0.772；本脚本 apparent 线性={r16['auc_lin_apparent']:.4f})")

json.dump({"nested_16": r16, "nested_20": r20,
           "optimism": {"hgb": round(float(opt_h), 4), "linear": round(float(opt_l), 4),
                        "corrected_hgb": round(float(corr_h), 4), "corrected_linear": round(float(corr_l), 4)},
           "note": "线性引擎手稿'CV' AUC 0.772 实为样本内 apparent；嵌套 OOF 见 nested_16.auc_lin_oof"},
          open(f"{RES}/r6_results.json", "w"), ensure_ascii=False, indent=1, default=str)
print("saved r6_results.json")
