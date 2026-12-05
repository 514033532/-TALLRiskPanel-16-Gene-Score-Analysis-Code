#!/usr/bin/env python3
"""In-silico cohort-shift experiment (说明书对比实验, repeated with seeds):
Simulated platform shift on held-out TARGET subset. Compare 3 standardization modes:
  A) global pooled z-score (train+test pooled)
  B) target-cohort adaptive z-score (each cohort own params)  <- claimed method
  C) reference-cohort z-score (test uses train params, no drift check)
Technical effect: adaptive per-cohort standardization keeps AUC stable under shift;
naive modes degrade. 10 repeats per shift level, mean±SD reported.
"""
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

BULK = "/home/zhh2/桌面/T-ALL20261108/03_队列验证"
M = pd.read_csv(f"{BULK}/target_tall_fpkm_uq.csv", index_col=0)
clin = pd.read_csv("/home/zhh2/桌面/T-ALL20261108/01_数据盘点/target_tall_clinical.csv").set_index("TARGET USI")
clin["mrd_pos"] = (clin["MRD Day 29"].astype(float) >= 0.01).astype(int)
samples = [s for s in M.columns if s in clin.index and pd.notna(clin.loc[s, "MRD Day 29"])]
Y = clin.loc[samples, "mrd_pos"].values.astype(int)
panel = json.load(open(f"{BULK}/panel_genes.json"))["genes"]
X = np.log2(M.loc[panel, samples].T.values + 1)

shifts = [0.0, 0.5, 1.0, 2.0, 3.0]
repeats = 10
rows = []
for rep in range(repeats):
    rng = np.random.default_rng(100 + rep)
    pos = np.where(Y == 1)[0]; neg = np.where(Y == 0)[0]
    te_pos = rng.choice(pos, size=max(3, int(0.2 * len(pos))), replace=False)
    te_neg = rng.choice(neg, size=int(0.2 * len(neg)), replace=False)
    te = np.sort(np.concatenate([te_pos, te_neg])); tr = np.setdiff1d(np.arange(len(Y)), te)
    Xtr, Ytr, Xte, Yte = X[tr], Y[tr], X[te], Y[te]
    for k in shifts:
        factor = 1 + k * 0.35 * rng.standard_normal(X.shape[1])
        offset = k * 0.8 * rng.standard_normal(X.shape[1])
        Xte_s = Xte * factor + offset
        # A: global pooled
        mu_p, sd_p = np.vstack([Xtr, Xte_s]).mean(0), np.vstack([Xtr, Xte_s]).std(0)
        Ztr = (Xtr - mu_p) / np.maximum(sd_p, 1e-12)
        Zte = (Xte_s - mu_p) / np.maximum(sd_p, 1e-12)
        hgb = HistGradientBoostingClassifier(max_iter=200, max_leaf_nodes=8, learning_rate=0.08, random_state=42)
        hgb.fit(Ztr, Ytr); aucA = roc_auc_score(Yte, hgb.predict_proba(Zte)[:, 1])
        # B: target-cohort adaptive
        mu_t, sd_t = Xtr.mean(0), Xtr.std(0); mu_e, sd_e = Xte_s.mean(0), Xte_s.std(0)
        Ztr = (Xtr - mu_t) / np.maximum(sd_t, 1e-12); Zte = (Xte_s - mu_e) / np.maximum(sd_e, 1e-12)
        hgb = HistGradientBoostingClassifier(max_iter=200, max_leaf_nodes=8, learning_rate=0.08, random_state=42)
        hgb.fit(Ztr, Ytr); aucB = roc_auc_score(Yte, hgb.predict_proba(Zte)[:, 1])
        # C: reference-cohort (train params applied to shifted test)
        Ztr = (Xtr - mu_t) / np.maximum(sd_t, 1e-12); Zte = (Xte_s - mu_t) / np.maximum(sd_t, 1e-12)
        hgb = HistGradientBoostingClassifier(max_iter=200, max_leaf_nodes=8, learning_rate=0.08, random_state=42)
        hgb.fit(Ztr, Ytr); aucC = roc_auc_score(Yte, hgb.predict_proba(Zte)[:, 1])
        rows.append(dict(rep=rep, shift=k, A_global_pooled=aucA, B_adaptive_target=aucB, C_reference_cohort=aucC))

df = pd.DataFrame(rows)
summary = df.groupby("shift")[["A_global_pooled", "B_adaptive_target", "C_reference_cohort"]].agg(["mean", "std"]).round(4)
print(summary.to_string(), flush=True)
df.to_csv(f"{BULK}/batch_shift_simulation.csv", index=False)
summary.to_csv(f"{BULK}/batch_shift_simulation_summary.csv")
print("saved", flush=True)
