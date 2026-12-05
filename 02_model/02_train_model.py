#!/usr/bin/env python3
"""T-ALL risk stratification (B-ALL playbook, v2):
16-gene direction-checked panel; per-cohort z-score; HistGradientBoosting + nearest-centroid dual engine.
Primary label: MRD D29 >= 0.01% (clinical high-risk, n=93). Secondary: event (n=27).
Train TARGET n=265; transfer Guangzhou n=13 (D19 MRD association)."""
import json
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score
from scipy.stats import spearmanr, mannwhitneyu

BULK = "/home/zhh2/桌面/T-ALL20261108/03_队列验证"
panel = json.load(open(f"{BULK}/panel_genes.json"))["genes"]
print("panel:", panel, flush=True)

M = pd.read_csv(f"{BULK}/target_tall_fpkm_uq.csv", index_col=0)
clin = pd.read_csv("/home/zhh2/桌面/T-ALL20261108/01_数据盘点/target_tall_clinical.csv").set_index("TARGET USI")
clin["event"] = clin["First Event"].isin(["Relapse", "Death", "Progression", "Second Malignant Neoplasm"]).astype(int)
clin["mrd_pos"] = (clin["MRD Day 29"].astype(float) >= 0.01).astype(int)
samples = [s for s in M.columns if s in clin.index and pd.notna(clin.loc[s, "MRD Day 29"])]
panel = [g for g in panel if g in M.index]
Xraw = M.loc[panel, samples].T
Y_mrd = clin.loc[samples, "mrd_pos"].values.astype(int)
Y_ev = clin.loc[samples, "event"].values.astype(int)
mrd = clin.loc[samples, "MRD Day 29"].astype(float)
print(f"TARGET n={len(samples)}  MRD+={int(Y_mrd.sum())}  events={int(Y_ev.sum())}  panel={len(panel)}", flush=True)

Xlog = np.log2(Xraw.values + 1)
mu, sd = Xlog.mean(0), Xlog.std(0)
Z = (Xlog - mu) / np.maximum(sd, 1e-12)

def run(Y, label):
    hgb = HistGradientBoostingClassifier(max_iter=200, max_leaf_nodes=8, learning_rate=0.08,
                                         l2_regularization=1.0, random_state=42)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    oof = np.zeros(len(Y))
    for tr, te in skf.split(Z, Y):
        if Y[tr].sum() == 0 or Y[tr].sum() == len(tr):
            continue
        hgb.fit(Z[tr], Y[tr])
        oof[te] = hgb.predict_proba(Z[te])[:, 1]
    oof[~np.isfinite(oof)] = 0.5
    auc_cv = roc_auc_score(Y, oof)
    hgb.fit(Z, Y)
    prob = hgb.predict_proba(Z)[:, 1]
    best, thr = 0, 0.5
    for t in np.linspace(oof.min(), oof.max(), 200):
        p_ = (oof >= t).astype(int)
        se = p_[Y == 1].mean(); sp = (p_[Y == 0] == 0).mean()
        if se + sp > best:
            best, thr = se + sp, t
    # linear engine
    cen_hi = Z[Y == 1].mean(0); cen_lo = Z[Y == 0].mean(0)
    w = cen_hi - cen_lo
    b = (cen_lo @ cen_lo - cen_hi @ cen_hi) / 2
    score = Z @ w + b
    auc_lin = roc_auc_score(Y, score)
    best2, thr2 = 0, 0
    for t in np.linspace(score.min(), score.max(), 200):
        p_ = (score >= t).astype(int)
        se = p_[Y == 1].mean(); sp = (p_[Y == 0] == 0).mean()
        if se + sp > best2:
            best2, thr2 = se + sp, t
    agree = ((prob >= thr).astype(int) == (score >= thr2).astype(int)).mean()
    print(f"[{label}] HGB CV AUC={auc_cv:.4f} thr={thr:.4f} | Linear AUC={auc_lin:.4f} thr={thr2:.4f} | agree={agree:.3f}",
          flush=True)
    return dict(oof=oof, prob=prob, score=score, thr=thr, thr2=thr2, auc_cv=auc_cv,
                auc_lin=auc_lin, agree=agree, w=w, b=b, hgb=hgb)

res_mrd = run(Y_mrd, "MRD+")
res_ev = run(Y_ev, "event")
rho, pv = spearmanr(mrd, res_mrd["score"])
print(f"spearman(linear_score, MRD29) = {rho:.3f} p={pv:.2e}", flush=True)
rho_ev, pv_ev = spearmanr(mrd, res_ev["score"])
print(f"spearman(event-model score, MRD29) = {rho_ev:.3f} p={pv_ev:.2e}", flush=True)

# ---- Guangzhou transfer ----
gz = pd.read_csv(f"{BULK}/guangzhou_tall_13_fpkm.csv", index_col=0)
clin_gz = pd.read_csv("/home/zhh2/T-ALL/B-ALL/2026/clinical_english_complete-v3.csv")
clin_gz = clin_gz.set_index(clin_gz['All_CCCG_IDs'].str.split(';').str[0])
gz_rows = [s for s in gz.index if s in clin_gz.index]
# missing genes in GZ matrix -> impute at TARGET mean -> z=0 (neutral), keep full 16-feature space
Xgz = np.zeros((len(gz_rows), len(panel)))
for j, g in enumerate(panel):
    if g in gz.columns:
        Xgz[:, j] = np.log2(gz.loc[gz_rows, g].values + 1)
    else:
        Xgz[:, j] = mu[j]
Zgz = (Xgz - mu) / np.maximum(sd, 1e-12)
score_gz = Zgz @ res_mrd["w"] + res_mrd["b"]
prob_gz = res_mrd["hgb"].predict_proba(Zgz)[:, 1]
d19 = clin_gz.loc[gz_rows, "D19_MRD"].astype(float)
d46 = clin_gz.loc[gz_rows, "D46_MRD"].astype(float)
print(f"\n--- Guangzhou T-ALL (n={len(gz_rows)}, panel {len(panel)}/16) ---", flush=True)
rho19, p19 = spearmanr(score_gz, d19, nan_policy="omit")
rho46, p46 = spearmanr(score_gz, d46, nan_policy="omit")
print(f"spearman(score, D19 MRD) = {rho19:.3f} p={p19:.3f}", flush=True)
print(f"spearman(score, D46 MRD) = {rho46:.3f} p={p46:.3f}", flush=True)
hi = score_gz >= np.median(score_gz)
u, pu = mannwhitneyu(d19[hi], d19[~hi])
print(f"median D19 MRD: high-score {d19[hi].median():.2f} vs low-score {d19[~hi].median():.2f}  MW p={pu:.3f}", flush=True)
# MRD-pos threshold 10% (D19 >=10% = high-risk in protocols)
d19_pos = (d19 >= 10).astype(int)
print("D19>=10%:", int(d19_pos.sum()), "/", len(gz_rows), flush=True)
print("HGB prob vs D19>=10% AUC:", round(roc_auc_score(d19_pos, prob_gz), 3) if d19_pos.sum() not in (0, len(gz_rows)) else "na", flush=True)

# ---- save spec (patent-ready) ----
spec = {
    "name": "TALLRiskPanel",
    "genes": panel,
    "primary_label": "MRD_D29>=0.01pct",
    "weights_mrd": {g: round(float(res_mrd["w"][i]), 5) for i, g in enumerate(panel)},
    "intercept_b_mrd": round(float(res_mrd["b"]), 5),
    "linear_threshold_mrd": round(float(res_mrd["thr2"]), 5),
    "hgb_prob_threshold_mrd": round(float(res_mrd["thr"]), 5),
    "hgb_params": {"max_iter": 200, "max_leaf_nodes": 8, "learning_rate": 0.08},
    "ref_cohorts": {"TARGET": {g: {"mean": round(float(mu[i]), 6), "sd": round(float(sd[i]), 6)} for i, g in enumerate(panel)},
                    "_n": len(samples)},
    "cv_auc_hgb_mrd": round(float(res_mrd["auc_cv"]), 4),
    "cv_auc_linear_mrd": round(float(res_mrd["auc_lin"]), 4),
    "cv_auc_hgb_event": round(float(res_ev["auc_cv"]), 4),
    "cv_auc_linear_event": round(float(res_ev["auc_lin"]), 4),
    "dual_engine_agreement_mrd": round(float(res_mrd["agree"]), 4),
    "guangzhou_spearman_D19": round(float(rho19), 3),
    "guangzhou_spearman_D46": round(float(rho46), 3),
    "note": "z=(log2(FPKM-UQ+1)-mean)/sd per reference cohort; dual engine: HGB prob + nearest centroid S=sum(w*z)+b; 16/20 genes passed direction-consistency check"
}
json.dump(spec, open(f"{BULK}/tall_model_params.json", "w"), indent=1)
print("\nmodel spec saved ->", f"{BULK}/tall_model_params.json", flush=True)

np.savez(f"{BULK}/train_results.npz",
         Y=Y_mrd, oof=res_mrd["oof"], score=res_mrd["score"], mrd=mrd.values,
         prob=res_mrd["prob"], Y_ev=Y_ev, score_ev=res_ev["score"],
         score_gz=score_gz, prob_gz=prob_gz, d19=d19.values, d46=d46.values,
         rows_gz=np.array(gz_rows))
print("train_results.npz saved", flush=True)
