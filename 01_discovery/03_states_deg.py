#!/usr/bin/env python3
"""GSE161895: identify stem-like (more malignant) vs mature (ordinary malignant) states
within malignant T blasts, then DEG -> candidate panel (avoidance-filtered)."""
import json
import numpy as np
import pandas as pd
import scanpy as sc

OUT = "/home/zhh2/桌面/T-ALL20261108/02_单细胞挖掘"
adata = sc.read_h5ad(f"{OUT}/gse161895_annotated.h5ad")
mal = adata.obs["malignant"].values
print("malignant:", mal.sum(), flush=True)

gene_to_idx = {g: i for i, g in enumerate(adata.var_names)}
sym_of = adata.var["symbol"]
# index genes by symbol (first occurrence)
sym_to_idx = {}
for g, s in zip(adata.var_names, sym_of):
    if s not in sym_to_idx:
        sym_to_idx[s] = g

def score(genes):
    idx = [sym_to_idx[g] for g in genes if g in sym_to_idx]
    idx = [gene_to_idx[g] for g in idx]
    if not idx:
        return np.zeros(adata.n_obs)
    return np.asarray(adata.X[:, idx].mean(axis=1)).ravel()

def zscore_col(v):
    return (v - v.mean()) / max(v.std(), 1e-9)

# ---- state programs (ETP/stem-like vs mature T cell), anchored on Anand 2021 + ETP literature ----
stem_genes = ["CD34","KIT","MEF2C","MEIS1","SPINK2","HOPX","DNTT","FLT3","LMO2","HHEX",
              "MLLT3","EPOR","CRHBP","LAT2","ID2","TAL1","LYL1","RUNX1","ERG","GATA2",
              "MKI67","TOP2A","HES1","NOTCH3","DTX1","MYC","PIM1","CCND3","SOX4","CD44"]
mature_genes = ["LGALS9","CD4","CD8A","CD8B","CD2","CD3E","IL7R","CCR7","SELL","CD6",
                "LAT","TRBC1","TRAC","CD52","RORA","BCL2","LST1","COTL1","RCSD1"]
# remove avoidance genes from program definitions? No — programs are for state definition only (not the panel).
adata.obs["stem_score"] = zscore_col(score(stem_genes))
adata.obs["mature_score"] = zscore_col(score(mature_genes))
adata.obs["state_ratio"] = adata.obs["stem_score"] - adata.obs["mature_score"]

mm = adata[mal]
# classify: top 35% by ratio = stem-like; bottom 35% = mature (robust extremes)
q = mm.obs["state_ratio"].quantile([0.35, 0.65])
mm.obs["state"] = "middle"
mm.obs.loc[mm.obs["state_ratio"] <= q.iloc[0], "state"] = "mature"
mm.obs.loc[mm.obs["state_ratio"] >= q.iloc[1], "state"] = "stem_like"
adata.obs.loc[mal, "state"] = mm.obs["state"]
print(adata.obs[mal].groupby("state").size(), flush=True)
print(adata.obs[mal].groupby(["patient", "state"]).size(), flush=True)

# consistency with paper PAGODA clusters (informational)
if "dominant_cluster" in adata.obs.columns:
    ct = pd.crosstab(adata.obs.loc[mal, "state"], adata.obs.loc[mal, "dominant_cluster"])
    print("state x dominant_cluster:")
    print(ct.to_string(), flush=True)

# ---- DEG stem_like vs mature (Wilcoxon) ----
sc.tl.rank_genes_groups(mm, groupby="state", groups=["stem_like"], reference="mature",
                        method="wilcoxon", use_raw=False)
deg = sc.get.rank_genes_groups_df(mm, group="stem_like")
deg["symbol"] = sym_of.reindex(deg["names"]).values
deg = deg[(deg["pvals_adj"] < 0.05) & (deg["logfoldchanges"].abs() > 0.5)]
print("DEG passed:", deg.shape[0], flush=True)
print(deg.head(30).to_string(), flush=True)

# ---- avoidance filter ----
avoid = json.load(open(f"{OUT}/avoidance_list.json"))
avoid_all = set(g for v in avoid.values() for g in v)
gt = adata.var.set_index(adata.var_names)["gene_type"]
deg["gene_type"] = gt.reindex(deg["names"]).values
deg["avoid"] = deg["symbol"].isin(avoid_all)
deg_clean = deg[(~deg["avoid"]) & (deg["gene_type"] == "protein_coding")].copy()
deg_clean["score"] = -np.log10(deg_clean["pvals_adj"].clip(lower=1e-300)) * deg_clean["logfoldchanges"].abs()
deg_clean = deg_clean.sort_values("score", ascending=False)
print("\nCLEAN DEG (avoidance-filtered) top 40:")
print(deg_clean[["names","symbol","logfoldchanges","pvals_adj","score"]].head(40).to_string(), flush=True)

deg.to_csv(f"{OUT}/03_deg_stem_vs_mature_all.csv", index=False)
deg_clean.to_csv(f"{OUT}/03_deg_stem_vs_mature_clean.csv", index=False)
adata.write_h5ad(f"{OUT}/gse161895_states.h5ad")
print("saved.", flush=True)
