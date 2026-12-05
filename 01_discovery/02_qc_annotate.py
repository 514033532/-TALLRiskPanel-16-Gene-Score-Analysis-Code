#!/usr/bin/env python3
"""GSE161895 ETP-ALL: QC + malignant cell annotation (ETP blasts = patient T-lineage cells;
microenvironment (B/mono/NK/RBC) excluded). State scoring happens in 03_states_deg.py."""
import json
import numpy as np
import pandas as pd
import scanpy as sc

sc.settings.verbosity = 1
OUT = "/home/zhh2/桌面/T-ALL20261108/02_单细胞挖掘"

adata = sc.read_h5ad(f"{OUT}/gse161895_raw.h5ad")
print("raw:", adata.shape, flush=True)

mapping = json.load(open(f"{OUT}/ensg_symbol_v44.json"))
sym = pd.Series({g: v[0] for g, v in mapping.items()})
gtype = pd.Series({g: v[1] for g, v in mapping.items()})
adata.var["symbol"] = sym.reindex(adata.var_names).fillna(pd.Series(adata.var_names, index=adata.var_names)).values
adata.var["gene_type"] = gtype.reindex(adata.var_names).fillna("").values

# ---- QC ----
adata.obs["n_genes"] = (adata.X > 0).sum(axis=1)
adata.obs["total_counts"] = np.asarray(adata.X.sum(axis=1)).ravel()
keep = (adata.obs["n_genes"] >= 800) & (adata.obs["n_genes"] <= 10000) & (adata.obs["total_counts"] >= 50000)
adata = adata[keep].copy()
print("after QC:", adata.shape, flush=True)
adata.obs["is_patient"] = adata.obs["patient"].str.startswith("P")

# ---- log2(CPM+1) ----
Xcpm = adata.X.astype(np.float64) / np.asarray(adata.X.sum(axis=1)).reshape(-1, 1) * 1e6
adata.X = np.log2(Xcpm + 1)

# ---- marker scoring ----
markers = {
    "T_sig": ["CD7", "CD2", "CD5", "IL2RA", "CD3D", "CD3E", "CD3G", "TRAC", "TRBC1"],
    "B_sig": ["CD19", "MS4A1", "CD79A", "CD79B", "IGHM"],
    "Mono_sig": ["S100A8", "S100A9", "LYZ", "CD14", "FCGR3A", "CST3", "ITGAM"],
    "NK_sig": ["NKG7", "GNLY", "KLRD1", "KLRB1", "PRF1", "NCAM1", "FCGR3A"],
    "RBC_sig": ["HBA1", "HBA2", "HBB"],
}
gene_to_idx = {g: i for i, g in enumerate(adata.var_names)}
sym_to_idx = {}
for g, s in zip(adata.var_names, adata.var["symbol"]):
    if s not in sym_to_idx:
        sym_to_idx[s] = g
def score(genes):
    idx = [gene_to_idx[sym_to_idx[g]] for g in genes if g in sym_to_idx]
    if not idx:
        return np.zeros(adata.n_obs)
    return np.asarray(adata.X[:, idx].mean(axis=1)).ravel()

scores = pd.DataFrame({k: score(v) for k, v in markers.items()}, index=adata.obs_names)
adata.obs = pd.concat([adata.obs, scores], axis=1)
s = adata.obs
s["malignant"] = (
    s["is_patient"]
    & (s["T_sig"] > 0.3)
    & ~(s["B_sig"] > 1.5)
    & ~(s["Mono_sig"] > 2.0)
    & ~(s["RBC_sig"] > 2.0)
    & ~((s["NK_sig"] > 2.0) & (s["T_sig"] < 1.5))
)
print("malignant cells:", s["malignant"].sum(), flush=True)
print(s.groupby(["patient", "malignant"]).size(), flush=True)
print("marker means by malignant status (patients only):")
print(s[s["is_patient"]].groupby("malignant")[list(markers)].mean().round(2).to_string(), flush=True)

adata.write_h5ad(f"{OUT}/gse161895_annotated.h5ad")
print("saved annotated h5ad", flush=True)
