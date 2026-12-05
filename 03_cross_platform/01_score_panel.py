#!/usr/bin/env python3
"""GSE227122 (11 pediatric T-ALL, Dx/EOI/Relapse timepoints) — panel validation:
malignant-cell panel score: (1) state structure, (2) paired Dx->EOI dynamics (n=5 pairs),
(3) relapse sample descriptive, (4) specificity vs microenvironment cells."""
import glob
import gzip
import json
import os

import numpy as np
import pandas as pd
import scanpy as sc
import scipy.sparse as sp
from scipy.io import mmread
from scipy.stats import wilcoxon, mannwhitneyu

D = "/home/zhh2/桌面/T-ALL20261108/02_单细胞挖掘/gse227122"
spec = json.load(open("/home/zhh2/桌面/T-ALL20261108/软件_TALLRiskPanel_20261108/model_params.json"))
panel = spec["genes"]
up = spec["gene_direction"]["up_in_stem_like_high_risk"]
down = spec["gene_direction"]["up_in_mature_low_risk"]

# ENSG->symbol from local mapping
mapping = json.load(open("/home/zhh2/桌面/T-ALL20261108/02_单细胞挖掘/ensg_symbol_v44.json"))
ensg2sym = {k: v[0] for k, v in mapping.items()}

samples = sorted({os.path.basename(f).split("_")[0] + "_" + os.path.basename(f).split("_")[1]
                  for f in glob.glob(f"{D}/GSM*_matrix.mtx.gz")})
print("samples:", samples, flush=True)

mats, obs_rows, gene_ids = [], [], None
for s in sorted(samples):
    m = mmread(f"{D}/{s}_matrix.mtx.gz").tocsr()          # genes x cells
    bc = pd.read_csv(f"{D}/{s}_barcodes.tsv.gz", header=None)
    feat = pd.read_csv(f"{D}/{s}_features.tsv.gz", sep="\t", header=None)
    gids = feat[0].astype(str).tolist()
    if gene_ids is None:
        gene_ids = gids
    elif gene_ids != gids:
        # reorder columns to match gene_ids
        idx = [gids.index(g) for g in gene_ids]
        m = m[idx]
    mats.append(m.T.tocsr())  # cells x genes
    obs_rows.append(pd.DataFrame({"sample": s, "barcode": bc[0].astype(str)}))
X = sp.vstack(mats)
obs = pd.concat(obs_rows, ignore_index=True)
var = pd.DataFrame({"gene": gene_ids})
adata = sc.AnnData(X=X, obs=obs, var=var)
adata.var["symbol"] = [ensg2sym.get(g.split(".")[0], g) for g in gene_ids]
print("merged:", adata.shape, flush=True)

# QC
adata.obs["n_genes"] = (adata.X > 0).sum(axis=1)
adata.obs["total_counts"] = np.asarray(adata.X.sum(axis=1)).ravel()
adata = adata[(adata.obs["n_genes"] >= 300) & (adata.obs["n_genes"] <= 7000)].copy()
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)
print("after QC:", adata.shape, flush=True)

# marker scores
sym_to_idx = {}
for i, s in enumerate(adata.var["symbol"]):
    sym_to_idx.setdefault(s, i)

def mean_expr(genes):
    idx = [sym_to_idx[g] for g in genes if g in sym_to_idx]
    if not idx:
        return np.zeros(adata.n_obs)
    return np.asarray(adata.X[:, idx].mean(axis=1)).ravel()

T_sig = mean_expr(["CD3D", "CD3E", "CD7", "CD2", "CD5", "IL2RA"])
B_sig = mean_expr(["CD19", "MS4A1", "CD79A", "IGHM"])
Mono = mean_expr(["LYZ", "S100A8", "S100A9", "CD14", "FCGR3A"])
NK = mean_expr(["NKG7", "GNLY", "KLRD1", "PRF1"])
mal = (T_sig > 0.3) & ~(B_sig > 1.0) & ~(Mono > 1.5) & ~((NK > 2.0) & (T_sig < 1.2))
adata.obs["malignant"] = mal
print("malignant cells:", mal.sum(), flush=True)
print(adata.obs.groupby("sample")["malignant"].sum(), flush=True)

# panel + program scores (z-scored per gene across all cells)
def zgene(idx):
    v = np.asarray(adata.X[:, idx].toarray() if hasattr(adata.X[:, idx], "toarray") else adata.X[:, idx]).ravel()
    return (v - v.mean()) / max(v.std(), 1e-9)

panel_genes = [g for g in panel if g in sym_to_idx]
Zu = np.vstack([zgene(sym_to_idx[g]) for g in up if g in sym_to_idx])
Zd = np.vstack([zgene(sym_to_idx[g]) for g in down if g in sym_to_idx])
adata.obs["panel_score"] = Zu.mean(0) - Zd.mean(0)
stem = mean_expr(["CD34", "KIT", "MEF2C", "MEIS1", "HOPX", "DNTT", "FLT3", "LMO2", "HHEX"])
mature = mean_expr(["LGALS9", "CD4", "CD8A", "IL7R", "CCR7", "SELL", "CD6"])
adata.obs["stem_prog"] = stem
adata.obs["mature_prog"] = mature

mm = adata.obs[mal]
print("\nstate check (malignant cells): high-score half vs low-score half")
thr = mm["panel_score"].median()
print(mm.groupby(mm["panel_score"] > thr)[["stem_prog", "mature_prog"]].mean().round(3).to_string(), flush=True)

# per-sample malignant mean
agg = mm.groupby("sample")["panel_score"].agg(["mean", "count"])
agg["timepoint"] = [s.split("_")[0][1:].replace("Dx", "Dx").replace("EOI", "EOI").replace("Rel", "Rel")
                    if False else ("Dx" if "Dx" in s else ("EOI" if "EOI" in s else "Rel")) for s in agg.index]
agg["patient"] = [s.split("_")[0] for s in agg.index]
print("\nper-sample:")
print(agg.round(3).to_string(), flush=True)

# paired Dx->EOI
pairs = []
for p_ in sorted(set(agg["patient"])):
    dx = agg[(agg["patient"] == p_) & (agg["timepoint"] == "Dx")]
    eo = agg[(agg["patient"] == p_) & (agg["timepoint"] == "EOI")]
    if len(dx) and len(eo):
        pairs.append((p_, dx["mean"].iloc[0], eo["mean"].iloc[0]))
print("\npairs:", pairs, flush=True)
if len(pairs) >= 3:
    dxv = np.array([p[1] for p in pairs]); eov = np.array([p[2] for p in pairs])
    w, pw = wilcoxon(dxv, eov)
    print(f"paired Wilcoxon Dx vs EOI: stat={w} p={pw:.4f}; Dx mean {dxv.mean():.3f} vs EOI {eov.mean():.3f} (delta {dxv.mean()-eov.mean():+.3f})", flush=True)
rel = agg[agg["timepoint"] == "Rel"]
if len(rel):
    print("relapse sample score:", rel["mean"].round(3).to_dict(), flush=True)

# specificity vs microenvironment
env = adata.obs[~mal]
if env["panel_score"].std() > 0:
    u, p = mannwhitneyu(mm["panel_score"], env["panel_score"], alternative="greater")
    print(f"malignant median {mm['panel_score'].median():.3f} vs microenvironment {env['panel_score'].median():.3f}  MW p={p:.2e}", flush=True)

adata.obs[["sample", "malignant", "panel_score", "stem_prog", "mature_prog"]].to_csv(f"{D}/gse227122_cell_scores.csv.gz", compression="gzip")
agg.to_csv(f"{D}/gse227122_sample_agg.csv")
print("saved", flush=True)
