#!/usr/bin/env python3
"""GSE132509 healthy BM reference: score normal T/NK cells with the 16-gene T-ALL panel.
Specificity control: the stem-panel score should be low in normal T cells."""
import glob, gzip, json, os
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.io import mmread
from scipy.stats import mannwhitneyu

D = "/home/zhh2/桌面/T-ALL20261108/02_单细胞挖掘/gse132509"
ann = pd.read_csv("/home/zhh2/桌面/T-ALL20261108/gse/GSE132509_cell_annotations.tsv.gz",
                  sep="\t", compression="gzip").set_index("cell_id")
# healthy donors only
healthy_ids = ann.index[ann["orig.ident"].str.startswith(("HHD", "PBMMC"))]
ann_h = ann.loc[healthy_ids]

samples = sorted(set(os.path.basename(f).split(".")[0] for f in glob.glob(f"{D}/*.matrix.mtx.gz") if "HHD" in f or "PBMMC" in f))
print("healthy samples:", samples, flush=True)

def gsm_to_ann(s):
    # GSM3872438_HHD_1 -> HHD.1 ; GSM3872442_PBMMC_1 -> PBMMC.1
    name = s.split("_", 1)[1]
    return name[::-1].replace("_", ".", 1)[::-1]

mats = []
for s in samples:
    m = mmread(f"{D}/{s}.matrix.mtx.gz").tocsr()          # genes x cells
    bc = pd.read_csv(f"{D}/{s}.barcodes.tsv.gz", header=None)
    g = pd.read_csv(f"{D}/{s}.genes.tsv.gz", sep="\t", header=None)
    ann_name = gsm_to_ann(s)
    # annotation cell_id: ann_name + '_' + barcode (no -1 suffix)
    cell_ids = [f"{ann_name}_{b.replace('-1','')}" for b in bc[0].astype(str)]
    print(s, "->", ann_name, m.shape, "cells in annotations:", sum(c in ann_h.index for c in cell_ids), flush=True)
    mats.append((m, cell_ids, g))

# merge genes (10x v2 two-col genes.tsv)
genes0 = mats[0][2]
allg = genes0[1].astype(str).tolist()
for m, cids, g in mats[1:]:
    gl = g[1].astype(str).tolist()
    if gl != allg:
        # find common order via index reorder
        raise RuntimeError("gene order differs")
Xall = []
cids_all = []
for m, cids, g in mats:
    Xall.append(m)
    cids_all += cids
X = np.concatenate([m[0].toarray().T for m in mats], axis=0)  # cells x genes
adata = sc.AnnData(X=X, obs=pd.DataFrame(index=cids_all),
                   var=pd.DataFrame(index=allg))
adata.obs = adata.obs.join(ann_h, how="left")
adata = adata[adata.obs["celltype"].notna()].copy()
print("merged:", adata.shape, flush=True)

sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)

panel = json.load(open("/home/zhh2/桌面/T-ALL20261108/03_队列验证/panel_genes.json"))["genes"]
up = ["CD34","LAT2","HSH2D","TPM4","ERG","CDK6","P2RX1","SSBP2","DAPK1"]
down = ["SYNE2","FYB1","SAMHD1","SLFN5","IL10RA","ETS1","THEMIS"]
sym_to_idx = {g: i for i, g in enumerate(allg)}

def zscore_gene(v):
    v = np.asarray(v).ravel()
    return (v - v.mean()) / max(v.std(), 1e-9)

Zu = np.vstack([zscore_gene(adata.X[:, sym_to_idx[g]]) for g in up if g in sym_to_idx])
Zd = np.vstack([zscore_gene(adata.X[:, sym_to_idx[g]]) for g in down if g in sym_to_idx])
adata.obs["panel_score"] = Zu.mean(0) - Zd.mean(0)

# T cells + NK lineage
is_t = adata.obs["celltype"] == "T cells + NK"
print("normal T+NK cells:", is_t.sum(), flush=True)
print("panel score in healthy cells: median %.3f mean %.3f sd %.3f" %
      (adata.obs.loc[is_t, "panel_score"].median(), adata.obs.loc[is_t, "panel_score"].mean(),
       adata.obs.loc[is_t, "panel_score"].std()), flush=True)

# compare with GSE248287 malignant Dx scores
scores_248 = pd.read_csv("/home/zhh2/桌面/T-ALL20261108/02_单细胞挖掘/gse248287/gse248287_cell_scores.csv.gz",
                         compression="gzip", index_col=0)
if "panel_score" in scores_248.columns and "Celltypes_initial" in scores_248.columns:
    mal_dx = scores_248[(scores_248["Celltypes_initial"] == "Malignant") & (scores_248["Timepoint"] == "Dx")]
    u, p = mannwhitneyu(mal_dx["panel_score"], adata.obs.loc[is_t, "panel_score"], alternative="greater")
    print(f"malignant Dx (n={len(mal_dx)}) median {mal_dx['panel_score'].median():.3f} "
          f"vs healthy BM T+NK (n={is_t.sum()}) median {adata.obs.loc[is_t,'panel_score'].median():.3f}  MW p={p:.2e}", flush=True)

adata.obs[["panel_score", "celltype", "orig.ident"]].to_csv(f"{D}/gse132509_scores.csv")
print("saved gse132509_scores.csv", flush=True)
