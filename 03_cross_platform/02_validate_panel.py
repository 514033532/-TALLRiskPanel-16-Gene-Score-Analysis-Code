#!/usr/bin/env python3
"""Independent single-cell validation of the T-ALL 16-gene panel in GSE248287
(15 pediatric T-ALL Dx + treatment + remission, CITE-seq, 136,671 cells).

Tests:
1) Panel/stem scores in malignant cells replicate the discovery state structure.
2) Patient-level Dx panel score & stem fraction vs clinical outcome Group 1/2 (n=10/5)
   and vs TP1 MRD (Spearman).
3) Dx -> Remission dynamics: stem fraction should fall (treatment clears the
   'more malignant' compartment).
4) Specificity: panel score in normal donor T cells << malignant Dx cells.
"""
import json
import numpy as np
import pandas as pd
import scanpy as sc
from scipy.stats import mannwhitneyu, spearmanr, wilcoxon

D = "/home/zhh2/桌面/T-ALL20261108/02_单细胞挖掘/gse248287"
adata = sc.read_h5ad(f"{D}/gse248287_raw.h5ad")
print("loaded", adata.shape, flush=True)

# panel genes
panel = json.load(open("/home/zhh2/桌面/T-ALL20261108/03_队列验证/panel_genes.json"))["genes"]
up = ["CD34","LAT2","HSH2D","TPM4","ERG","CDK6","P2RX1","SSBP2","DAPK1"]
down = ["SYNE2","FYB1","SAMHD1","SLFN5","IL10RA","ETS1","THEMIS"]
stem_prog = ["CD34","KIT","MEF2C","MEIS1","HOPX","DNTT","FLT3","LMO2","HHEX"]
mature_prog = ["LGALS9","CD4","CD8A","CD2","CD3E","IL7R","CCR7","SELL","CD6"]

# symbol -> index (var has 'gene' column from features; names may include suffixes)
sym_to_idx = {}
for g, sy in zip(adata.var_names, adata.var["gene"]):
    sym_to_idx.setdefault(sy, g)

def zscore_gene(v):
    s = np.asarray(v.toarray() if hasattr(v, "toarray") else v).ravel().astype(float)
    return (s - s.mean()) / max(s.std(), 1e-9)

# normalize log1p CPM
sc.pp.normalize_total(adata, target_sum=1e4)
sc.pp.log1p(adata)

scores = {}
for name, genes in [("panel", up + down), ("stem_prog", stem_prog), ("mature_prog", mature_prog)]:
    vals = []
    for g in genes:
        if g in sym_to_idx:
            vals.append(zscore_gene(adata.X[:, adata.var_names.get_loc(sym_to_idx[g])]))
    if not vals:
        raise RuntimeError(f"no genes for {name}")
    Z = np.vstack(vals)
    if name == "panel":
        iu = [genes.index(g) for g in up if g in sym_to_idx]
        idn = [genes.index(g) for g in down if g in sym_to_idx]
        scores[name] = Z[iu].mean(0) - Z[idn].mean(0)
    else:
        scores[name] = Z.mean(0)

adata.obs["panel_score"] = scores["panel"]
adata.obs["stem_score"] = scores["stem_prog"]
adata.obs["mature_score"] = scores["mature_prog"]

# subsets
mal = adata.obs["Celltypes_initial"] == "Malignant"
is_dx = adata.obs["Timepoint"] == "Dx"
is_rem = adata.obs["Timepoint"] == "Remission"
is_nd = adata.obs["Type"] == "Normal"
nd_t = is_nd & adata.obs["predicted.celltype.l1"].isin(["CD4 T","CD8 T","other T"])

print(f"malignant {mal.sum()}, Dx {is_dx.sum()}, Rem {is_rem.sum()}, ND {is_nd.sum()}, ND-T {nd_t.sum()}", flush=True)

# 1) state structure in malignant Dx cells
m_dx = adata.obs[mal & is_dx]
thr = m_dx["panel_score"].median()
m_dx["stem_frac"] = (m_dx["panel_score"] > thr).astype(int)
print("malignant Dx cells:", len(m_dx), flush=True)
print("hallmark means by score group:")
print(m_dx.groupby("stem_frac")[["panel_score","stem_score","mature_score"]].mean().round(3).to_string(), flush=True)

# 2) patient-level Dx aggregation
pat = m_dx["orig.ident"].str.replace("_Dx","")
agg = m_dx.groupby(pat).agg(panel_mean=("panel_score","mean"),
                            stem_frac=("stem_frac","mean"),
                            stem_mean=("stem_score","mean"),
                            mature_mean=("mature_score","mean"),
                            ncells=("panel_score","size"))
# clinical groups (from Nature Comm 2025 Suppl Table MOESM3)
group = {"P1":1,"P2":1,"P3":1,"P4":1,"P5":2,"P6":1,"P7":1,"P8":2,"P9":2,"P10":2,
         "P11":1,"P12":1,"P13":1,"P14":2,"P15":1}
mrd = {"P1":0.010570,"P2":0.000450,"P3":0.000032,"P4":0.000007,"P5":0.000095,
       "P6":0.000653,"P7":0.000006,"P8":0.000876,"P9":0.000251,"P10":0.021691,
       "P11":0.020882,"P12":0.000045,"P13":0.000001,"P14":0.000000,"P15":0.050455}
agg["group"] = [group.get(p, np.nan) for p in agg.index]
agg["mrd_tp1"] = [mrd.get(p, np.nan) for p in agg.index]
agg.to_csv(f"{D}/gse248287_patient_agg.csv")
print("\npatient aggregation:")
print(agg.round(3).to_string(), flush=True)

g1 = agg[agg["group"] == 1]; g2 = agg[agg["group"] == 2]
if len(g1) and len(g2):
    u1, p1 = mannwhitneyu(g2["panel_mean"], g1["panel_mean"], alternative="greater")
    u2, p2 = mannwhitneyu(g2["stem_frac"], g1["stem_frac"], alternative="greater")
    u3, p3 = mannwhitneyu(g2["stem_mean"], g1["stem_mean"], alternative="greater")
    print(f"\nGroup2 vs Group1 (n={len(g2)} vs {len(g1)}):")
    print(f"  panel_mean: G2 median {g2['panel_mean'].median():.3f} vs G1 {g1['panel_mean'].median():.3f}  p={p1:.4f}")
    print(f"  stem_frac : G2 median {g2['stem_frac'].median():.3f} vs G1 {g1['stem_frac'].median():.3f}  p={p2:.4f}")
    print(f"  stem_mean : G2 median {g2['stem_mean'].median():.3f} vs G1 {g1['stem_mean'].median():.3f}  p={p3:.4f}")
r_mrd, p_mrd = spearmanr(agg["panel_mean"], agg["mrd_tp1"], nan_policy="omit")
r_mrd2, p_mrd2 = spearmanr(agg["stem_frac"], agg["mrd_tp1"], nan_policy="omit")
print(f"  Spearman panel_mean vs MRD TP1: r={r_mrd:.3f} p={p_mrd:.4f} (n={agg['mrd_tp1'].notna().sum()})")
print(f"  Spearman stem_frac vs MRD TP1: r={r_mrd2:.3f} p={p_mrd2:.4f}")

# 3) Dx -> Remission dynamics (paired by patient, malignant cells)
print("\nDx vs Remission (malignant cells present in both):")
pairs = []
for p_ in sorted(pat.unique()):
    dx = adata.obs[(mal & is_dx) & (adata.obs["orig.ident"] == p_ + "_Dx")]
    rem = adata.obs[(mal & is_rem) & (adata.obs["orig.ident"].str.startswith(p_))]
    if len(dx) and len(rem):
        pairs.append((p_, len(dx), len(rem), dx["panel_score"].mean(), rem["panel_score"].mean(),
                      dx["stem_frac"].mean() if "stem_frac" in dx else np.nan))
if pairs:
    pdf = pd.DataFrame(pairs, columns=["patient","n_dx","n_rem","panel_dx","panel_rem","stemfrac_dx"])
    print(pdf.round(3).to_string(), flush=True)
    if len(pdf) >= 3:
        w, pw = wilcoxon(pdf["panel_dx"], pdf["panel_rem"])
        print(f"paired Wilcoxon panel score Dx vs Rem: stat={w} p={pw:.4f}")
        d = pdf["panel_dx"] - pdf["panel_rem"]
        print(f"mean Dx-Rem delta: {d.mean():.3f} (positive = score falls in remission)")
else:
    print("no paired Dx/Rem patients", flush=True)

# 4) specificity: normal T cells vs malignant Dx
if nd_t.sum():
    u4, p4 = mannwhitneyu(adata.obs.loc[mal & is_dx, "panel_score"],
                          adata.obs.loc[nd_t, "panel_score"], alternative="greater")
    print(f"\nSpecificity: malignant Dx panel score median {adata.obs.loc[mal & is_dx,'panel_score'].median():.3f} "
          f"vs normal-donor T cells {adata.obs.loc[nd_t,'panel_score'].median():.3f}  MW p={p4:.2e}")

adata.obs.to_csv(f"{D}/gse248287_cell_scores.csv.gz", compression="gzip")
print("\nsaved cell-level scores", flush=True)
