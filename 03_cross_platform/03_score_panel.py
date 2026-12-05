#!/usr/bin/env python3
"""SCPCP000003 pediatric ALL atlas: panel scoring.
Validation: ETP-ALL (n=30) vs non-ETP T-ALL (n=11) malignant-cell panel score
(ETP = higher-malignancy subtype -> expected HIGHER); T-ALL vs AML/MPAL cross-disease."""
import json
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

D = "/home/zhh2/桌面/T-ALL20261108/02_单细胞挖掘/scpcp"
df = pd.read_csv(f"{D}/scpcp_panel_export.csv", low_memory=False)
print("rows:", len(df), flush=True)

spec = json.load(open("/home/zhh2/桌面/T-ALL20261108/软件_TALLRiskPanel_20261108/model_params.json"))
up = spec["gene_direction"]["up_in_stem_like_high_risk"]
down = spec["gene_direction"]["up_in_mature_low_risk"]
genes = up + down

# log1p normalize per cell (counts)
X = np.log1p(df[genes].values.astype(float))

def zgene(v):
    return (v - v.mean()) / max(v.std(), 1e-9)

Zu = np.vstack([zgene(X[:, i]) for i, g in enumerate(genes) if g in up])
Zd = np.vstack([zgene(X[:, i]) for i, g in enumerate(genes) if g in down])
df["panel_score"] = Zu.mean(0) - Zd.mean(0)

# T-lineage annotation
T_sig = np.log1p(df[["CD3D", "CD3E", "CD7", "CD2", "CD5"]].values).mean(1)
B_sig = np.log1p(df[["CD19", "MS4A1"]].values).mean(1)
Mono = np.log1p(df[["LYZ"]].values).mean(1)
NK = np.log1p(df[["NKG7", "GNLY", "PRF1", "KLRD1"]].values).mean(1)
df["T_sig"] = T_sig
mal = (T_sig > 0.3) & ~(B_sig > 0.8) & ~(Mono > 1.0) & ~((NK > 1.5) & (T_sig < 0.8))
df["malignant"] = mal
print("malignant:", mal.sum(), flush=True)

diag = df["diagnosis"].astype(str)
is_etp = diag.str.contains("Early T-cell precursor", case=False, na=False)
is_tall = diag.str.contains("T-cell acute lymphoblastic", case=False, na=False)
is_aml = diag.str.contains("myeloid leukemia", case=False, na=False) & ~diag.str.contains("mixed", na=False)
is_mpal = diag.str.contains("mixed phenotype", case=False, na=False)
print(df.groupby(diag)["diagnosis"].count().to_string(), flush=True)

# per-sample aggregation (malignant cells only)
agg = df[mal].groupby("sample_id").agg(
    n=("panel_score", "size"), score_median=("panel_score", "median"), score_mean=("panel_score", "mean"))
agg["diagnosis"] = df[mal].groupby("sample_id")["diagnosis"].first()
agg["is_etp"] = agg["diagnosis"].astype(str).str.contains("Early T-cell precursor", na=False)
agg["is_tall"] = agg["diagnosis"].astype(str).str.contains("T-cell acute lymphoblastic", na=False)
agg.to_csv(f"{D}/scpcp_sample_agg.csv")
print("\nper-sample (T-ALL only):")
print(agg[agg["is_tall"] | agg["is_etp"]].round(3).to_string(), flush=True)

# key comparisons (cell level + sample level)
etp_cells = df[mal & is_etp]["panel_score"]
tall_cells = df[mal & is_tall]["panel_score"]
aml_cells = df[mal & is_aml]["panel_score"]
mpal_cells = df[mal & is_mpal]["panel_score"]
if len(etp_cells) > 50 and len(tall_cells) > 50:
    u, p = mannwhitneyu(etp_cells, tall_cells, alternative="greater")
    print(f"\nCELL-LEVEL: ETP-ALL (n={len(etp_cells)}) median {etp_cells.median():.3f} vs "
          f"non-ETP T-ALL (n={len(tall_cells)}) {tall_cells.median():.3f}  MW p={p:.2e}", flush=True)
etp_s = agg[agg["is_etp"]]["score_median"]
tall_s = agg[agg["is_tall"] & ~agg["is_etp"]]["score_median"]
if len(etp_s) >= 5 and len(tall_s) >= 5:
    u2, p2 = mannwhitneyu(etp_s, tall_s, alternative="greater")
    print(f"SAMPLE-LEVEL: ETP (n={len(etp_s)}) median {etp_s.median():.3f} vs non-ETP T-ALL "
          f"(n={len(tall_s)}) {tall_s.median():.3f}  MW p={p2:.4f}", flush=True)
for name, cells in [("AML", aml_cells), ("MPAL", mpal_cells)]:
    if len(cells) > 50:
        u3, p3 = mannwhitneyu(tall_cells, cells, alternative="greater")
        print(f"T-ALL vs {name}: T-ALL {tall_cells.median():.3f} vs {name} {cells.median():.3f}  MW p={p3:.2e}", flush=True)

df[["sample_id", "diagnosis", "malignant", "panel_score", "T_sig"]].to_csv(
    f"{D}/scpcp_cell_scores.csv.gz", compression="gzip")
print("\nsaved", flush=True)
