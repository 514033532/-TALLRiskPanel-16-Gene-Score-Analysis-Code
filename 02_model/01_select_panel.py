#!/usr/bin/env python3
"""Select final T-ALL panel: top scRNA DEGs (stem-like vs mature), present & variable in bulk,
avoidance-filtered, balanced direction. Output panel_genes.json + selection report."""
import json
import numpy as np
import pandas as pd

SC = "/home/zhh2/桌面/T-ALL20261108/02_单细胞挖掘"
BULK = "/home/zhh2/桌面/T-ALL20261108/03_队列验证"
deg = pd.read_csv(f"{SC}/03_deg_stem_vs_mature_clean.csv")
print("clean DEG:", deg.shape[0], flush=True)

# bulk presence & variance
try:
    M = pd.read_csv(f"{BULK}/target_tall_fpkm_uq.csv", index_col=0, nrows=5)
    has_bulk = True
except FileNotFoundError:
    has_bulk = False
    print("WARN: target bulk matrix not ready yet", flush=True)

# TCR/lineage receptor genes excluded from the DOWN (mature) set: in bulk BM these track
# blast content rather than cell state -> would confound the panel interpretation.
LINEAGE_TCR = {"CD3D","CD3E","CD3G","CD2","CD52","LCK","ITK","TRAC","TRBC1","TRBC2",
               "SKAP1","CD7","CD5","IL2RA","PTPRC","CD247","LAT","CD4","CD8A","CD8B",
               "TRDC","TRGC1","TRGC2"}
deg["exclude_lineage"] = deg["symbol"].isin(LINEAGE_TCR)
deg_sel = deg[~deg["exclude_lineage"]].copy()

if has_bulk:
    # check presence/variance with full matrix read (55k x 265, fine)
    M = pd.read_csv(f"{BULK}/target_tall_fpkm_uq.csv", index_col=0)
    deg_sel["in_bulk"] = deg_sel["symbol"].isin(M.index)
    bulk_var = M.var(axis=1)
    deg_sel["bulk_var"] = deg_sel["symbol"].map(bulk_var).fillna(0)
    deg_sel = deg_sel[deg_sel["in_bulk"] & (deg_sel["bulk_var"] > 0)].copy()
    print("in bulk:", deg_sel.shape[0], flush=True)
    deg_sel = deg_sel.sort_values("score", ascending=False)
    print(deg_sel[["symbol", "logfoldchanges", "score", "bulk_var"]].head(25).to_string(), flush=True)
    up = deg_sel[deg_sel["logfoldchanges"] > 0].sort_values("score", ascending=False)
    down = deg_sel[deg_sel["logfoldchanges"] < 0].sort_values("score", ascending=False)
    n = 10
    sel = pd.concat([up.head(n), down.head(n)])
    panel = sel["symbol"].tolist()
    print("panel:", panel, flush=True)
else:
    up = deg_sel[deg_sel["logfoldchanges"] > 0].sort_values("score", ascending=False)
    down = deg_sel[deg_sel["logfoldchanges"] < 0].sort_values("score", ascending=False)
    sel = pd.concat([up.head(10), down.head(10)])
    panel = sel["symbol"].tolist()

json.dump({"genes": panel,
           "source": "GSE161895 stem-like vs mature DEG, avoidance-filtered",
           "date": "2026-11-08"},
          open(f"{BULK}/panel_genes.json", "w"), indent=1)
print("panel saved:", len(panel), "genes")
