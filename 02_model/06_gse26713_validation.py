#!/usr/bin/env python3
"""GSE26713 (117 pediatric T-ALL + 7 normal BM, Affymetrix U133 Plus 2.0) — cross-platform
external validation of the 16-gene panel:
1) probe->symbol mapping (hgu133plus2 sqlite + NCBI gene_info)
2) per-cohort (target-cohort) z-score with GSE26713's own params -> linear risk score
3) T-ALL vs normal BM specificity; cytogenetic-subgroup association
   (immature subtypes HOXA/LMO2/LYL1/TLX3 expected higher than mature TAL1/TLX1)
"""
import gzip
import json
import sqlite3

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, kruskal

# ---- 1) probe -> symbol mapping ----
con = sqlite3.connect('/tmp/hgu133plus2.db/inst/extdata/hgu133plus2.sqlite')
probe2entrez = {p: str(g) for p, g in con.execute("SELECT probe_id, gene_id FROM probes")}
entrez2sym = json.load(open('/tmp/entrez2symbol.json'))
probe2sym = {p: entrez2sym.get(e, '') for p, e in probe2entrez.items() if e in entrez2sym}
print("probes mapped:", len(probe2sym), flush=True)

# ---- 2) parse GSE26713 series matrix ----
rows = []
with gzip.open('/tmp/GSE26713_matrix.txt.gz', 'rt') as f:
    for line in f:
        if line.startswith('!'):
            rows.append(line)
        else:
            break
header_meta = rows
# expression table header
expr_lines = []
with gzip.open('/tmp/GSE26713_matrix.txt.gz', 'rt') as f:
    started = False
    for line in f:
        if line.startswith('!') or (not started and line.startswith('"')):
            continue
        if line.startswith('ID_REF'):
            started = True
        if started:
            expr_lines.append(line.rstrip('\n'))
# build dataframe from quoted-tsv
import csv, io
meta_txt = "".join(header_meta)
# sample characteristics
chars = []
for line in meta_txt.split('\n'):
    if line.startswith('!Sample_title\t') or line.startswith('!Sample_source_name_ch1\t'):
        chars.append(line)

def parse_quoted(line):
    return [c.strip('"') for c in csv.reader([line], delimiter='\t').__next__()]

titles = parse_quoted([l for l in chars if l.startswith('!Sample_title')][0])[1:]
srcs = parse_quoted([l for l in chars if l.startswith('!Sample_source_name_ch1')][0])[1:]
cyto = None
for l in chars:
    pass
# cytogenetics line: second characteristics block
all_lines = meta_txt.split('\n')
cyto_lines = [l for l in all_lines if l.startswith('!Sample_characteristics_ch1\t') and 'cytogenetics' in l]
if cyto_lines:
    cyto = parse_quoted(cyto_lines[0])[1:]
    # remove the "cytogenetics: " prefix
    cyto = [c.replace('cytogenetics: ', '') for c in cyto]

# expression matrix
reader = csv.reader(io.StringIO("\n".join(expr_lines)), delimiter='\t')
expr_rows = []
for r in reader:
    expr_rows.append([x.strip('"') for x in r])
expr_df = pd.DataFrame(expr_rows[1:], columns=expr_rows[0]).set_index('ID_REF')
expr_df = expr_df.astype(float)
print("expr:", expr_df.shape, "samples:", len(titles), flush=True)

is_norm = ['normal' in s for s in srcs]
print("normal BM:", sum(is_norm), "T-ALL:", len(srcs) - sum(is_norm), flush=True)

# ---- 3) gene-level collapse + panel score ----
spec = json.load(open('/home/zhh2/桌面/T-ALL20261108/软件_TALLRiskPanel_20261108/model_params.json'))
panel = spec['genes']
sym2probes = {}
for p, s in probe2sym.items():
    sym2probes.setdefault(s, []).append(p)

def gene_value(symbol, df):
    probes = sym2probes.get(symbol, [])
    probes = [p for p in probes if p in df.index]
    if not probes:
        return None
    return df.loc[probes].mean(axis=0)  # per-sample mean across probes

G = pd.DataFrame({g: gene_value(g, expr_df) for g in panel})
missing = [g for g in panel if G[g].isna().all()]
print("missing genes:", missing, flush=True)
G = G.dropna(axis=1)
genes_used = [g for g in panel if g not in missing]
# per-cohort (target-cohort) z-score: GSE26713 own params, Affy log2 scale ~ log2(x+1)
mu_g, sd_g = G.mean(0), G.std(0)
Z = (G - mu_g) / np.maximum(sd_g, 1e-12)
w = np.array([spec['weights'][g] for g in genes_used])
b = spec['intercept_b']
score = Z.values @ w + b
df_out = pd.DataFrame({'sample': titles, 'normal': is_norm, 'score': score, 'cytogenetics': cyto or [None]*len(titles)})
df_out.to_csv('/home/zhh2/桌面/T-ALL20261108/03_队列验证/gse26713_scores.csv', index=False)

tall = df_out[~df_out['normal']]
norm = df_out[df_out['normal']]
u, p = mannwhitneyu(tall['score'], norm['score'], alternative='greater')
print(f"\nT-ALL (n={len(tall)}) median {tall['score'].median():.3f} vs normal BM (n={len(norm)}) median {norm['score'].median():.3f}  MW p={p:.2e}", flush=True)

# cytogenetic subgroups
if cyto is not None:
    groups = tall.groupby('cytogenetics')['score'].agg(['count', 'median']).sort_values('median', ascending=False)
    print("\ncytogenetic subgroups:")
    print(groups.to_string(), flush=True)
    immature = ['HOXA', 'LMO2', 'TLX3', 'LYL1']
    mature = ['TAL1', 'TLX1']
    sub = tall[tall['cytogenetics'].isin(immature + mature)].copy()
    sub['group'] = np.where(sub['cytogenetics'].isin(immature), 'immature', 'mature')
    if len(sub[sub['group']=='immature']) > 3 and len(sub[sub['group']=='mature']) > 3:
        u2, p2 = mannwhitneyu(sub[sub['group']=='immature']['score'], sub[sub['group']=='mature']['score'], alternative='greater')
        print(f"immature subtypes median {sub[sub['group']=='immature']['score'].median():.3f} vs mature {sub[sub['group']=='mature']['score'].median():.3f}  MW p={p2:.4f}", flush=True)
        # per-gene direction sanity: stem genes higher in immature?
        for g in ['CD34', 'ERG', 'LAT2']:
            if g in G.columns:
                u3, p3 = mannwhitneyu(G.loc[sub[sub['group']=='immature'].index, g],
                                      G.loc[sub[sub['group']=='mature'].index, g], alternative='greater')
                print(f"  {g}: immature vs mature MW p={p3:.4f}", flush=True)
print("\nGSE26713 validation done", flush=True)
