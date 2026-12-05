#!/usr/bin/env python3
"""GSE26713 final: clean parse -> score -> subtype contrast + per-gene direction + save."""
import gzip, csv, json, sqlite3
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

# --- mapping ---
con = sqlite3.connect('/tmp/hgu133plus2.db/inst/extdata/hgu133plus2.sqlite')
probe2entrez = {p: str(g) for p, g in con.execute("SELECT probe_id, gene_id FROM probes") if g}
entrez2sym = json.load(open('/tmp/entrez2symbol.json'))
probe2sym = {p: entrez2sym[e] for p, e in probe2entrez.items() if e in entrez2sym}
sym2probes = {}
for p, s in probe2sym.items():
    sym2probes.setdefault(s, []).append(p)

# --- parse ---
header, datalines = [], []
with gzip.open('/tmp/GSE26713_matrix.txt.gz', 'rt') as f:
    started = False
    for line in f:
        if line.startswith('!'):
            header.append(line.rstrip('\n'))
        elif line.startswith('"ID_REF"') or started:
            started = True
            datalines.append(line.rstrip('\n'))

def qparse(lines):
    return [[c.strip('"') for c in next(csv.reader([l], delimiter='\t'))] for l in lines]

title_row = cyto_row = gsm_row = None
for r in qparse(header):
    if r and r[0] == '!Sample_title':
        title_row = r[1:]
    if r and r[0] == '!Sample_characteristics_ch1' and len(r) > 1 and r[1].startswith('cytogenetics'):
        cyto_row = [x.replace('cytogenetics: ', '') for x in r[1:]]
    if r and r[0] == '!Sample_geo_accession':
        gsm_row = r[1:]
assert title_row and len(title_row) == 124 and gsm_row
title2gsm = dict(zip(title_row, gsm_row))

data = qparse(datalines)
expr = pd.DataFrame([[float(x) if x else np.nan for x in r[1:]] for r in data[1:]],
                    index=[r[0] for r in data[1:]], columns=data[0][1:])

spec = json.load(open('/home/zhh2/桌面/T-ALL20261108/软件_TALLRiskPanel_20261108/model_params.json'))
panel = spec['genes']
up = spec['gene_direction']['up_in_stem_like_high_risk']
down = spec['gene_direction']['up_in_mature_low_risk']
G = pd.DataFrame(index=expr.columns)
for g in panel:
    probes = [p for p in sym2probes.get(g, []) if p in expr.index]
    if probes:
        G[g] = expr.loc[probes].mean(axis=0)
missing = [g for g in panel if g not in G.columns]
print("missing genes:", missing)

mu_g, sd_g = G.mean(0), G.std(0)
Z = (G - mu_g) / np.maximum(sd_g, 1e-12)
w = np.array([spec['weights'][g] for g in G.columns])
score = Z.values @ w + spec['intercept_b']
is_norm = ['normal' in (t or '') for t in title_row]
df = pd.DataFrame({'sample': title_row, 'gsm': gsm_row, 'normal': is_norm, 'score': score,
                   'cyto': cyto_row if cyto_row else [None]*124})
df.to_csv('gse26713_scores.csv', index=False)

tall = df[~df['normal']]
imm = ['HOXA', 'LMO2', 'TLX3', 'LYL1', 'MYB']
mat = ['TAL1', 'TLX1']
sub = tall[tall['cyto'].isin(imm + mat)].copy()
sub['grp'] = np.where(sub['cyto'].isin(imm), 'imm', 'mat')
u2, p2 = mannwhitneyu(sub[sub['grp'] == 'imm']['score'], sub[sub['grp'] == 'mat']['score'], alternative='greater')
print(f"\nimmature (n={(sub['grp']=='imm').sum()}) median {sub[sub['grp']=='imm']['score'].median():.3f} "
      f"vs mature (n={(sub['grp']=='mat').sum()}) {sub[sub['grp']=='mat']['score'].median():.3f}  MW p={p2:.4f}")

ok = 0; tot = 0
print("\nper-gene direction (immature vs mature):")
for g in up:
    if g in G.columns:
        u, p = mannwhitneyu(G.loc[sub[sub['grp']=='imm']['gsm'], g],
                            G.loc[sub[sub['grp']=='mat']['gsm'], g], alternative='greater')
        tot += 1; ok += int(p < 0.05)
        print(f"  UP {g}: {G.loc[sub[sub['grp']=='imm']['gsm'],g].median():.2f} vs {G.loc[sub[sub['grp']=='mat']['gsm'],g].median():.2f} p={p:.4f}")
for g in down:
    if g in G.columns:
        u, p = mannwhitneyu(G.loc[sub[sub['grp']=='imm']['gsm'], g],
                            G.loc[sub[sub['grp']=='mat']['gsm'], g], alternative='less')
        tot += 1; ok += int(p < 0.05)
        print(f"  DN {g}: {G.loc[sub[sub['grp']=='imm']['gsm'],g].median():.2f} vs {G.loc[sub[sub['grp']=='mat']['gsm'],g].median():.2f} p={p:.4f}")
print(f"\ndirection-consistent: {ok}/{tot} (P<0.05)")
