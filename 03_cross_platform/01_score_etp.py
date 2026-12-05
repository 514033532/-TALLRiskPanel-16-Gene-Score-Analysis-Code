#!/usr/bin/env python3
"""GSE161896 (ETP-ALL & T-ALL PDX single cells, Smart-seq2 htseq): panel score comparison
ETP-ALL PDX (higher-malignancy subtype) vs T-ALL PDX malignant cells."""
import gzip, os, json, re
import numpy as np
import pandas as pd

RAW = "/home/zhh2/T-ALL/T-ALL/GSE161896_RAW"
files = sorted(os.listdir(RAW))

def read_htseq(path):
    with gzip.open(path, 'rt') as f:
        d = {}
        for line in f:
            g, c = line.rstrip('\n').rsplit('\t', 1)
            if g.startswith('__'):
                continue
            d[g] = int(c)
    return d

mapping = json.load(open("/home/zhh2/桌面/T-ALL20261108/02_单细胞挖掘/ensg_symbol_v44.json"))
ensg2sym = {k: v[0] for k, v in mapping.items()}

# pass 1 union
union = set()
for fn in files[:50]:
    union |= set(read_htseq(os.path.join(RAW, fn)).keys())
# estimate union from a larger sample quickly — just use all (1219 files, fast enough with dict merge)
union = set()
for fn in files:
    union |= set(read_htseq(os.path.join(RAW, fn)).keys())
genes = sorted(union)
gidx = {g: i for i, g in enumerate(genes)}
n = len(files)
X = np.zeros((n, len(genes)), dtype=np.int32)
meta = []
for i, fn in enumerate(files):
    d = read_htseq(os.path.join(RAW, fn))
    for g, c in d.items():
        X[i, gidx[g]] = c
    m = re.search(r'_(ETP-\d+|TALL-\d+|T-ALL-\d+|[A-Za-z]+-\d+)_', fn)
    sample = m.group(1) if m else fn.split('_')[1]
    meta.append({'cell': fn, 'sample': sample})
    if (i+1) % 400 == 0:
        print(i+1, flush=True)

# log2 CPM
tot = X.sum(1)
Xl = np.log2(X / np.maximum(tot, 1)[:, None] * 1e6 + 1)

sym2idx = {}
for j, g in enumerate(genes):
    s = ensg2sym.get(g, g)
    if s not in sym2idx:
        sym2idx[s] = j

def mean_expr(syms):
    idx = [sym2idx[s] for s in syms if s in sym2idx]
    if not idx:
        return np.zeros(n)
    return Xl[:, idx].mean(1)

T_sig = mean_expr(["CD3D", "CD3E", "CD7", "CD2", "CD5"])
B_sig = mean_expr(["CD19", "MS4A1", "CD79A", "IGHM"])
Mono = mean_expr(["LYZ", "S100A8", "S100A9", "CD14", "FCGR3A"])
NK = mean_expr(["NKG7", "GNLY", "KLRD1", "PRF1"])
mal = (T_sig > 0.3) & ~(B_sig > 1.0) & ~(Mono > 1.5) & ~((NK > 2.0) & (T_sig < 1.2))

spec = json.load(open("/home/zhh2/桌面/T-ALL20261108/软件_TALLRiskPanel_20261108/model_params.json"))
up = spec["gene_direction"]["up_in_stem_like_high_risk"]
down = spec["gene_direction"]["up_in_mature_low_risk"]
def zgene(syms):
    idx = [sym2idx[s] for s in syms if s in sym2idx]
    v = Xl[:, idx].mean(1)
    return (v - v.mean()) / max(v.std(), 1e-9)
Zu = np.vstack([zgene([g]) for g in up if g in sym2idx])
Zd = np.vstack([zgene([g]) for g in down if g in sym2idx])
score = Zu.mean(0) - Zd.mean(0)

df = pd.DataFrame(meta)
df['malignant'] = mal
df['score'] = score
df['is_etp'] = df['sample'].str.contains('ETP', na=False)
df.to_csv('gse161896_scores.csv', index=False)
print("total cells:", n, "malignant:", mal.sum(), flush=True)
mm = df[df['malignant']]
etp = mm[mm['is_etp']]; tall = mm[~mm['is_etp']]
print("ETP-PDX malignant:", len(etp), " T-ALL-PDX malignant:", len(tall), flush=True)
if len(etp) > 10 and len(tall) > 10:
    from scipy.stats import mannwhitneyu
    u, p = mannwhitneyu(etp['score'], tall['score'], alternative='greater')
    print(f"ETP-PDX median {etp['score'].median():.3f} vs T-ALL-PDX {tall['score'].median():.3f}  MW p={p:.2e}", flush=True)
print(df.groupby('sample').agg(n=('malignant','sum'), score_mean=('score','mean')).round(3).to_string(), flush=True)
