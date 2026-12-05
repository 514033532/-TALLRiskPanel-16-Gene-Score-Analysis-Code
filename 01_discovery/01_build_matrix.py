#!/usr/bin/env python3
"""Build GSE161895 Smart-seq2 count matrix (5403 cells) from htseq-count files.
Pass 1: union gene set. Pass 2: fill matrix by dict lookup (robust to order differences)."""
import gzip, os
import numpy as np
import anndata as ad
import pandas as pd

RAW = "/home/zhh2/T-ALL/T-ALL/GSE161895_RAW"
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

# pass 1: union of genes
union = set()
for fn in files:
    union |= set(read_htseq(os.path.join(RAW, fn)).keys())
genes = sorted(union)
print("union genes:", len(genes), flush=True)
gidx = {g: i for i, g in enumerate(genes)}

n = len(files)
X = np.zeros((n, len(genes)), dtype=np.int32)
obs_rows = []
for i, fn in enumerate(files):
    d = read_htseq(os.path.join(RAW, fn))
    for g, c in d.items():
        X[i, gidx[g]] = c
    parts = fn.replace('.htseq-count.txt.gz','').split('_')
    # GSMxxxx_P5_untreated_TALL_...
    obs_rows.append({'cell_id': fn, 'patient': parts[1], 'sample': '_'.join(parts[1:4])})
    if (i+1) % 1000 == 0:
        print(i+1, flush=True)

obs = pd.DataFrame(obs_rows)
var = pd.DataFrame({'gene_id': genes}, index=genes)
adata = ad.AnnData(X=X, obs=obs, var=var)
adata.write_h5ad('gse161895_raw.h5ad', compression='gzip')
print("saved. shape:", adata.shape, flush=True)
print(adata.obs['patient'].value_counts())
