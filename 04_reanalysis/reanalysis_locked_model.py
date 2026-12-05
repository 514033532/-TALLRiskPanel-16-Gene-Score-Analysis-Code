#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第三轮预审后重分析 R2/R1/R3/R7（2026-11-20）
R2 锁定模型：TARGET 固定 mean/SD 的外部验证（对照：按队列自适应标准化）
R1 D46 终点：Guangzhou 34 例 D46/48 MRD 关联与 AUC（0.01% 与 10% 界值）
R3 排除敏感性：18 条桥接记录纳入后的合并结果
R7 全部关键估计量的 bootstrap 95% CI；GZ 34 例死亡结局的探索性分析
口径：log2(FPKM+1)；缺失基因按手稿规则 z=0；权重/截距取自 tall_model_params.json
"""
import json
import numpy as np
import pandas as pd
from scipy import stats
from pathlib import Path

RNG = np.random.default_rng(42)
NBOOT = 4000
HERE = Path("/home/zhh2/桌面/T-ALL20261108/03_队列验证")
OUT = Path("/home/zhh2/桌面/T-ALL20261108/07_重分析_20261120")

P = json.load(open(HERE / "tall_model_params.json"))
GENES = P["genes"]
W = np.array([P["weights_mrd"][g] for g in GENES])
B = P["intercept_b_mrd"]
THR = P["linear_threshold_mrd"]
REF_T = {g: (P["ref_cohorts"]["TARGET"][g]["mean"], P["ref_cohorts"]["TARGET"][g]["sd"]) for g in GENES}

d47 = pd.read_csv(HERE / "two_cohort_47_scores.csv")
d65 = pd.read_csv(HERE / "two_cohort_65_scores.csv")
f34 = pd.read_csv(HERE / "guangzhou_tall_verified_34_fpkm.csv", index_col=0)
f13 = pd.read_csv(HERE / "guangzhou_tall_13_fpkm.csv", index_col=0)
f52 = pd.read_csv(HERE / "guangzhou_tall_final_fpkm.csv", index_col=0)
clin = pd.read_csv(HERE / "guangzhou_tall_verified_34_clinical.csv")
clin = clin.rename(columns={clin.columns[0]: "sample"})

for f, name in [(f34, "f34"), (f13, "f13"), (f52, "f52")]:
    miss = [g for g in GENES if g not in f.columns]
    print(f"[check] {name}: n={len(f)} 缺基因={miss}")


def compute_scores(fpk, ref):
    """log2(x+1) -> z(ref) -> S=W·z+b；缺失基因 z=0。"""
    X = fpk[[g for g in GENES if g in fpk.columns]].apply(lambda c: np.log2(c + 1.0))
    Z = pd.DataFrame(index=X.index)
    for g in GENES:
        if g in X.columns:
            m, s = ref[g]
            Z[g] = (X[g] - m) / s
        else:
            Z[g] = 0.0
    return pd.Series(Z[GENES].values @ W + B, index=fpk.index)


def per_cohort_scores(fpk):
    X = fpk[[g for g in GENES if g in fpk.columns]].apply(lambda c: np.log2(c + 1.0))
    Z = pd.DataFrame(index=X.index)
    for g in GENES:
        if g in X.columns:
            sd = X[g].std(ddof=1)
            Z[g] = (X[g] - X[g].mean()) / sd if sd > 1e-9 else 0.0
        else:
            Z[g] = 0.0
    return pd.Series(Z[GENES].values @ W + B, index=fpk.index)


def auc(y, s):
    s = np.asarray(s, float); y = np.asarray(y, int)
    n1 = int((y > 0).sum()); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan, n0
    U = stats.rankdata(s)[y > 0].sum() - n1 * (n1 + 1) / 2
    return U / (n1 * n0), n0


def boot_ci(x, y, fn, n=NBOOT):
    x = np.asarray(x); y = np.asarray(y)
    vals = np.empty(n)
    for i in range(n):
        idx = RNG.integers(0, len(x), len(x))
        v = fn(x[idx], y[idx])
        vals[i] = v if np.isfinite(v) else np.nan
    vals = vals[np.isfinite(vals)]
    return np.nanpercentile(vals, [2.5, 97.5])


def spearman_fn(x, y):
    if np.std(x) == 0 or np.std(y) == 0:
        return np.nan
    r = stats.spearmanr(x, y).statistic
    return r if np.isfinite(r) else np.nan


def analyze(score_series, mrd_series, label, out):
    """score vs MRD: Spearman r + CI; AUC @10% 与 @0.01% + CI（连续 score 下 AUC 对单调变换不变，两尺度同值；阈值分类另算）。"""
    df = pd.DataFrame({"s": score_series, "m": mrd_series}).dropna()
    n = len(df)
    r, p = stats.spearmanr(df.s, df.m)
    rci = boot_ci(df.s, df.m, spearman_fn)
    rows = {}
    for thr in (10.0, 0.01):
        y = (df.m >= thr).astype(int)
        a, neg = auc(y, df.s)
        if neg > 0:
            aci = boot_ci(df.s, y, lambda s, yy: auc(yy, s)[0])
            rows[f"auc_d19_ge_{thr}"] = {"auc": round(float(a), 4), "ci": [round(float(v), 4) for v in aci], "pos": int(y.sum()), "n": n}
        else:
            rows[f"auc_d19_ge_{thr}"] = {"auc": None, "ci": None, "pos": int(y.sum()), "n": n, "note": "no negative class"}
    res = {"label": label, "n": n,
           "spearman_r": round(float(r), 4), "p": float(p), "r_ci": [round(float(v), 4) for v in rci],
           **rows}
    out[label] = res
    print(f"[{label}] n={n} r={r:.4f} (95%CI {rci[0]:.3f}–{rci[1]:.3f}) P={p:.3g} | "
          f"AUC@10%={res['auc_d19_ge_10.0'].get('auc')} CI={res['auc_d19_ge_10.0'].get('ci')} pos={res['auc_d19_ge_10.0']['pos']} | "
          f"AUC@0.01%={res['auc_d19_ge_0.01'].get('auc')} pos={res['auc_d19_ge_0.01']['pos']}")
    return res


def threshold_classify(scores, mrd, thr_mrd=10.0):
    df = pd.DataFrame({"s": scores, "m": mrd}).dropna()
    y = (df.m >= thr_mrd).astype(int)
    pos = (df.s >= THR).astype(int)
    tp = ((pos == 1) & (y == 1)).sum(); fp = ((pos == 1) & (y == 0)).sum()
    fn = ((pos == 0) & (y == 1)).sum(); tn = ((pos == 0) & (y == 0)).sum()
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    ppv = tp / (tp + fp) if tp + fp else np.nan
    npv = tn / (tn + fn) if tn + fn else np.nan
    return dict(sens=round(float(sens), 3), spec=round(float(spec), 3),
                ppv=round(float(ppv), 3), npv=round(float(npv), 3),
                tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn))


OUTPUT = {}

# ---------------- 准备 locked 与 per-cohort 分数 ----------------
lock34 = compute_scores(f34, REF_T); perc34 = per_cohort_scores(f34)
lock13 = compute_scores(f13, REF_T); perc13 = per_cohort_scores(f13)
lock52 = compute_scores(f52, REF_T)

mrd47 = d47.set_index("sample")
mrd34 = mrd47[mrd47.cohort == "Guangzhou"]["d19_mrd"].astype(float)
mrd13 = mrd47[mrd47.cohort == "Nanfang"]["d19_mrd"].astype(float)

print("\n===== R2/R7 锁定模型（TARGET 固定 z）vs 队列自身 z =====")
for tag, sL, sP, m in [("GZ34_锁定TARGETz", lock34, None, mrd34),
                       ("GZ34_队列自身z", perc34, None, mrd34),
                       ("NF13_锁定TARGETz", lock13, None, mrd13),
                       ("NF13_队列自身z", perc13, None, mrd13)]:
    analyze(sL[m.index], m, tag, OUTPUT)

# 合并：单一 TARGET 尺度（锁定） vs 混合尺度（手稿口径）
pool_lock = pd.concat([lock34, lock13])
pool_perc = pd.concat([perc34, perc13])
pool_mrd = pd.concat([mrd34, mrd13])
analyze(pool_lock, pool_mrd, "POOL47_锁定TARGETz", OUTPUT)
analyze(pool_perc, pool_mrd, "POOL47_队列自身z(手稿口径)", OUTPUT)

print(f"\n锁定阈值 {THR:.4f} 下的分类（D19≥10%）：")
for tag, s, m in [("GZ34", lock34, mrd34), ("NF13", lock13, mrd13), ("POOL47", pool_lock, pool_mrd)]:
    r = threshold_classify(s[m.index], m)
    OUTPUT["thr_" + tag] = r
    print(f"  {tag}: {r}")

# ---------------- R1 D46/48 终点（GZ 34）----------------
print("\n===== R1 D46/48 MRD（GZ n=34）=====")
clin34 = clin.set_index("sample")
d46 = pd.to_numeric(clin34["D46/48 MRD"], errors="coerce")
d46 = d46[d46.notna()]
lock34_d46 = lock34[d46.index]
perc34_d46 = perc34[d46.index]
print("D46 可得 n=%d，D46>0=%d" % (len(d46), (d46 > 0).sum()))
analyze(lock34_d46, d46, "GZ34_D46_锁定TARGETz", OUTPUT)
analyze(perc34_d46, d46, "GZ34_D46_队列自身z", OUTPUT)
# 手稿已报告的 D19 数值复核（0.393/0.758 应复现）
print("\n手稿数值复核：GZ34 D19 r=0.393/AUC(10%)=0.758 | NF13 D19 r=0.681/AUC(10%)=0.975")

# ---------------- 存储分数的手稿口径复核 ----------------
print("\n===== 存储分数复算（手稿 0.507/0.841 复核）=====")
st = d47.reset_index()
for coh in ["Guangzhou", "Nanfang"]:
    sub = st[st.cohort == coh]
    r, p = stats.spearmanr(sub["score"], sub["d19_mrd"])
    y = (sub["d19_mrd"] >= 10).astype(int)
    a, n0 = auc(y.values, sub["score"].values)
    print(f"  {coh}: n={len(sub)} r={r:.4f} P={p:.3g} AUC(10%)={a:.4f} (手稿: GZ r=0.393 AUC=0.758 | NF r=0.681 AUC=0.975)")
r, p = stats.spearmanr(st["score"], st["d19_mrd"])
y = (st["d19_mrd"] >= 10).astype(int)
a, n0 = auc(y.values, st["score"].values)
print(f"  合并: r={r:.4f} P={p:.3g} AUC(10%)={a:.4f} (手稿: r=0.507 P=2.7e-4 AUC=0.841)")

# ---------------- R3 18 条桥接记录敏感性 ----------------
print("\n===== R3 排除敏感性（18 条桥接记录）=====")
bridge_ids = [i for i in d65["sample"] if i not in set(d47["sample"])]
bridge_mrd = d65.set_index("sample").loc[bridge_ids, "d19_mrd"].astype(float)
lock_bridge = lock52.loc[lock52.index.isin(bridge_ids)]
r_br, p_br = stats.spearmanr(lock_bridge, bridge_mrd)
print(f"18 条桥接记录（锁定z）：n={len(bridge_ids)} r={r_br:.4f} P={p_br:.3g}")
OUTPUT["bridge18_locked"] = {"n": int(len(bridge_ids)), "spearman_r": round(float(r_br), 4), "p": float(p_br)}

gz_all_mrd = d65.set_index("sample")
gz_all_mrd = gz_all_mrd[gz_all_mrd.cohort == "Guangzhou"]["d19_mrd"].astype(float)
analyze(lock52[gz_all_mrd.index], gz_all_mrd, "GZ52含桥接_锁定TARGETz", OUTPUT)
pool65_lock = pd.concat([lock52[gz_all_mrd.index], lock13])
pool65_mrd = pd.concat([gz_all_mrd, mrd13])
analyze(pool65_lock, pool65_mrd, "POOL65含桥接_锁定TARGETz", OUTPUT)
r65 = OUTPUT["POOL65含桥接_锁定TARGETz"]["spearman_r"]
r47 = OUTPUT["POOL47_锁定TARGETz"]["spearman_r"]
print(f"合并对比：47例锁定z r={r47} vs 65例含桥接锁定z r={r65}")

# 手稿口径复核（队列自身z 合并，本脚本复算）
r47m = stats.spearmanr(pool_perc, pool_mrd)
print(f"本脚本复算：47例 队列自身z 合并 r={r47m.statistic:.4f} P={r47m.pvalue:.3g}")

# FYB1 常数检查
print("\n===== FYB1 数据质量 =====")
for f, name in [(f34, "GZ34"), (f52, "GZ52"), (f13, "NF13")]:
    if "FYB1" in f.columns:
        u = f["FYB1"].nunique()
        print(f"  {name}: FYB1 唯一值数={u} 值范围=[{f['FYB1'].min():.4f},{f['FYB1'].max():.4f}]" +
              (f"  log2(x+1)={np.log2(f['FYB1'].iloc[0]+1):.4f} (TARGET FYB1 mean=4.6800)" if u == 1 else ""))
    else:
        print(f"  {name}: FYB1 缺失")

# ---------------- R7 死亡结局（GZ 34）----------------
print("\n===== R7 事件（死亡）GZ n=34 =====")
death = clin34["结局（死亡还是存活）"].map({"死亡": 1, "存活": 0}).astype(float)
death = death[death.notna()]
lock_death = lock34[death.index]
a_death, neg = auc(death.values, lock_death.values)
aci = boot_ci(lock_death.values, death.values, lambda s, yy: auc(yy, s)[0])
OUTPUT["GZ34_death_locked"] = {"n": int(len(death)), "events": int(death.sum()),
                              "auc": round(float(a_death), 4), "ci": [round(float(v), 4) for v in aci]}
print(f"死亡结局：n={len(death)} events={int(death.sum())} AUC={a_death:.4f} (95%CI {aci[0]:.3f}–{aci[1]:.3f})")

# 危险度分层（IR 32 / HR 2，HR 过少仅描述）
risk = clin34["最终危险度"]
print("危险度: IR=%d HR=%d" % ((risk == "IR").sum(), (risk == "HR").sum()))
for rk in ["IR", "HR"]:
    idx = clin34[clin34["最终危险度"] == rk].index.intersection(lock34.index)
    if len(idx) >= 3 and (mrd34.loc[idx] > 0).sum() >= 2:
        rr, pp = stats.spearmanr(lock34[idx], mrd34.loc[idx])
        print(f"  分层 {rk}: n={len(idx)} r={rr:.4f} P={pp:.3g}")

# ---------------- 保存 ----------------
(OUT / "reanalysis_results.json").write_text(json.dumps(OUTPUT, ensure_ascii=False, indent=1, default=str))
print("\nsaved:", OUT / "reanalysis_results.json")
