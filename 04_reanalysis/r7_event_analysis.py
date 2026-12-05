#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""R7 事件分析修正：事件定义（复发/死亡/进展/第二肿瘤）+ EFS 时间 → Harrell C-index（替代二分类 AUC）。"""
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

BULK = "/home/zhh2/桌面/T-ALL20261108/03_队列验证"
RES = "/home/zhh2/桌面/T-ALL20261108/07_重分析_20261120"

d = np.load(f"{BULK}/train_results.npz", allow_pickle=True)
print("npz keys:", list(d.keys()))
Y = d["Y"]; score = d["score"]; prob = d["prob"]; Y_ev = d["Y_ev"]; score_ev = d["score_ev"]; mrd = d["mrd"]

clin = pd.read_csv("/home/zhh2/桌面/T-ALL20261108/01_数据盘点/target_tall_clinical.csv").set_index("TARGET USI")
clin["event"] = clin["First Event"].isin(["Relapse", "Death", "Progression", "Second Malignant Neoplasm"]).astype(int)
M = pd.read_csv(f"{BULK}/target_tall_fpkm_uq.csv", index_col=0)
samples = [s for s in M.columns if s in clin.index and pd.notna(clin.loc[s, "MRD Day 29"])]
efs = clin.loc[samples, "Event Free Survival Time in Days"].astype(float).values
ev = clin.loc[samples, "event"].astype(int).values

ok = np.isfinite(efs)
print(f"n={len(samples)} 事件={int(ev[ok].sum())} EFS非空={int(ok.sum())} 中位随访={np.median(efs[ok]):.0f}d")

def cindex(t, e, s):
    """Harrell C：可比较对中，预测值与时间序一致的比例。t=时间 e=事件 s=预测值"""
    t = np.asarray(t); e = np.asarray(e); s = np.asarray(s)
    n = len(t); num = 0.0; den = 0.0
    for i in range(n):
        for j in range(i + 1, n):
            if t[i] < t[j]:
                a, b = i, j
            elif t[i] > t[j]:
                a, b = j, i
            else:
                continue
            if e[a] == 1 or (e[a] == 0 and e[b] == 0):
                den += 1
                if s[a] > s[b]:
                    num += 1
                elif s[a] == s[b]:
                    num += 0.5
    return num / den if den else np.nan

rng = np.random.default_rng(42)
def boot_c(t, e, s, B=1000):
    vals = np.empty(B)
    for i in range(B):
        idx = rng.integers(0, len(t), len(t))
        v = cindex(t[idx], e[idx], s[idx])
        vals[i] = v if np.isfinite(v) else np.nan
    vals = vals[np.isfinite(vals)]
    return np.nanpercentile(vals, [2.5, 97.5])

rows = {}
for tag, s in [("MRD模型_线性分", score), ("MRD模型_HGB概率", prob), ("事件模型_线性分", score_ev)]:
    ss = s[ok]
    c = cindex(efs[ok], ev[ok], ss)
    ci = boot_c(efs[ok], ev[ok], ss)
    auc = roc_auc_score(ev[ok], ss) if ev[ok].sum() not in (0, ok.sum()) else np.nan
    rows[tag] = {"cindex": round(float(c), 4), "ci": [round(float(v), 4) for v in ci], "auc_event_binary": round(float(auc), 4) if np.isfinite(auc) else None}
    print(f"{tag}: C-index={c:.4f} (95%CI {ci[0]:.3f}–{ci[1]:.3f}) | 二分类AUC={auc:.4f}")

# 与 MRD 连续值的相关性（已有）
r, p = spearmanr(mrd[ok], score[ok])
print(f"\nMRD模型线性分 vs MRD29连续: r={r:.4f} P={p:.2e}（手稿 r=0.479）")
# 锁定阈值 0.5943 对事件的分类
thr = 0.5943
pred = (score[ok] >= thr).astype(int)
tp = ((pred == 1) & (ev[ok] == 1)).sum(); fp = ((pred == 1) & (ev[ok] == 0)).sum()
fn = ((pred == 0) & (ev[ok] == 1)).sum(); tn = ((pred == 0) & (ev[ok] == 0)).sum()
print(f"锁定阈值对事件: sens={tp/(tp+fn):.3f} spec={tn/(tn+fp):.3f} PPV={tp/(tp+fp):.3f} NPV={tn/(tn+fn):.3f} ({tp}/{fp}/{fn}/{tn})")
rows["locked_thr_event"] = dict(sens=round(tp/(tp+fn), 3), spec=round(tn/(tn+fp), 3),
                                ppv=round(tp/(tp+fp), 3), npv=round(tn/(tn+fn), 3))
import json
json.dump(rows, open(f"{RES}/r7_event_results.json", "w"), ensure_ascii=False, indent=1, default=str)
print("saved r7_event_results.json")
