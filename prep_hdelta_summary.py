# prep_hdelta_summary.py
import sys, pandas as pd, numpy as np
from scipy import stats

def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); out = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1, (m - i) * p[j])); out[j] = run
    return out

# --- preparation transfer ---
p = pd.read_csv("/home/roba.majzoub/research/scale/isbi_analysis/coral/prep_coral_h.csv")
rows = []
for (mod, dr), g in p[p.condition != "within"].groupby(["model", "direction"]):
    w = g.pivot(index="fold", columns="condition", values="ba")
    for c in ["raw", "mean", "coral"]:
        rows.append(dict(model=mod, direction=dr, test=f"{c}_vs_chance",
                         diff=w[c].mean() - 0.5, p=stats.ttest_1samp(w[c], 0.5).pvalue))
    for c in ["mean", "coral"]:
        rows.append(dict(model=mod, direction=dr, test=f"{c}_vs_raw",
                         diff=(w[c] - w["raw"]).mean(), p=stats.ttest_rel(w[c], w["raw"]).pvalue))
r = pd.DataFrame(rows)
r["p_holm"] = r.groupby("test").p.transform(lambda s: holm(s.values))
r.to_csv("/home/roba.majzoub/research/scale/isbi_analysis/coral/prep_tests.csv", index=False)
print(p.groupby(["direction", "condition"]).ba.mean().round(3))
# pooled over encoders: mean over encoders per fold, folds are the unit
pp = []
for dr, g in p[p.condition != "within"].groupby("direction"):
    w = g.pivot_table(index="fold", columns="condition", values="ba", aggfunc="mean")
    tgt = dr.split("->")[1]
    wi = p[(p.condition == "within") & (p.direction == f"{tgt}->{tgt}")].groupby("fold").ba.mean()
    pp.append(dict(direction=dr, test="penalty_raw (within - cross)",
                   diff=(wi - w["raw"]).mean(), p=stats.ttest_rel(wi, w["raw"]).pvalue))
    for c in ["raw", "mean", "coral"]:
        pp.append(dict(direction=dr, test=f"{c}_vs_chance",
                       diff=w[c].mean() - 0.5, p=stats.ttest_1samp(w[c], 0.5).pvalue))
    for c in ["mean", "coral"]:
        pp.append(dict(direction=dr, test=f"{c}_vs_raw",
                       diff=(w[c] - w["raw"]).mean(), p=stats.ttest_rel(w[c], w["raw"]).pvalue))
pp = pd.DataFrame(pp)
pp["p_holm"] = holm(pp.p.values)
pp.to_csv("/home/roba.majzoub/research/scale/isbi_analysis/coral/prep_pooled.csv", index=False)
print(pp.round(4).to_string(index=False))

# --- H-only deltas (encoders file + handcrafted file) ---
DATASETS = ["breakhis", "fnac_pap"]
d = pd.concat([pd.read_csv(f) for f in sys.argv[1:]])

rows, pooled = [], []
for ds in DATASETS:
    a = d[d.dataset == ds].pivot_table(index="fold", columns="model", values="balanced_acc")
    b = d[d.dataset == ds + "_h"].pivot_table(index="fold", columns="model", values="balanced_acc")
    diff = (b - a).dropna(axis=1, how="all")
    if diff.empty:
        print(f"no paired results for {ds}"); continue

    for mod in diff.columns:                                   # per encoder (and floor)
        x = diff[mod].dropna()
        rows.append(dict(dataset=ds, model=mod, delta=x.mean(),
                         p=stats.ttest_1samp(x, 0).pvalue))

    enc = diff.drop(columns="handcrafted", errors="ignore")
    if "handcrafted" not in diff:
        print(f"WARNING: no handcrafted floor for {ds}")
    m = enc.mean(axis=1)                                       # mean encoder change per fold
    pooled.append(dict(dataset=ds, test="encoders_mean_change", diff=m.mean(),
                       p=stats.ttest_1samp(m, 0).pvalue, n_folds=len(m),
                       n_encoders_negative=int((enc.mean() < 0).sum()),
                       n_encoders=enc.shape[1]))
    if "handcrafted" in diff:
        fl = diff["handcrafted"]
        pooled.append(dict(dataset=ds, test="floor_minus_encoders", diff=(fl - m).mean(),
                           p=stats.ttest_rel(fl, m).pvalue, n_folds=len(m),
                           n_encoders_negative=np.nan, n_encoders=enc.shape[1]))

h = pd.DataFrame(rows)
h["is_floor"] = h.model == "handcrafted"
h["p_holm"] = h.groupby(["dataset", "is_floor"]).p.transform(lambda s: holm(s.values))
h.to_csv("/home/roba.majzoub/research/scale/isbi_analysis/coral/honly_tests.csv", index=False)

pool = pd.DataFrame(pooled)
pool["p_holm"] = holm(pool.p.values)
pool.to_csv("/home/roba.majzoub/research/scale/isbi_analysis/coral/honly_pooled.csv", index=False)
print(pool.round(4).to_string(index=False))