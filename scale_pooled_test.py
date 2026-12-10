"""
Pooled test of the field-of-view effect (reviewer concern 4b).

    python scale_pooled_test.py probe_results/all_results.csv --out scale_pooled.csv

Table 4 tests every encoder separately (68 Holm-corrected tests, 3-5 folds
each), so almost nothing survives even though the effect is consistent. This
asks the question the text actually makes, once per dataset:

    delta(model, fold) = BA(48 um) - BA(16 um)          (also 32-16 and 48-32)

  pooled t-test : mean delta over encoders per fold, folds as the unit
                  (same convention as prep_hdelta_summary.py and
                  stain_erasure_stats.py)
  sign test     : how many encoders have a positive mean delta, against a
                  fair coin (binomial). Encoders share data, so this is
                  descriptive support for consistency, not an independent test.
Holm correction across datasets, per comparison. The handcrafted floor is
reported alongside but kept out of the pooled encoder mean.

Datasets are found by name: <dataset>_fov_<N>um, as in linear_probe.FOV_RE.
"""
import re
import argparse

import numpy as np
import pandas as pd
from scipy import stats

FOV = re.compile(r"^(?P<base>.+?)_fov_(?:(?P<sub>[a-z]+)_)?(?P<um>\d+)um$")
FLOOR = "handcrafted"
PAIRS = [(16, 48), (16, 32), (32, 48)]


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); out = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1, (m - i) * p[j])); out[j] = run
    return out


ap = argparse.ArgumentParser()
ap.add_argument("results", nargs="+", help="all_results.csv (encoders, optionally floor)")
ap.add_argument("--out", default="scale_pooled.csv")
ap.add_argument("--exclude", nargs="*", default=["multicyto_feulgen", "multicyto_pap"],
                help="datasets excluded from the paper (analysis.HARD_EXCLUDE)")
a = ap.parse_args()

d = pd.concat([pd.read_csv(f) for f in a.results], ignore_index=True)
m = d.dataset.str.extract(FOV)
base = m["base"].where(m["sub"].isna(), m["base"] + "_" + m["sub"])
d = d.assign(base=base, um=pd.to_numeric(m["um"])).dropna(subset=["base"])
d = d[~d.base.isin(a.exclude)]
print("found:", {b: sorted(g.um.unique().astype(int)) for b, g in d.groupby("base")})

rows = []
for base, g in d.groupby("base"):
    p = g.pivot_table(index=["model", "fold"], columns="um", values="balanced_acc")
    for lo, hi in PAIRS:
        if lo not in p or hi not in p:
            continue
        delta = (p[hi] - p[lo]).dropna().rename("delta").reset_index()
        enc = delta[delta.model != FLOOR]
        per_fold = enc.groupby("fold").delta.mean()             # mean over encoders
        per_model = enc.groupby("model").delta.mean()
        t = stats.ttest_1samp(per_fold, 0)
        h = stats.t.ppf(0.975, len(per_fold) - 1) * per_fold.std(ddof=1) / np.sqrt(len(per_fold))
        n_pos = int((per_model > 0).sum())
        fl = delta[delta.model == FLOOR].delta
        rows.append(dict(dataset=base, comparison=f"{hi}-{lo}um",
                         mean_delta=per_fold.mean(), lo=per_fold.mean() - h,
                         hi=per_fold.mean() + h, p=t.pvalue, n_folds=len(per_fold),
                         n_encoders=len(per_model), n_positive=n_pos,
                         sign_p=stats.binomtest(n_pos, len(per_model)).pvalue,
                         floor_delta=fl.mean() if len(fl) else np.nan))

r = pd.DataFrame(rows)
if r.empty:
    raise SystemExit("no <dataset>_fov_<N>um rows found")
r["p_holm"] = r.groupby("comparison").p.transform(lambda s: holm(s.values))
r["sign_p_holm"] = r.groupby("comparison").sign_p.transform(lambda s: holm(s.values))
r = r.sort_values(["comparison", "dataset"])
r.to_csv(a.out, index=False)
pd.set_option("display.width", 200)
print(r.round(4).to_string(index=False))
print(f"\n-> {a.out}")