# stain_erasure_stats.py
# Tests for the LEACE stain-erasure experiment (paired FNAC, MGG vs Pap).
#   python stain_erasure_stats.py stain_erasure.csv <out_dir>
# Same conventions as prep_hdelta_summary.py: paired t-tests over the 5 folds,
# Holm across encoders per test; pooled = mean over encoders per fold, folds as the unit.
import sys, os
import numpy as np, pandas as pd
from scipy import stats
import warnings; warnings.filterwarnings("ignore", category=RuntimeWarning)


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); out = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1, (m - i) * p[j])); out[j] = run
    return out


def paired_table(df):
    """One row per (model, fold) with original / LEACE / random quantities and their changes."""
    d = df.copy()
    d["within"] = d[["within_MGG", "within_PAP"]].mean(axis=1)
    d["cross"] = d[["MGG2PAP", "PAP2MGG"]].mean(axis=1)
    d["penalty"] = d["within"] - d["cross"]
    w = d.pivot_table(index=["model", "fold"], columns="condition",
                      values=["stain", "within", "cross", "penalty"])
    t = pd.DataFrame(index=w.index)
    for q in ["stain", "within", "cross", "penalty"]:
        for c in ["none", "leace", "random"]:
            t[f"{q}_{c}"] = w[(q, c)]
    t["d_penalty"] = t.penalty_leace - t.penalty_none      # < 0: LEACE shrinks the penalty
    t["d_rand"] = t.penalty_random - t.penalty_none        # control
    t["d_within"] = t.within_leace - t.within_none         # collateral damage
    t["d_cross"] = t.cross_leace - t.cross_none
    return t.reset_index()


def ttest(x, popmean=0.0):
    x = np.asarray(x, float)
    n = len(x); h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return x.mean(), x.mean() - h, x.mean() + h, stats.ttest_1samp(x, popmean).pvalue


# test name -> (column, null value)
TESTS = {
    "penalty_none": ("penalty_none", 0.0),      # is there a cross-stain penalty?
    "penalty_leace": ("penalty_leace", 0.0),    # does any remain after erasure?
    "d_penalty": ("d_penalty", 0.0),
    "d_rand": ("d_rand", 0.0),
    "d_within": ("d_within", 0.0),
    "d_cross": ("d_cross", 0.0),
    "stain_leace": ("stain_leace", 0.5),        # erasure check: stain probe at chance
}

if __name__ == "__main__":
    src, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    t = paired_table(pd.read_csv(src))
    t.to_csv(os.path.join(out, "stain_erasure_paired.csv"), index=False)

    rows = []
    for mod, g in t.groupby("model"):
        for name, (col, mu0) in TESTS.items():
            m, lo, hi, p = ttest(g[col], mu0)
            rows.append(dict(model=mod, test=name, mean=m, lo=lo, hi=hi, p=p, n_folds=len(g)))
    r = pd.DataFrame(rows)
    r["p_holm"] = r.groupby("test").p.transform(lambda s: holm(s.fillna(1).values))
    r.loc[r.test == "stain_leace", "p_holm"] = np.nan
    r.to_csv(os.path.join(out, "stain_erasure_tests.csv"), index=False)

    f = t.groupby("fold").mean(numeric_only=True)        # mean over encoders per fold
    pooled = []
    for name, (col, mu0) in TESTS.items():
        m, lo, hi, p = ttest(f[col], mu0)
        pooled.append(dict(test=name, mean=m, lo=lo, hi=hi, p=p, n_folds=len(f),
                           n_encoders=t.model.nunique(),
                           n_encoders_negative=int((t.groupby("model")[col].mean() < mu0).sum())))
    pool = pd.DataFrame(pooled)
    tst = pool.test != "stain_leace"                       # erasure check, not a hypothesis
    pool.loc[tst, "p_holm"] = holm(pool.loc[tst, "p"].values)
    pool.to_csv(os.path.join(out, "stain_erasure_pooled.csv"), index=False)

    frac = -f.d_penalty.mean() / f.penalty_none.mean()
    print(pool.round(4).to_string(index=False))
    print(f"\nfraction of the pooled penalty removed by LEACE: {frac:.3f}")