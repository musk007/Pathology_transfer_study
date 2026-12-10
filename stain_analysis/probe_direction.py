"""
Do BreakHis and FNAC probes use the same benign-vs-malignant direction?
(reviewer concern 1b: backs the claim that the discriminative direction differs
between sectioned tissue and aspirates)

    python probe_direction.py --features_dir /l/users/roba.majzoub/scale/features \
        --breakhis_key breakhis_h --fnac_key fnac_pap_h --out probe_direction_h.csv

Per encoder and fold k (training folds != k on both sides, as in prep_coral.py):
  1. standardise BOTH datasets with one shared, class- and domain-balanced
     scaler fitted on their training folds, then fit the probe on each dataset
     in that shared space (same LR + C grid as stain_probe.fit_predict) and
     compare the coefficients directly.
     (v1 mapped per-dataset weights back with coef / scale_; near-constant
     feature dimensions made 1/scale_ explode, so one dimension dominated the
     cosine -- seen as +/-0.99 cosines and negative reliabilities.)
  2. cos_cross = cosine(w_breakhis, w_fnac).
  3. Reliability: split each training set into two patient-disjoint halves,
     fit a probe on each, take their cosine (half_*, reported as is) and step
     it up to full size with Spearman-Brown, r = 2c / (1 + c) (rel_*). This is
     how similar two probes from the SAME dataset are, i.e. the ceiling
     cos_cross could reach given noise.
  4. cos_corrected = cos_cross / sqrt(r_breakhis * r_fnac)
     ~1 : same direction, the low cross transfer comes from elsewhere
     ~0 : the two preparations separate benign/malignant along unrelated axes
Chance level for two random directions is 0 +/- 1/sqrt(d).

Long runs: results are written after every encoder, and encoders already in
--out are skipped on restart.
"""

import os
import argparse

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline

from stain_probe import C_GRID
from prep_coral import load_domain


def fit_direction(X, y, g, seed=0):
    """stain_probe.fit_predict's LR + C search, on already shared-standardised X."""
    pipe = make_pipeline(LogisticRegression(max_iter=20000, tol=1e-3, class_weight="balanced"))
    if len(set(g)) > 4:
        cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
        s = GridSearchCV(pipe, {"logisticregression__C": C_GRID}, cv=cv,
                         scoring="balanced_accuracy", n_jobs=4)
        s.fit(X, y, groups=g)
        pipe.set_params(logisticregression__C=s.best_params_["logisticregression__C"])
    pipe.fit(X, y)
    lr = pipe.named_steps["logisticregression"]
    return lr.coef_.ravel(), list(lr.classes_)


def cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def half_split(pat, seed):
    """Two patient-disjoint halves of the training rows."""
    u = np.unique(pat)
    rng = np.random.default_rng(seed)
    h = set(rng.choice(u, len(u) // 2, replace=False))
    a = np.isin(pat, list(h))
    return a, ~a


def reliability(D, tr, seed):
    a, b = half_split(D["pat"][tr], seed)
    X, y, g = D["X"][tr], D["y"][tr], D["pat"][tr]
    if len(set(y[a])) < 2 or len(set(y[b])) < 2:
        return np.nan, np.nan
    c = cos(fit_direction(X[a], y[a], g[a], seed)[0],
            fit_direction(X[b], y[b], g[b], seed)[0])
    return c, (2 * c / (1 + c) if c > 0 else np.nan)   # raw, Spearman-Brown


def shared_scaler(Xb, yb, Xf, yf):
    """Mean/SD of an equal mixture of the two domains, classes weighted equally
    inside each (as prep_coral.balanced_moments), so neither dataset's size or
    class ratio sets the scale."""
    def mom(X, y):
        w = np.zeros(len(y))
        for c in np.unique(y):
            w[y == c] = 1.0 / ((y == c).sum() * len(np.unique(y)))
        mu = w @ X
        return mu, w @ (X - mu) ** 2
    (mb, vb), (mf, vf) = mom(Xb, yb), mom(Xf, yf)
    mu = (mb + mf) / 2
    sd = np.sqrt((vb + vf) / 2 + ((mb - mf) / 2) ** 2)
    sd[sd == 0] = 1.0
    return lambda X: (X - mu) / sd


def run_model(dom, seed=0):
    rows = []
    for k in sorted(set(dom["breakhis"]["fold"]) & set(dom["fnac"]["fold"])):
        B0, F0 = dom["breakhis"], dom["fnac"]
        tb, tf = B0["fold"] != k, F0["fold"] != k
        z = shared_scaler(B0["X"][tb], B0["y"][tb], F0["X"][tf], F0["y"][tf])
        B, F = {**B0, "X": z(B0["X"])}, {**F0, "X": z(F0["X"])}
        wb, cb = fit_direction(B["X"][tb], B["y"][tb], B["pat"][tb], seed)
        wf, cf = fit_direction(F["X"][tf], F["y"][tf], F["pat"][tf], seed)
        if cb != cf:
            raise ValueError(f"class names differ: {cb} vs {cf}")
        (hb, rb), (hf, rf) = reliability(B, tb, seed), reliability(F, tf, seed)
        c = cos(wb, wf)
        rows.append({"fold": int(k), "cos_cross": c, "half_breakhis": hb, "half_fnac": hf,
                     "rel_breakhis": rb, "rel_fnac": rf,
                     "cos_corrected": c / np.sqrt(rb * rf) if rb > 0 and rf > 0 else np.nan,
                     "chance_sd": 1 / np.sqrt(len(wb))})
    return rows


def ci(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), x.mean() - h, x.mean() + h


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features_dir", required=True)
    ap.add_argument("--breakhis_key", default="breakhis_h")
    ap.add_argument("--fnac_key", default="fnac_pap_h")
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--max_per_domain", type=int, default=10000)   # as prep_coral.py
    ap.add_argument("--out", default="probe_direction_h.csv")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    suffix = f"_{a.breakhis_key}.pt"
    models = sorted(f[:-len(suffix)] for f in os.listdir(a.features_dir) if f.endswith(suffix))
    models = [m for m in models if m != "handcrafted" and (not a.models or m in a.models)]

    rows = []
    if os.path.isfile(a.out):                       # resume after an interruption
        rows = pd.read_csv(a.out).to_dict("records")
        print(f"resuming: {len({r['model'] for r in rows})} encoders already in {a.out}")
    done = {r["model"] for r in rows}
    for m in models:
        if m in done:
            continue
        fn = os.path.join(a.features_dir, f"{m}_{a.fnac_key}.pt")
        if not os.path.exists(fn):
            print(f"{m}: no {a.fnac_key} features, skipping"); continue
        try:
            dom = {"breakhis": load_domain(os.path.join(a.features_dir, f"{m}{suffix}"),
                                           None, a.max_per_domain, a.seed),
                   "fnac": load_domain(fn, None, a.max_per_domain, a.seed)}
            r = run_model(dom, a.seed)
            rows += [{"model": m, **x} for x in r]
            pd.DataFrame(rows).to_csv(a.out, index=False)       # save after every encoder
            g = pd.DataFrame(r)
            print(f"{m:14s} cos {g.cos_cross.mean():+.3f}  reliability BH {g.rel_breakhis.mean():.3f} "
                  f"FNAC {g.rel_fnac.mean():.3f}  corrected {g.cos_corrected.mean():+.3f}")
        except Exception as e:
            print(f"{m:14s} FAILED: {type(e).__name__}: {e}")

    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    if len(df):
        cols = ["cos_cross", "half_breakhis", "half_fnac", "cos_corrected"]
        print("\nmedian over encoders of the per-encoder mean over folds:")
        print(df.groupby("model")[cols].mean().median().round(3).to_string())
        f = df.groupby("fold")[cols].mean()
        print(f"\npooled over {df.model.nunique()} encoders (folds as units, 95% t-CI):")
        for col in f.columns:
            mu, lo, hi = ci(f[col])
            print(f"  {col:14s} {mu:+.3f} [{lo:+.3f}, {hi:+.3f}]")
        print(f"  chance (random directions): 0 +/- {df.chance_sd.mean():.3f}")
    print(f"\n-> {a.out}")