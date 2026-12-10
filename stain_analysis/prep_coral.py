"""
Preparation contrast with moment alignment (CORAL) on the matched breast task.

    python prep_coral.py --features_dir /l/users/roba.majzoub/scale/features \
                         --fnac_csv /l/users/roba.majzoub/scale/preprocessed/fnac.csv \
                         --fnac_stain PAP

Task: benign vs malignant breast, in two preparations
    BreakHis (sectioned H&E)  <->  FNAC (aspirate cytology, PAP by default)

Question: how much of the cross-preparation drop is explained by a low-order
(mean / covariance) shift of the feature distribution?

Per encoder and per fold k (both datasets have patient-wise folds 0-4):
    within    : train domain A folds != k  -> test domain A fold k   (reference)
    raw       : train domain S folds != k  -> test domain T fold k
    mean      : as raw, S features shifted to T's mean        (1st order only)
    coral     : as raw, S features whitened with S covariance and recoloured
                with T covariance, then shifted to T's mean   (1st + 2nd order)
Both directions are run (BreakHis->FNAC and FNAC->BreakHis).

Leakage rules: alignment statistics come from TRAINING folds only, on both
sides (T's statistics use T folds != k, never the test fold). Moments are
class-balanced (each class weighted equally), so a different benign/malignant
ratio between domains is not mistaken for a domain shift. The probe never sees
target labels.

Read-out per (direction, condition):
    penalty  = within(T) - cross(S->T)
    residual = penalty after CORAL -> the part not explained by mean/covariance
               shift, attributed to preparation (+ stain, + cohort; see confounds)
"""

import os
import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score

from stain_probe import fit_predict


# ------------------------------------------------------------------ loading
def load_domain(path, keep_paths=None, max_n=None, seed=0):
    d = torch.load(path, map_location="cpu")
    X = d.get("features", d.get("image_features")).float()
    X = torch.nn.functional.normalize(X, dim=-1).numpy()
    paths = np.array([str(p) for p in d["image_paths"]])
    y = np.array([str(l) for l in d["labels"]])
    pat = np.array([str(p) for p in d.get("patients", [""] * len(X))])
    fold = np.array(d.get("folds", [-1] * len(X)))

    m = fold >= 0
    if keep_paths is not None:
        m &= np.isin(paths, list(keep_paths))
    X, y, pat, fold = X[m], y[m], pat[m], fold[m]

    # optional class-stratified subsample to bound probe run time
    if max_n and len(y) > max_n:
        rng = np.random.default_rng(seed)
        idx = []
        for c in np.unique(y):
            ci = np.flatnonzero(y == c)
            idx.append(rng.choice(ci, min(len(ci), max_n // len(np.unique(y))),
                                  replace=False))
        idx = np.sort(np.concatenate(idx))
        X, y, pat, fold = X[idx], y[idx], pat[idx], fold[idx]
    return {"X": X, "y": y, "pat": pat, "fold": fold}


# ------------------------------------------------------------------ moments
def balanced_moments(X, y, shrink):
    """Class-balanced mean and shrunk covariance."""
    classes = np.unique(y)
    w = np.zeros(len(y))
    for c in classes:
        w[y == c] = 1.0 / ((y == c).sum() * len(classes))
    mu = w @ X
    Xc = X - mu
    C = (Xc * w[:, None]).T @ Xc
    # shrink toward a scaled identity so the inverse square root is stable
    C = (1 - shrink) * C + shrink * (np.trace(C) / C.shape[0]) * np.eye(C.shape[0])
    return mu, C


def mat_pow(C, p):
    vals, vecs = np.linalg.eigh(C)
    vals = np.clip(vals, 1e-12, None)
    return (vecs * vals ** p) @ vecs.T


def aligners(Xs, ys, Xt, yt, shrink):
    mu_s, C_s = balanced_moments(Xs, ys, shrink)
    mu_t, C_t = balanced_moments(Xt, yt, shrink)
    A = mat_pow(C_s, -0.5) @ mat_pow(C_t, 0.5)
    return {
        "raw": lambda X: X,
        "mean": lambda X: X - mu_s + mu_t,
        "coral": lambda X: (X - mu_s) @ A + mu_t,
    }


def score(X_tr, y_tr, g_tr, X_te, y_te, seed):
    if len(set(y_tr)) < 2 or len(y_te) == 0:
        return np.nan
    pred, _ = fit_predict(X_tr, y_tr, g_tr, X_te, seed)
    return balanced_accuracy_score(y_te, pred)


# ------------------------------------------------------------------ main loop
def run_model(dom, shrink, seed=0):
    rows = []
    folds = sorted(set(dom["breakhis"]["fold"]) & set(dom["fnac"]["fold"]))
    for k in folds:
        for name, D in dom.items():                        # within references
            tr, te = D["fold"] != k, D["fold"] == k
            rows.append({"fold": int(k), "direction": f"{name}->{name}",
                         "condition": "within",
                         "ba": score(D["X"][tr], D["y"][tr], D["pat"][tr],
                                     D["X"][te], D["y"][te], seed)})

        for s, t in (("breakhis", "fnac"), ("fnac", "breakhis")):
            S, T = dom[s], dom[t]
            s_tr = S["fold"] != k
            t_tr, t_te = T["fold"] != k, T["fold"] == k
            al = aligners(S["X"][s_tr], S["y"][s_tr],
                          T["X"][t_tr], T["y"][t_tr], shrink)
            for cond, f in al.items():
                rows.append({"fold": int(k), "direction": f"{s}->{t}",
                             "condition": cond,
                             "ba": score(f(S["X"][s_tr]), S["y"][s_tr],
                                         S["pat"][s_tr],
                                         T["X"][t_te], T["y"][t_te], seed)})
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features_dir", required=True)
    ap.add_argument("--fnac_csv", required=True,
                    help="preprocessed fnac.csv, used to select the stain")
    ap.add_argument("--fnac_stain", default="PAP", choices=["PAP", "MGG", "all"])
    ap.add_argument("--breakhis_key", default="breakhis")
    ap.add_argument("--fnac_key", default="fnac")
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--shrink", type=float, default=0.1,
                    help="covariance shrinkage toward scaled identity")
    ap.add_argument("--max_per_domain", type=int, default=10000,
                    help="class-stratified cap per domain (0 = no cap)")
    ap.add_argument("--out", default="prep_coral.csv")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    fnac = pd.read_csv(args.fnac_csv)
    keep = (None if args.fnac_stain == "all"
            else set(fnac.loc[fnac["stain"] == args.fnac_stain, "image"].astype(str)))

    suffix = f"_{args.breakhis_key}.pt"
    models = sorted(f[:-len(suffix)] for f in os.listdir(args.features_dir)
                    if f.endswith(suffix))
    if args.models:
        models = [m for m in models if m in args.models]

    rows = []
    for m in models:
        bh = os.path.join(args.features_dir, f"{m}_{args.breakhis_key}.pt")
        fn = os.path.join(args.features_dir, f"{m}_{args.fnac_key}.pt")
        if not os.path.exists(fn):
            print(f"{m}: no FNAC features, skipping")
            continue
        try:
            dom = {"breakhis": load_domain(bh, None, args.max_per_domain, args.seed),
                   "fnac": load_domain(fn, keep, args.max_per_domain, args.seed)}
            for n, D in dom.items():
                print(f"{m:12s} {n:9s} n={len(D['y']):6d} "
                      f"classes={pd.Series(D['y']).value_counts().to_dict()}")
            rows += [{"model": m, "fnac_stain": args.fnac_stain, **r}
                     for r in run_model(dom, args.shrink, args.seed)]
        except Exception as e:
            print(f"{m:12s} FAILED: {type(e).__name__}: {e}")

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"\n-> {args.out}")

    if len(df):
        # penalty = within(target) - cross, per model x fold, then averaged
        w = df[df.condition == "within"].copy()
        w["target"] = w["direction"].str.split("->").str[1]
        c = df[df.condition != "within"].copy()
        c["target"] = c["direction"].str.split("->").str[1]
        c = c.merge(w[["model", "fold", "target", "ba"]].rename(columns={"ba": "within"}),
                    on=["model", "fold", "target"])
        c["penalty"] = c["within"] - c["ba"]
        summ = (c.pivot_table(index=["model", "direction"], columns="condition",
                              values="penalty") * 100).round(1)
        print("\ncross-preparation penalty (pp), mean over folds:")
        print(summ[["raw", "mean", "coral"]].to_string())