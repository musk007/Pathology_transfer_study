"""
Cross-site control for the preparation experiment (reviewer concern 1a).

    python site_transfer.py --features_dir /l/users/roba.majzoub/scale/features \
        --csv /l/users/roba.majzoub/scale/preprocessed/fnac_h.csv --key fnac_pap_h \
        --prep_csv /home/roba.majzoub/research/scale/isbi_analysis/coral/prep_coral_h.csv \
        --out_dir site_transfer_h

    # same on the original-colour features
    python site_transfer.py --features_dir ... --csv .../fnac.csv --key fnac_pap \
        --out_dir site_transfer

QUESTION. BreakHis <-> FNAC transfer falls to near chance, but the two datasets
differ in cohort, site, scanner and label definition as well as preparation.
This script measures how much accuracy is lost by changing ONLY the cohort/site
while preparation, stain (Pap), organ, task and label definition stay fixed:
train on some FNAC sites, test on FNAC sites the probe has never seen.
The part of the cross-preparation penalty that exceeds this cross-site penalty
is the part a site/cohort shift cannot account for.

DESIGN. Both conditions are scored on the SAME test patches:
    within : out-of-fold predictions from the existing patient-wise folds
             (the `folds` stored in the .pt). Test sites were seen in training,
             test patients were not -- the reference used everywhere else.
    cross  : site-grouped 5-fold split (StratifiedGroupKFold, groups = site).
             Test sites were never seen in training.
    penalty_j = BA_within(site-fold j) - BA_cross(site-fold j)
Site folds are built once from the csv and are identical for every encoder.
Probes use stain_probe.fit_predict, the same function prep_coral.py uses, so
the cross-site and cross-preparation penalties come from the same probe.

The csv must be the one whose image paths match the .pt files:
fnac.csv for fnac_pap, fnac_h.csv for fnac_pap_h.

Outputs (out_dir)
    site_folds.csv          site -> site fold, with patients/patches per class
    site_transfer.csv       model x site_fold: within, cross, penalty
    site_transfer_tests.csv per model: t-test of penalty over site folds, Holm
    site_transfer_pooled.csv mean over encoders per site fold, folds as units
"""

import os
import glob
import argparse

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import StratifiedGroupKFold

from stain_probe import fit_predict

N_SITE_FOLDS = 5
MIN_PAT_PER_CLASS = 2      # every site fold must hold >= this many patients per class


def norm_site(s):
    """'Lokmanya Tilak MMC,Mumbai' and 'Lokmanya Tilak MMC, Mumbai' are one site."""
    return s.astype(str).str.replace(r"\s*,\s*", ", ", regex=True).str.strip()


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); out = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1, (m - i) * p[j])); out[j] = run
    return out


# ------------------------------------------------------------------ site folds
def make_site_folds(csv, stain, seed=0):
    df = pd.read_csv(csv)
    if stain != "all":
        df = df[df["stain"] == stain]
    df = df.assign(site=norm_site(df["site"])).reset_index(drop=True)

    cv = StratifiedGroupKFold(N_SITE_FOLDS, shuffle=True, random_state=seed)
    df["site_fold"] = -1
    for k, (_, te) in enumerate(cv.split(df, df["class"].astype(str), df["site"])):
        df.loc[te, "site_fold"] = k

    # every fold needs both classes, or balanced accuracy is undefined there
    per = df.groupby(["site_fold", "class"])["patient"].nunique().unstack(fill_value=0)
    if (per < MIN_PAT_PER_CLASS).any().any():
        raise SystemExit(f"site folds lack a class (<{MIN_PAT_PER_CLASS} patients):\n{per}")

    summary = (df.groupby(["site_fold", "site", "class"])
                 .agg(patients=("patient", "nunique"), patches=("image", "size"))
                 .unstack("class", fill_value=0))
    summary.columns = [f"{a}_{b}" for a, b in summary.columns]
    return df.set_index("image")[["site", "site_fold"]], summary.reset_index()


# ------------------------------------------------------------------ features
def load(path, site_map):
    d = torch.load(path, map_location="cpu")
    X = d.get("features", d.get("image_features")).float()
    if not str(d.get("feature_type", "")).startswith("handcrafted"):
        X = torch.nn.functional.normalize(X, dim=-1)   # as linear_probe.load
    paths = [str(p) for p in d["image_paths"]]
    missing = sum(p not in site_map.index for p in paths)
    if missing:
        raise ValueError(f"{missing}/{len(paths)} image paths not in the csv; "
                         "use the csv that matches --key")
    m = site_map.loc[paths]
    out = {"X": X.numpy(),
           "y": np.array([str(l) for l in d["labels"]]),
           "pat": np.array([str(p) for p in d["patients"]]),
           "fold": np.asarray(d["folds"]),
           "site_fold": m["site_fold"].to_numpy()}
    if (out["fold"] < 0).any():
        raise ValueError("rows without a patient fold")
    return out


def oof_predict(D, fold_key, seed):
    """Every patch predicted once by a probe that never saw its fold."""
    pred = np.empty(len(D["y"]), dtype=object)
    for k in np.unique(D[fold_key]):
        te, tr = D[fold_key] == k, D[fold_key] != k
        pred[te], _ = fit_predict(D["X"][tr], D["y"][tr], D["pat"][tr],
                                  D["X"][te], seed)
    return pred


def run_model(D, seed=0):
    within = oof_predict(D, "fold", seed)          # sites seen, patients unseen
    cross = oof_predict(D, "site_fold", seed)      # sites unseen
    rows = []
    for j in np.unique(D["site_fold"]):
        te = D["site_fold"] == j
        w = balanced_accuracy_score(D["y"][te], within[te].astype(str))
        c = balanced_accuracy_score(D["y"][te], cross[te].astype(str))
        rows.append({"site_fold": int(j), "within": w, "cross": c,
                     "penalty": w - c, "n_test": int(te.sum())})
    return rows


# ------------------------------------------------------------------ stats
def ttest(x):
    x = np.asarray(x, float)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), x.mean() - h, x.mean() + h, stats.ttest_1samp(x, 0).pvalue


def summarise(df, prep_csv, out_dir):
    enc = df[df.model != "handcrafted"]

    rows = []
    for m, g in df.groupby("model"):
        mu, lo, hi, p = ttest(g.penalty)
        rows.append(dict(model=m, within=g.within.mean(), cross=g.cross.mean(),
                         penalty=mu, lo=lo, hi=hi, p=p))
    t = pd.DataFrame(rows)
    isf = t.model == "handcrafted"
    t.loc[~isf, "p_holm"] = holm(t.loc[~isf, "p"].values)
    t.to_csv(os.path.join(out_dir, "site_transfer_tests.csv"), index=False)

    f = enc.groupby("site_fold")[["within", "cross", "penalty"]].mean()
    mu, lo, hi, p = ttest(f.penalty)
    pooled = pd.DataFrame([dict(test="cross-site penalty (within - cross)",
                                mean=mu, lo=lo, hi=hi, p=p, n_folds=len(f),
                                n_encoders=enc.model.nunique(),
                                within=f.within.mean(), cross=f.cross.mean())])

    # side by side with the cross-preparation penalty on the same target (FNAC).
    # Different fold structures, so this is a comparison of two estimates with
    # their CIs, not a paired test.
    if prep_csv:
        pc = pd.read_csv(prep_csv)
        pc = pc[pc.model != "handcrafted"]
        wi = (pc[(pc.condition == "within") & (pc.direction == "fnac->fnac")]
              .groupby("fold").ba.mean())
        for cond in ["raw", "coral"]:
            cr = (pc[(pc.condition == cond) & (pc.direction == "breakhis->fnac")]
                  .groupby("fold").ba.mean())
            mu, lo, hi, p = ttest(wi - cr)
            pooled.loc[len(pooled)] = dict(
                test=f"cross-preparation penalty, breakhis->fnac ({cond})",
                mean=mu, lo=lo, hi=hi, p=p, n_folds=len(cr),
                n_encoders=pc.model.nunique(), within=wi.mean(), cross=cr.mean())

    pooled.to_csv(os.path.join(out_dir, "site_transfer_pooled.csv"), index=False)
    return t, pooled


# ------------------------------------------------------------------ main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features_dir", required=True)
    ap.add_argument("--csv", required=True, help="fnac.csv or fnac_h.csv (must match --key)")
    ap.add_argument("--key", default="fnac_pap_h", help="dataset key in <model>_<key>.pt")
    ap.add_argument("--stain", default="PAP", choices=["PAP", "MGG", "all"])
    ap.add_argument("--prep_csv", default=None, help="prep_coral output, for the side-by-side")
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--out_dir", default="site_transfer")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    site_map, folds = make_site_folds(a.csv, a.stain, a.seed)
    folds.to_csv(os.path.join(a.out_dir, "site_folds.csv"), index=False)
    print(f"{site_map.site.nunique()} sites -> {N_SITE_FOLDS} site folds")
    print(folds.to_string(index=False))

    files = sorted(glob.glob(os.path.join(a.features_dir, f"*_{a.key}.pt")))
    rows = []
    for f in files:
        m = os.path.basename(f)[:-len(f"_{a.key}.pt")]
        if a.models and m not in a.models:
            continue
        try:
            r = run_model(load(f, site_map), a.seed)
            rows += [{"model": m, **x} for x in r]
            g = pd.DataFrame(r)
            print(f"{m:14s} within {g.within.mean():.3f}  cross-site {g.cross.mean():.3f}  "
                  f"penalty {g.penalty.mean():+.3f}")
        except Exception as e:
            print(f"{m:14s} FAILED: {type(e).__name__}: {e}")

    if not rows:
        raise SystemExit(f"no results; looked for *_{a.key}.pt in {a.features_dir}")
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out_dir, "site_transfer.csv"), index=False)

    t, pooled = summarise(df, a.prep_csv, a.out_dir)
    pd.set_option("display.width", 200)
    print("\nper encoder (penalty = within - cross-site, t-test over site folds):")
    print(t.round(4).to_string(index=False))
    print("\npooled over encoders (site folds / patient folds as units):")
    print(pooled.round(4).to_string(index=False))
    print(f"\n-> {a.out_dir}/site_folds.csv, site_transfer.csv, "
          "site_transfer_tests.csv, site_transfer_pooled.csv")