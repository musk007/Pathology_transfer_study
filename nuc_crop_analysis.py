"""
Per-class recall: do cell-pretrained encoders hold an advantage only on the
cell types they were pretrained on?

    python nuc_crop_analysis.py \
        --features_dir /l/users/roba.majzoub/scale/features \
        --results probe_results/all_results.csv \
        --datasets nucls pannuke

Implements PREREGISTRATION.md section 6.1. The class partition below is fixed
in advance and must not be edited after seeing the output.

THE QUESTION. DinoBloom ranks second of fourteen on NuCLS overall while sitting
near the bottom on every tissue dataset. Two explanations fit: either
cell-pretrained encoders transfer some general nucleus-level competence, or
they recognise specifically the cell types they were trained on -- immune cells
-- across a stain and preparation they have never seen. Aggregate accuracy
cannot separate these; per-class recall can.

    immune classes      lymphocyte, plasma_cell, macrophage, neutrophil,
                        eosinophil          <- present in blood-smear pretraining
    tissue-only classes tumor, fibroblast, vascular_endothelium, myoepithelium,
                        ductal_epithelium, mitotic_figure, apoptotic_body

The statistic is a difference of differences:

    delta = [cell_enc - tissue_FM] on immune
          - [cell_enc - tissue_FM] on tissue-only

The second term is what makes this a test of specificity rather than of
overall quality: a cell encoder that is simply better everywhere gives delta
near zero. Declared material at |delta| >= 0.05 with a bootstrap CI excluding
zero.

PanNuke replicates the test in reduced form -- `inflammatory` is its only
immune class -- so a result on NuCLS alone is reported as unreplicated.

COST. C is taken from the main probe rather than re-searched, which removes a
15-fold grid search; --max_train caps the training set per fold. Both trade a
small amount of fidelity for tractability on PanNuke's 190k crops, and neither
affects the comparison, since every encoder gets the same treatment.
"""

import os
import glob
import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---- fixed by the pre-registration; do not edit after seeing results --------
IMMUNE = {
    "nucls": {"lymphocyte", "plasma_cell", "macrophage", "neutrophil", "eosinophil"},
    "pannuke": {"inflammatory"},
}
TISSUE_ONLY = {
    "nucls": {"tumor", "fibroblast", "vascular_endothelium", "myoepithelium",
              "ductal_epithelium", "mitotic_figure", "apoptotic_body"},
    "pannuke": {"neoplastic", "connective", "epithelial", "dead"},
}
MIN_PER_FOLD = 20              # same rule as linear_probe.py: >= 20 in every fold         
MATERIAL = 0.05

CELL_ENCODERS = {"dinobloom", "redDino", "reddino"}
TISSUE_FMS = {"uni", "virchow", "gigapath", "optimus", "phikon", "conch", "keep"}


# --------------------------------------------------------------------- data
def load(path, normalize=True):
    d = torch.load(path, map_location="cpu")
    X = d.get("features", d.get("image_features")).float()
    if normalize and not str(d.get("feature_type", "")).startswith("handcrafted"):
        X = torch.nn.functional.normalize(X, dim=-1)
    X = X.numpy().astype(np.float32)

    y = np.array([str(v) for v in d["labels"]])
    if X.shape[0] != len(y):
        raise ValueError(f"{X.shape[0]} features vs {len(y)} labels")

    groups = np.array([str(v) for v in d.get("patients", [""] * len(X))])
    if not any(g not in ("", "nan") for g in groups):
        # PanNuke has no patient ids; group by source patch so that nuclei from
        # one 256x256 tile cannot straddle the split
        import re
        paths = d.get("image_paths", [])
        m = [re.match(r"^(.*)_inst\d+\.png$", os.path.basename(str(p))) for p in paths]
        if m and all(m) and len(m) == len(y):
            groups = np.array([x.group(1) for x in m])

    return {"X": X, "y": y, "groups": groups,
            "splits": np.array([str(s) for s in d.get("splits", [""] * len(X))]),
            "folds": np.asarray(d.get("folds", [-1] * len(X)))}


def drop_rare_classes(d, min_per_fold=MIN_PER_FOLD, seed=0):
    """Same rule as linear_probe.py: keep a class only if it has at least
    min_per_fold samples in every test fold."""
    folds = folds_of(d, seed)
    counts = pd.DataFrame({c: [(d["y"][te] == c).sum() for te in folds]
                           for c in set(d["y"])})
    keep = set(counts.columns[(counts >= min_per_fold).all()])
    dropped = sorted(set(d["y"]) - keep)
    m = np.isin(d["y"], list(keep))
    out = {k: (v[m] if isinstance(v, np.ndarray) and len(v) == len(m) else v)
           for k, v in d.items()}
    return out, dropped


def folds_of(d, seed=0):
    """Same partition logic as linear_probe.py."""
    if (d["folds"] >= 0).any():
        return [(d["folds"] == k) for k in sorted(set(d["folds"][d["folds"] >= 0]))]

    uniq = set(d["splits"])
    if uniq and all(s.startswith("fold") and s[4:].isdigit() for s in uniq):
        return [(d["splits"] == s) for s in sorted(uniq)]

    g = pd.Series(d["groups"]).astype(str)
    grouped = g.nunique() > 5 and not g.isin(["", "nan"]).all()
    cv = (StratifiedGroupKFold(5, shuffle=True, random_state=seed) if grouped
          else StratifiedKFold(5, shuffle=True, random_state=seed))
    args_ = (d["X"], d["y"], g) if grouped else (d["X"], d["y"])
    out = []
    for _, te in cv.split(*args_):
        m = np.zeros(len(d["y"]), dtype=bool)
        m[te] = True
        out.append(m)
    return out


# --------------------------------------------------------------------- probe
def per_class_recall(d, best_c=1.0, max_train=None, seed=0):
    """
    Leave-one-fold-out per-class recall at a fixed C.

    C comes from the main probe rather than a fresh search: this analysis
    decomposes a balanced accuracy that has already been computed, so
    re-tuning would cost fifteen times the compute and risk landing on a
    different operating point than the number it is meant to explain.
    """
    classes = sorted(set(d["y"]))
    acc = {c: [] for c in classes}
    rng = np.random.default_rng(seed)

    for te in folds_of(d, seed):
        tr = np.where(~te)[0]
        if max_train and len(tr) > max_train:
            tr = rng.choice(tr, max_train, replace=False)

        pipe = make_pipeline(
            StandardScaler(copy=False),
            LogisticRegression(C=best_c, max_iter=5000, tol=1e-3,
                               class_weight="balanced"))
        pipe.fit(d["X"][tr], d["y"][tr])
        pred = pipe.predict(d["X"][te])

        for c in classes:
            if (d["y"][te] == c).sum():
                acc[c].append(recall_score(d["y"][te] == c, pred == c,
                                           zero_division=0))
    return {c: float(np.mean(v)) for c, v in acc.items() if v}


# --------------------------------------------------------------------- stats
def difference_of_differences(rec, dataset, n_boot=5000, seed=0):
    """
    delta = (cell - tissueFM) on immune  -  (cell - tissueFM) on tissue-only

    The bootstrap resamples encoders within each family, since the claim is
    about the families rather than about particular models. With only three
    cell encoders the resample is coarse, so the per-model table should be
    reported alongside the interval.
    """
    imm, tis = IMMUNE[dataset], TISSUE_ONLY[dataset]

    def fam_mean(models, classes):
        vals = [np.mean([rec[m][c] for c in classes if c in rec[m]])
                for m in models if m in rec and any(c in rec[m] for c in classes)]
        return np.array(vals, dtype=float)

    cell_i, cell_t = fam_mean(CELL_ENCODERS, imm), fam_mean(CELL_ENCODERS, tis)
    fm_i, fm_t = fam_mean(TISSUE_FMS, imm), fam_mean(TISSUE_FMS, tis)

    # an empty family yields NaN, which would silently evaluate to
    # material=False and read as a genuine null result
    arrays = {"cell/immune": cell_i, "cell/tissue-only": cell_t,
              "FM/immune": fm_i, "FM/tissue-only": fm_t}
    bad = [k for k, a in arrays.items() if len(a) == 0 or not np.isfinite(a).all()]
    if bad:
        print(f"  WARNING: no retained classes for {bad}; delta is undefined")
        return None
    if len(cell_i) != len(cell_t) or len(fm_i) != len(fm_t):
        print("  WARNING: family membership differs between class groups; "
              "the paired bootstrap needs the same encoders in both")
        return None

    delta = (cell_i.mean() - fm_i.mean()) - (cell_t.mean() - fm_t.mean())

    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        ci = rng.integers(0, len(cell_i), len(cell_i))
        fi = rng.integers(0, len(fm_i), len(fm_i))
        boots[b] = ((cell_i[ci].mean() - fm_i[fi].mean())
                    - (cell_t[ci].mean() - fm_t[fi].mean()))
    lo, hi = np.percentile(boots, [2.5, 97.5])

    return {
        "dataset": dataset,
        "n_cell_encoders": len(cell_i), "n_tissue_fms": len(fm_i),
        "cell_immune": cell_i.mean(), "fm_immune": fm_i.mean(),
        "cell_tissue": cell_t.mean(), "fm_tissue": fm_t.mean(),
        "gap_immune": cell_i.mean() - fm_i.mean(),
        "gap_tissue": cell_t.mean() - fm_t.mean(),
        "delta": delta, "ci_lo": lo, "ci_hi": hi,
        "material": bool(abs(delta) >= MATERIAL and (lo > 0 or hi < 0)),
    }


def per_model_delta(rec, dataset):
    """Each encoder's own immune-minus-tissue-only difference."""
    imm, tis = IMMUNE[dataset], TISSUE_ONLY[dataset]
    rows = []
    for m, r in rec.items():
        i = [r[c] for c in imm if c in r]
        t = [r[c] for c in tis if c in r]
        if not i or not t:
            continue
        fam = ("cell" if m in CELL_ENCODERS else
               "histo" if m in TISSUE_FMS else "other")
        rows.append({"dataset": dataset, "model": m, "family": fam,
                     "immune": np.mean(i), "tissue_only": np.mean(t),
                     "immune_minus_tissue": np.mean(i) - np.mean(t)})
    return pd.DataFrame(rows).sort_values("immune_minus_tissue", ascending=False)


# --------------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features_dir", required=True)
    ap.add_argument("--datasets", nargs="+", default=["nucls", "pannuke"])
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--results", default=None,
                    help="all_results.csv; supplies best_C per model/dataset")
    ap.add_argument("--max_train", type=int, default=40000,
                    help="cap on training rows per fold; 0 disables")
    ap.add_argument("--out_dir", default="analysis")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    results_df = pd.read_csv(args.results) if args.results else None
    if results_df is None:
        print("No --results given: C defaults to 1.0 for every encoder.")
    if args.max_train:
        print(f"Training capped at {args.max_train} rows per fold, so per-class "
              f"recalls will not exactly reproduce the balanced accuracies in "
              f"the main table.")

    summary, long_rows, per_model = [], [], []

    for ds in args.datasets:
        print(f"\n{'=' * 72}\n{ds}\n{'=' * 72}")
        rec = {}

        for f in sorted(glob.glob(os.path.join(args.features_dir, f"*_{ds}.pt"))):
            model = os.path.basename(f)[:-len(f"_{ds}.pt")]
            if model == "handcrafted":
                continue
            if args.models and model not in args.models:
                continue

            try:
                d = load(f)
            except Exception as e:
                print(f"  {model:14s} FAILED: {type(e).__name__}: {e}")
                continue

            d, dropped = drop_rare_classes(d)
            if len(set(d["y"])) < 2:
                print(f"  {model:14s} SKIPPED: fewer than two classes survive")
                continue

            best_c = 1.0
            if results_df is not None:
                hit = results_df[(results_df.model == model)
                                 & (results_df.dataset == ds)]
                if len(hit):
                    best_c = float(hit["best_C"].mode().iloc[0])

            rec[model] = per_class_recall(d, best_c, args.max_train, args.seed)
            note = f"  dropped {dropped}" if dropped else ""
            print(f"  {model:14s} {len(rec[model])} classes  C={best_c:g}{note}")

            for c, v in rec[model].items():
                long_rows.append({
                    "dataset": ds, "model": model, "class": c, "recall": v,
                    "group": ("immune" if c in IMMUNE[ds]
                              else "tissue_only" if c in TISSUE_ONLY[ds]
                              else "unassigned")})

        if not rec:
            print("  no results for this dataset")
            continue

        tab = pd.DataFrame(rec).T
        cols = ([c for c in tab.columns if c in IMMUNE[ds]]
                + [c for c in tab.columns if c in TISSUE_ONLY[ds]])
        pd.set_option("display.width", 240)
        print(f"\nper-class recall ({len(IMMUNE[ds] & set(cols))} immune classes "
              f"first, then tissue-only):")
        print(tab[cols].round(3).to_string())

        pm = per_model_delta(rec, ds)
        per_model.append(pm)
        print("\nper encoder, immune minus tissue-only:")
        print(pm[["model", "family", "immune", "tissue_only",
                  "immune_minus_tissue"]].round(3).to_string(index=False))

        r = difference_of_differences(rec, ds, seed=args.seed)
        if r:
            summary.append(r)
            print(f"\n  cell encoders ({r['n_cell_encoders']})  immune "
                  f"{r['cell_immune']:.3f}   tissue-only {r['cell_tissue']:.3f}")
            print(f"  tissue FMs   ({r['n_tissue_fms']})  immune "
                  f"{r['fm_immune']:.3f}   tissue-only {r['fm_tissue']:.3f}")
            print(f"  gap                immune {r['gap_immune']:+.3f}   "
                  f"tissue-only {r['gap_tissue']:+.3f}")
            print(f"  DELTA {r['delta']:+.3f}  95% CI [{r['ci_lo']:+.3f}, "
                  f"{r['ci_hi']:+.3f}]  material: {r['material']}")

    pd.DataFrame(long_rows).to_csv(
        os.path.join(args.out_dir, "perclass_recall.csv"), index=False)
    if per_model:
        pd.concat(per_model).to_csv(
            os.path.join(args.out_dir, "perclass_per_model.csv"), index=False)
    s = pd.DataFrame(summary)
    s.to_csv(os.path.join(args.out_dir, "perclass_summary.csv"), index=False)

    if len(s):
        print(f"\n{'=' * 72}\nPRE-REGISTERED VERDICT\n{'=' * 72}")
        print(s[["dataset", "gap_immune", "gap_tissue", "delta",
                 "ci_lo", "ci_hi", "material"]].round(3).to_string(index=False))
        mats = s.set_index("dataset")["material"].to_dict()
        if mats.get("nucls") and mats.get("pannuke"):
            print("\n-> class-specific specialist advantage, replicated on PanNuke")
        elif mats.get("nucls"):
            print("\n-> effect on NuCLS only; report as UNREPLICATED")
        else:
            print("\n-> criterion not met: report 'no class-specific specialist "
                  "advantage detected' and remove claim (iv) from the abstract")

    print(f"\n-> {args.out_dir}/perclass_recall.csv, perclass_per_model.csv, "
          f"perclass_summary.csv")