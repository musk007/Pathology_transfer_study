"""
Per-class recall: do cell-pretrained encoders hold an advantage only on the
cell types they were pretrained on?

    python nuc_crop_analysis.py --features_dir /l/users/roba.majzoub/scale/features

Implements PREREGISTRATION.md section 6.1. The class partition below is fixed
in advance and must not be edited after seeing the output.

THE QUESTION. DinoBloom ranks second of fourteen on NuCLS overall while sitting
near the bottom on every tissue dataset. Two explanations fit that: either
cell-pretrained encoders transfer some general nucleus-level competence, or
they recognise specifically the cell types they were trained on -- immune cells
-- across a stain and preparation they have never seen. Aggregate accuracy
cannot separate these; per-class recall can.

    immune classes      lymphocyte, plasma_cell, macrophage, neutrophil,
                        eosinophil          <- present in blood-smear pretraining
    tissue-only classes tumor, fibroblast, vascular_endothelium, myoepithelium,
                        ductal_epithelium, mitotic_figure, apoptotic_body

The statistic is the difference of differences:

    delta = [cell_enc - tissue_FM] on immune
          - [cell_enc - tissue_FM] on tissue-only

A positive delta means the cell encoders' advantage is specific to the classes
they were pretrained on. Declared material at >= 0.05 with a bootstrap CI
excluding zero.

PanNuke replicates the test in reduced form: `inflammatory` is its immune class
and the other four are tissue-only. A result on NuCLS alone is reported as
unreplicated.
"""

import os
import glob
import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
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
MIN_CLASS_COUNT = 100          # classes below this are excluded before analysis
MATERIAL = 0.05

CELL_ENCODERS = {"dinobloom", "redDino", "reddino", "cellvit"}
TISSUE_FMS = {"uni", "virchow", "gigapath", "optimus", "phikon", "conch", "keep"}

C_GRID = [1e-2, 1e-1, 1, 10, 100]
INST_RE = None


def load(path, normalize=True):
    d = torch.load(path, map_location="cpu")
    X = d.get("features", d.get("image_features")).float()
    if normalize and not str(d.get("feature_type", "")).startswith("handcrafted"):
        X = torch.nn.functional.normalize(X, dim=-1)
    X = X.numpy()
    y = np.array([str(v) for v in d["labels"]])
    if X.shape[0] != len(y):
        raise ValueError(f"{X.shape[0]} features vs {len(y)} labels")

    groups = np.array([str(v) for v in d.get("patients", [""] * len(X))])
    if not any(g not in ("", "nan") for g in groups):
        # PanNuke has no patient ids; group by source patch so nuclei from one
        # 256x256 tile cannot straddle the split
        import re
        m = [re.match(r"^(.*)_inst\d+\.png$", os.path.basename(str(p)))
             for p in d.get("image_paths", [])]
        if m and all(m):
            groups = np.array([x.group(1) for x in m])

    return {"X": X, "y": y, "groups": groups,
            "splits": np.array([str(s) for s in d.get("splits", [""] * len(X))]),
            "folds": np.asarray(d.get("folds", [-1] * len(X)))}


def folds_of(d):
    """Same partition logic as linear_probe.py."""
    if (d["folds"] >= 0).any():
        return [(d["folds"] == k) for k in sorted(set(d["folds"][d["folds"] >= 0]))]

    uniq = set(d["splits"])
    if uniq and all(s.startswith("fold") and s[4:].isdigit() for s in uniq):
        return [(d["splits"] == s) for s in sorted(uniq)]

    g = pd.Series(d["groups"]).astype(str)
    grouped = g.nunique() > 5 and not g.isin(["", "nan"]).all()
    cv = (StratifiedGroupKFold(5, shuffle=True, random_state=0) if grouped
          else StratifiedKFold(5, shuffle=True, random_state=0))
    args_ = ((d["X"], d["y"], g) if grouped else (d["X"], d["y"]))
    out = []
    for _, te in cv.split(*args_):
        m = np.zeros(len(d["y"]), dtype=bool)
        m[te] = True
        out.append(m)
    return out


def per_class_recall(d, seed=0):
    """Leave-one-fold-out; returns recall per class, averaged over folds."""
    classes = sorted(set(d["y"]))
    acc = {c: [] for c in classes}

    for te in folds_of(d):
        tr = ~te
        pipe = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=20000, tol=1e-3, class_weight="balanced"))
        gs = GridSearchCV(pipe, {"logisticregression__C": C_GRID},
                          cv=StratifiedKFold(3, shuffle=True, random_state=seed),
                          scoring="balanced_accuracy", n_jobs=4)
        gs.fit(d["X"][tr], d["y"][tr])
        pred = gs.best_estimator_.predict(d["X"][te])

        for c in classes:
            m = d["y"][te] == c
            if m.sum() == 0:            # class absent from this fold
                continue
            acc[c].append(recall_score(d["y"][te] == c, pred == c, zero_division=0))

    return {c: float(np.mean(v)) for c, v in acc.items() if v}


def difference_of_differences(rec, dataset, n_boot=5000, seed=0):
    """
    delta = (cell - tissueFM) on immune  -  (cell - tissueFM) on tissue-only

    Bootstrap resamples encoders within each family, which is the source of
    variability the claim is about: whether the pattern is a property of the
    families or of one or two particular models.
    """
    imm, tis = IMMUNE[dataset], TISSUE_ONLY[dataset]

    def fam_mean(models, classes):
        vals = [np.mean([rec[m][c] for c in classes if c in rec[m]])
                for m in models if m in rec]
        return np.array(vals)

    cell_i = fam_mean(CELL_ENCODERS, imm)
    cell_t = fam_mean(CELL_ENCODERS, tis)
    fm_i = fam_mean(TISSUE_FMS, imm)
    fm_t = fam_mean(TISSUE_FMS, tis)
    if min(len(cell_i), len(fm_i)) == 0:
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
        "cell_immune": cell_i.mean(), "fm_immune": fm_i.mean(),
        "cell_tissue": cell_t.mean(), "fm_tissue": fm_t.mean(),
        "gap_immune": cell_i.mean() - fm_i.mean(),
        "gap_tissue": cell_t.mean() - fm_t.mean(),
        "delta": delta, "ci_lo": lo, "ci_hi": hi,
        "material": bool(abs(delta) >= MATERIAL and (lo > 0 or hi < 0)),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features_dir", required=True)
    ap.add_argument("--datasets", nargs="+", default=["nucls", "pannuke"])
    ap.add_argument("--out_dir", default="analysis")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    summary, long_rows = [], []

    for ds in args.datasets:
        print(f"\n{'='*70}\n{ds}\n{'='*70}")
        rec = {}
        for f in sorted(glob.glob(os.path.join(args.features_dir, f"*_{ds}.pt"))):
            model = os.path.basename(f)[:-len(f"_{ds}.pt")]
            if model == "handcrafted":
                continue
            try:
                d = load(f)
            except Exception as e:
                print(f"  {model:14s} FAILED: {type(e).__name__}: {e}")
                continue

            # drop rare classes before the analysis, as pre-registered
            counts = pd.Series(d["y"]).value_counts()
            keep_cls = set(counts[counts >= MIN_CLASS_COUNT].index)
            m = np.isin(d["y"], list(keep_cls))
            d = {k: (v[m] if isinstance(v, np.ndarray) and len(v) == len(m) else v)
                 for k, v in d.items()}

            rec[model] = per_class_recall(d, args.seed)
            print(f"  {model:14s} {len(rec[model])} classes")
            for c, v in rec[model].items():
                long_rows.append({"dataset": ds, "model": model, "class": c,
                                  "recall": v,
                                  "group": ("immune" if c in IMMUNE[ds]
                                            else "tissue_only" if c in TISSUE_ONLY[ds]
                                            else "unassigned")})

        if not rec:
            continue

        tab = pd.DataFrame(rec).T
        cols = ([c for c in tab.columns if c in IMMUNE[ds]]
                + [c for c in tab.columns if c in TISSUE_ONLY[ds]])
        pd.set_option("display.width", 220)
        print("\nper-class recall (immune classes first):")
        print(tab[cols].round(3).to_string())

        r = difference_of_differences(rec, ds, seed=args.seed)
        if r:
            summary.append(r)
            print(f"\n  cell encoders   immune {r['cell_immune']:.3f}   "
                  f"tissue-only {r['cell_tissue']:.3f}")
            print(f"  tissue FMs      immune {r['fm_immune']:.3f}   "
                  f"tissue-only {r['fm_tissue']:.3f}")
            print(f"  gap             immune {r['gap_immune']:+.3f}   "
                  f"tissue-only {r['gap_tissue']:+.3f}")
            print(f"  DELTA {r['delta']:+.3f}  95% CI [{r['ci_lo']:+.3f}, "
                  f"{r['ci_hi']:+.3f}]  material: {r['material']}")

    pd.DataFrame(long_rows).to_csv(
        os.path.join(args.out_dir, "perclass_recall.csv"), index=False)
    s = pd.DataFrame(summary)
    s.to_csv(os.path.join(args.out_dir, "perclass_summary.csv"), index=False)

    if len(s):
        print(f"\n{'='*70}\nPRE-REGISTERED VERDICT\n{'='*70}")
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
    print(f"\n-> {args.out_dir}/perclass_recall.csv, perclass_summary.csv")