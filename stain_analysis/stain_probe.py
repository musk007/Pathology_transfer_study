"""
Stain-versus-content probe on the paired FNAC cohort.

    python stain_probe.py --features_dir /l/users/roba.majzoub/scale/features

The question: does an encoder's feature space encode the STAIN more strongly
than it encodes the DIAGNOSIS?

The paired FNAC subsets are the only place this can be asked cleanly -- same
patients, same cells, count-matched per class, identical fold assignment, with
only the stain differing (MGG is Romanowsky; PAP is hematoxylin-based, like
H&E). So for each encoder we pool the two subsets and run two probes on the
SAME feature matrix and the SAME folds:

    content : predict benign vs malignant   (the task)
    stain   : predict MGG vs PAP            (the nuisance variable)

Both are balanced binary problems, so 50 is chance for each and the two numbers
are directly comparable.

    stain high, content low  -> representation dominated by colour
    stain low,  content high -> stain-invariant, cell-level representation
    both high                -> both are encoded; separable but entangled

We also report content accuracy trained on one stain and tested on the other
(cross-stain transfer), which is the practical question: does a probe fitted on
Romanowsky-stained cells work on hematoxylin-stained ones?
"""

import os
import glob
import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import balanced_accuracy_score

C_GRID = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1e3, 1e4]


def load(path, normalize=True):
    d = torch.load(path, map_location="cpu")
    X = d.get("features", d.get("image_features")).float()
    if normalize and not str(d.get("feature_type", "")).startswith("handcrafted"):
        X = torch.nn.functional.normalize(X, dim=-1)
    X = X.numpy()
    if X.shape[0] != len(d["labels"]):
        raise ValueError(f"{X.shape[0]} features vs {len(d['labels'])} labels")
    return {
        "X": X,
        "y": np.array([str(l) for l in d["labels"]]),
        "patients": np.array([str(p) for p in d.get("patients", [""] * len(X))]),
        "folds": np.array(d.get("folds", [-1] * len(X))),
    }


def fit_predict(X_tr, y_tr, g_tr, X_te, seed=0):
    """Same protocol as the main probe: C tuned inside train, patient-grouped."""
    pipe = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=20000, tol=1e-3, class_weight="balanced"),
    )
    n_groups = len(set(g_tr))
    if n_groups > 4:
        cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
        search = GridSearchCV(pipe, {"logisticregression__C": C_GRID}, cv=cv,
                              scoring="balanced_accuracy", n_jobs=4)
        search.fit(X_tr, y_tr, groups=g_tr)
        best = search.best_params_["logisticregression__C"]
    else:                                   # too few patients to group-split
        print(f"    note: only {n_groups} patients in train, skipping C search")
        best = 1.0
    pipe.set_params(logisticregression__C=best)
    pipe.fit(X_tr, y_tr)
    return pipe.predict(X_te), best


def run_model(mgg_path, pap_path, seed=0):
    a, b = load(mgg_path), load(pap_path)
    assert (a["patients"] == b["patients"]).all(), "MGG/PAP rows misaligned"
    assert (a["folds"] == b["folds"]).all(), "fold assignments differ"

    for name, d_ in (("MGG", a), ("PAP", b)):
        m = pd.DataFrame({"p": d_["patients"], "f": d_["folds"]}).groupby("p")["f"].nunique()
        assert (m == 1).all(), f"{name}: patients split across folds: {list(m[m>1].index)}"

    X = np.concatenate([a["X"], b["X"]])
    y = np.concatenate([a["y"], b["y"]])                    # diagnosis
    stain = np.array(["MGG"] * len(a["y"]) + ["PAP"] * len(b["y"]))
    pat = np.concatenate([a["patients"], b["patients"]])
    fold = np.concatenate([a["folds"], b["folds"]])

    out = []
    for k in sorted({f for f in fold if f >= 0}):
        te, tr = fold == k, fold != k

        # 1. content: benign vs malignant, both stains pooled
        pred, C_c = fit_predict(X[tr], y[tr], pat[tr], X[te], seed)
        content = balanced_accuracy_score(y[te], pred)

        # 2. stain: MGG vs PAP, same features, same folds
        pred, C_s = fit_predict(X[tr], stain[tr], pat[tr], X[te], seed)
        stain_acc = balanced_accuracy_score(stain[te], pred)

        # 3. cross-stain content transfer, both directions
        cross = {}
        for src, dst in (("MGG", "PAP"), ("PAP", "MGG")):
            tr_m = tr & (stain == src)
            te_m = te & (stain == dst)
            if len(set(y[tr_m])) < 2 or te_m.sum() == 0:
                cross[f"{src}2{dst}"] = np.nan
                continue
            pred, _ = fit_predict(X[tr_m], y[tr_m], pat[tr_m], X[te_m], seed)
            cross[f"{src}2{dst}"] = balanced_accuracy_score(y[te_m], pred)

        # 4. within-stain content, as the reference for the cross numbers
        within = {}
        for s in ("MGG", "PAP"):
            tr_m, te_m = tr & (stain == s), te & (stain == s)
            if len(set(y[tr_m])) < 2 or te_m.sum() == 0:
                within[s] = np.nan
                continue
            pred, _ = fit_predict(X[tr_m], y[tr_m], pat[tr_m], X[te_m], seed)
            within[s] = balanced_accuracy_score(y[te_m], pred)

        out.append({"fold": int(k), "content": content, "stain": stain_acc,
                    "content_C": C_c, "stain_C": C_s,
                    "within_MGG": within["MGG"], "within_PAP": within["PAP"],
                    **cross, "n_test": int(te.sum())})
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features_dir", required=True)
    ap.add_argument("--out", default="stain_probe.csv")
    ap.add_argument("--mgg_suffix", default="fnac_paired_mgg")
    ap.add_argument("--pap_suffix", default="fnac_paired_pap")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = []
    for mgg in sorted(glob.glob(os.path.join(args.features_dir,
                                             f"*_{args.mgg_suffix}.pt"))):
        model = os.path.basename(mgg)[:-len(f"_{args.mgg_suffix}.pt")]
        pap = os.path.join(args.features_dir, f"{model}_{args.pap_suffix}.pt")
        if not os.path.exists(pap):
            print(f"{model}: no PAP counterpart, skipping")
            continue
        try:
            for r in run_model(mgg, pap, args.seed):
                rows.append({"model": model, **r})
            mine = [r for r in rows if r["model"] == model]
            print(f"{model:14s} content {np.mean([r['content'] for r in mine]):.3f}  "
                  f"stain {np.mean([r['stain'] for r in mine]):.3f}  "
                  f"({len(mine)} folds)")
        except Exception as e:
            print(f"{model:14s} FAILED: {type(e).__name__}: {e}")

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"\n-> {args.out}")

    if len(df):
        agg = df.groupby("model")[["content", "stain", "within_MGG", "within_PAP",
                                   "MGG2PAP", "PAP2MGG"]].mean()
        agg["stain_minus_content"] = agg["stain"] - agg["content"]
        agg["cross_penalty"] = (agg[["within_MGG", "within_PAP"]].mean(axis=1)
                                - agg[["MGG2PAP", "PAP2MGG"]].mean(axis=1))
        print("\nmean over folds (balanced accuracy; 0.5 = chance for both):")
        print((agg * 100).round(1).to_string())
        print("\nstain_minus_content > 0 : stain is easier to read off the "
              "features than the diagnosis")
        print("cross_penalty           : accuracy lost when the probe is fitted "
              "on one stain and tested on the other")