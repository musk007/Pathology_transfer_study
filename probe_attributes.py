"""
Level 2: morphologic attribute probing.

    python probe_attributes.py \
        --csv       /l/users/roba.majzoub/scale/preprocessed/wbc_attr.csv \
        --features  /l/users/roba.majzoub/scale/features \
        --audit     attribute_audit_wbc_attr.csv \
        --dataset   wbc_attr

Implements PREREGISTRATION.md section 6.2.

FILTERING is applied here rather than in a separate step, so the rule cannot
drift between runs. Attributes are dropped when class_baseline_ba >= 0.85:
those are recoverable from the cell-type label alone, so probing them
re-measures Level 1 rather than asking anything new. The threshold and the
audit file are inputs, not decisions made at run time.

THE REPORTED STATISTIC is headroom over the handcrafted floor,
    FM_ba - handcrafted_ba,
not raw accuracy. The audit showed the 110-d descriptor already reaches
0.59-0.94 on these attributes, so raw accuracy mostly measures how visible an
attribute is rather than what pretraining adds.

Attributes with majority_share > 0.90 are probed but flagged low-power: a
94/6 split leaves too few minority cases for a stable per-class recall.
"""

import os
import glob
import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# fixed by the pre-registration
CLASS_REDUNDANCY_MAX = 0.85
LOW_POWER_MAJORITY = 0.90
MIN_CLASS_COUNT = 20
C_GRID = [1e-2, 1e-1, 1, 10, 100]


def retained_attributes(audit_csv):
    a = pd.read_csv(audit_csv)
    keep = a[a["class_baseline_ba"] < CLASS_REDUNDANCY_MAX].copy()
    drop = a[a["class_baseline_ba"] >= CLASS_REDUNDANCY_MAX]

    print(f"retained {len(keep)}/{len(a)} attributes "
          f"(class_baseline_ba < {CLASS_REDUNDANCY_MAX})")
    for _, r in drop.iterrows():
        print(f"  dropped {r.attribute:26s} class_baseline {r.class_baseline_ba:.3f}")
    keep["low_power"] = keep["majority_share"] > LOW_POWER_MAJORITY
    for _, r in keep[keep.low_power].iterrows():
        print(f"  LOW POWER {r.attribute:24s} majority {r.majority_share:.3f}")
    return keep


def load_aligned(feature_file, df, normalize=True):
    """Features for a .pt, reordered to match the csv rows that have features."""
    d = torch.load(feature_file, map_location="cpu")
    X = d.get("features", d.get("image_features")).float()
    if normalize and not str(d.get("feature_type", "")).startswith("handcrafted"):
        X = torch.nn.functional.normalize(X, dim=-1)
    X = X.numpy()

    paths = [str(p) for p in d["image_paths"]]
    if len(paths) != X.shape[0]:
        raise ValueError(f"{X.shape[0]} features vs {len(paths)} paths")

    pos = {p: i for i, p in enumerate(paths)}
    sub = df.copy()
    sub["_row"] = sub["image"].map(pos)
    sub = sub.dropna(subset=["_row"])
    return X[sub["_row"].astype(int).values], sub


def probe_one(X, y, groups, seed=0):
    """5-fold probe of one attribute; patient-grouped where ids exist."""
    y = np.asarray(y).astype(str)
    keep = pd.Series(y).groupby(y).transform("size").values >= MIN_CLASS_COUNT
    X, y, groups = X[keep], y[keep], np.asarray(groups)[keep]
    if len(set(y)) < 2:
        return np.nan, 0

    g = pd.Series(groups).astype(str)
    grouped = g.nunique() > 5 and not g.str.lower().isin(["", "nan"]).any()
    cv = (StratifiedGroupKFold(5, shuffle=True, random_state=seed) if grouped
          else StratifiedKFold(5, shuffle=True, random_state=seed))
    splits = cv.split(X, y, g) if grouped else cv.split(X, y)

    scores = []
    for tr, te in splits:
        pipe = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=20000, tol=1e-3, class_weight="balanced"))
        gs = GridSearchCV(pipe, {"logisticregression__C": C_GRID},
                          cv=StratifiedKFold(3, shuffle=True, random_state=seed),
                          scoring="balanced_accuracy", n_jobs=4)
        gs.fit(X[tr], y[tr])
        scores.append(balanced_accuracy_score(y[te], gs.best_estimator_.predict(X[te])))
    return float(np.mean(scores)), len(set(y))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--audit", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    keep = retained_attributes(args.audit)
    attrs = keep["attribute"].tolist()
    if not attrs:
        raise SystemExit("no attributes survive the filter")

    files = sorted(glob.glob(os.path.join(args.features, f"*_{args.dataset}.pt")))
    if args.models:
        files = [f for f in files
                 if os.path.basename(f)[:-len(f"_{args.dataset}.pt")] in args.models]

    rows = []
    for f in files:
        model = os.path.basename(f)[:-len(f"_{args.dataset}.pt")]
        try:
            X, sub = load_aligned(f, df)
        except Exception as e:
            print(f"{model:14s} FAILED: {type(e).__name__}: {e}")
            continue
        groups = sub.get("patient", pd.Series([""] * len(sub))).astype(str).values
        print(f"\n{model}  ({X.shape[0]} images, {X.shape[1]}-d)")

        for a in attrs:
            if a not in sub.columns:
                continue
            m = sub[a].notna() & (sub[a].astype(str).str.lower() != "nan")
            if m.sum() < 50:
                continue
            ba, k = probe_one(X[m.values], sub.loc[m, a].values,
                              groups[m.values], args.seed)
            rows.append({"model": model, "dataset": args.dataset, "attribute": a,
                         "balanced_acc": ba, "n_classes": k, "n": int(m.sum())})
            print(f"  {a:26s} {ba:.3f}")

    res = pd.DataFrame(rows)
    if res.empty:
        raise SystemExit("no results")

    # headroom over the floor, per pre-registration 6.2. The floor comes from
    # Test 2 of the audit; without it we can still report raw accuracy rather
    # than losing the whole run.
    cols = ["attribute", "class_baseline_ba", "majority_share", "low_power"]
    has_floor = "handcrafted_ba" in keep.columns
    if has_floor:
        cols.append("handcrafted_ba")
    res = res.merge(keep[cols], on="attribute", how="left")

    if has_floor:
        res["headroom"] = res["balanced_acc"] - res["handcrafted_ba"]
        value_col, title = "headroom", "HEADROOM OVER THE HANDCRAFTED FLOOR"
    else:
        res["headroom"] = np.nan
        value_col, title = "balanced_acc", "RAW BALANCED ACCURACY"
        print("\nWARNING: the audit file has no handcrafted_ba column, so "
              "headroom cannot be computed. Re-run label_analysis.py with "
              "--features to add it; reporting raw accuracy meanwhile.")

    out = args.out or f"level2_{args.dataset}.csv"
    res.to_csv(out, index=False)

    pd.set_option("display.width", 200)
    print("\n" + "=" * 78)
    print(f"{title}  (model x attribute)")
    print("=" * 78)
    print(res.pivot_table(index="model", columns="attribute",
                          values=value_col).round(3).to_string())

    print(f"\nmean {value_col} per model (excluding low-power attributes):")
    print(res[~res.low_power].groupby("model")[value_col].mean()
          .sort_values(ascending=False).round(3).to_string())
    print(f"\n-> {out}")