"""
Attribute audit for Level 2.

    python label_analysis.py \
  --csv /l/users/roba.majzoub/scale/preprocessed/wbc_attr.csv \
  --features /l/users/roba.majzoub/scale/features \
  --dataset wbc_attr \
  --attrs cell_size cell_shape nucleus_shape nuclear_cytoplasmic_ratio \
          chromatin_density cytoplasm_vacuole cytoplasm_texture cytoplasm_colour \
          granule_type granule_colour granularity


    python label_analysis.py \
  --csv /l/users/roba.majzoub/scale/preprocessed/lld_cell.csv \
  --features /l/users/roba.majzoub/scale/features \
  --dataset lld_cell \
  --attrs cell_size nuclear_chromatio nuclear_shape nucleolus cytoplasm \
          cytoplasmic_basophilia cytoplasmic_vacuoles

Two questions, asked per morphologic attribute.

TEST 1 -- is the attribute just the cell type in disguise?
    Predict the attribute from the cell-type label alone, by assigning each
    class its most common attribute value. An attribute scoring near ceiling
    here carries no information beyond Level 1: any encoder that can name the
    cell gets the attribute for free, so probing it measures nothing new.
    Reported alongside the trivial majority-class baseline, since a
    95%-imbalanced attribute scores high for uninteresting reasons.

TEST 2 -- how much of the attribute is readable from colour and texture alone?
    Probe the handcrafted descriptor (110-d colour / texture / edges / shape)
    against the attribute, using the same protocol as the main experiments.
    This replaces an a-priori split into "colour" and "structural" attributes
    with a measured one, which is a claim about data rather than about naming.

The attributes worth reporting at Level 2 are those low on BOTH axes: not
recoverable from the class label, and not recoverable from low-level cues.
"""

import os
import argparse

from data.labelMaps import WBCATT_ATTRS, LLD_ATTRS
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, normalized_mutual_info_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

C_GRID = [1e-2, 1e-1, 1, 10, 100]


# --------------------------------------------------------------- test 1
def class_redundancy(df, attrs, class_col="class"):
    rows = []
    for a in attrs:
        if a not in df.columns:
            print(f"  {a}: not in csv, skipped")
            continue
        sub = df[[class_col, a]].dropna()
        sub = sub[sub[a].astype(str).str.lower() != "nan"]
        if sub.empty or sub[a].nunique() < 2:
            print(f"  {a}: constant or empty, skipped")
            continue

        major = sub.groupby(class_col)[a].agg(lambda s: s.mode().iloc[0])
        pred = sub[class_col].map(major)
        rows.append({
            "attribute": a,
            "n_values": int(sub[a].nunique()),
            "n": len(sub),
            "majority_share": float(sub[a].value_counts(normalize=True).max()),
            "class_baseline_ba": balanced_accuracy_score(sub[a], pred),
            "nmi_with_class": normalized_mutual_info_score(sub[class_col], sub[a]),
        })
    return pd.DataFrame(rows)


def class_crosstabs(df, attrs, class_col="class", max_show=3):
    """Prints class x attribute tables for the most class-redundant attributes.

    High balanced accuracy with low NMI usually means one class drives the
    redundancy; the table shows whether that is the case.
    """
    red = class_redundancy(df, attrs, class_col).sort_values(
        "class_baseline_ba", ascending=False)
    for a in red["attribute"].head(max_show):
        print(f"\n{class_col} x {a}:")
        print(pd.crosstab(df[class_col], df[a]).to_string())


# --------------------------------------------------------------- test 2
def probe_attribute(X, y, groups, seed=0, min_count=20):
    """Grouped CV probe of one attribute. Returns mean balanced accuracy."""
    keep = pd.Series(y).groupby(y).transform("size").values >= min_count
    X, y, groups = X[keep], np.asarray(y)[keep], np.asarray(groups)[keep]
    if len(set(y)) < 2:
        return np.nan, 0

    grouped = len(set(groups)) > 5 and not all(
        g in ("", "nan", "None") or "nan" in str(g).lower() for g in groups)
    cv = (StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
          if grouped else
          StratifiedKFold(n_splits=5, shuffle=True, random_state=seed))
    split = cv.split(X, y, groups) if grouped else cv.split(X, y)

    scores = []
    for tr, te in split:
        pipe = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=20000, tol=1e-3, class_weight="balanced"))
        inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
        gs = GridSearchCV(pipe, {"logisticregression__C": C_GRID}, cv=inner,
                          scoring="balanced_accuracy", n_jobs=4)
        gs.fit(X[tr], y[tr])
        scores.append(balanced_accuracy_score(y[te], gs.best_estimator_.predict(X[te])))
    return float(np.mean(scores)), len(set(y))


def colour_dependence(feature_file, df, attrs, seed=0):
    """Probe the handcrafted descriptor against each attribute."""
    d = torch.load(feature_file, map_location="cpu")
    X = d.get("features", d.get("image_features")).float().numpy()
    paths = [str(p) for p in d["image_paths"]]
    if len(paths) != X.shape[0]:
        raise ValueError(f"{X.shape[0]} features vs {len(paths)} paths")

    # align the csv rows to the feature order via absolute image path
    pos = {p: i for i, p in enumerate(paths)}
    df = df.copy()
    df["_row"] = df["image"].map(pos)
    df = df.dropna(subset=["_row"])
    idx = df["_row"].astype(int).values
    print(f"  matched {len(idx)}/{len(paths)} images to csv rows")

    Xa = X[idx]
    groups = df.get("patient", pd.Series([""] * len(df))).astype(str).values

    rows = []
    for a in attrs:
        if a not in df.columns:
            continue
        m = df[a].notna() & (df[a].astype(str).str.lower() != "nan")
        if m.sum() < 50:
            continue
        ba, k = probe_attribute(Xa[m.values], df.loc[m, a].astype(str).values,
                                groups[m.values], seed)
        rows.append({"attribute": a, "handcrafted_ba": ba, "n_classes_kept": k})
        print(f"  {a:26s} handcrafted BA {ba:.3f}")
    return pd.DataFrame(rows)


# --------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--dataset", default="wbc_attr",
                    help="used to locate handcrafted_<dataset>.pt")
    ap.add_argument("--features", default=None,
                    help="features dir; omit to run test 1 only")
    ap.add_argument("--attrs", nargs="+", default=None,
                    help="defaults to WBCATT_ATTRS or LLD_ATTRS by --dataset")
    ap.add_argument("--class_col", default="class")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    if args.attrs:
        attrs = args.attrs
    else:
        from data.labelMaps import WBCATT_ATTRS, LLD_ATTRS
        attrs = LLD_ATTRS if "lld" in args.dataset else WBCATT_ATTRS

    df = pd.read_csv(args.csv)
    if "lld" in args.dataset:
        from data.labelMaps import LLD_ATTR_NA
        for a in attrs:
            if a in df.columns:
                df.loc[df[a] == LLD_ATTR_NA, a] = np.nan
    print(f"{len(df)} rows, {len(attrs)} attributes\n")

    print("TEST 1: predictable from the cell-type label alone?")
    red = class_redundancy(df, attrs, args.class_col)

    out = red
    if args.features:
        f = os.path.join(args.features, f"handcrafted_{args.dataset}.pt")
        if os.path.isfile(f):
            print("\nTEST 2: predictable from low-level colour/texture alone?")
            col = colour_dependence(f, df, attrs, args.seed)
            out = red.merge(col, on="attribute", how="left")
        else:
            print(f"\nno handcrafted features at {f}; skipping test 2")

    out = out.sort_values("class_baseline_ba", ascending=False)
    print("\n" + "=" * 78)
    print(out.round(3).to_string(index=False))

    keep = out[out["class_baseline_ba"] < 0.85]
    print(f"\nattributes carrying information beyond cell type "
          f"(class_baseline_ba < 0.85): {len(keep)}/{len(out)}")
    print("  " + ", ".join(keep["attribute"]))
    if "handcrafted_ba" in out.columns:
        best = keep.dropna(subset=["handcrafted_ba"]).nsmallest(5, "handcrafted_ba")
        print("\nleast recoverable from low-level cues (best Level-2 candidates):")
        print("  " + ", ".join(f"{r.attribute} ({r.handcrafted_ba:.2f})"
                               for r in best.itertuples()))

    path = args.out or f"analysis_results/attribute_audit_{args.dataset}_handcrafted.csv"
    out.to_csv(path, index=False)
    print(f"\n-> {path}")


# import pandas as pd
# from sklearn.metrics import balanced_accuracy_score, normalized_mutual_info_score
# from data.labelMaps import WBCATT_ATTRS

# df = pd.read_csv("/l/users/roba.majzoub/scale/preprocessed/wbc_attr.csv")

# rows = []
# for a in WBCATT_ATTRS:
#     if a not in df.columns:
#         print(f"{a}: MISSING from csv")
#         continue
#     sub = df[["class", a]].dropna()
#     major = sub.groupby("class")[a].agg(lambda s: s.mode().iloc[0])
#     pred = sub["class"].map(major)
#     rows.append({
#         "attribute": a,
#         "n_values": sub[a].nunique(),
#         "class_baseline_ba": balanced_accuracy_score(sub[a], pred),
#         "nmi_with_class": normalized_mutual_info_score(sub["class"], sub[a]),
#         "majority_share": sub[a].value_counts(normalize=True).max(),
#     })

# out = pd.DataFrame(rows).sort_values("class_baseline_ba", ascending=False)
# print(out.round(3).to_string(index=False))