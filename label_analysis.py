"""
Attribute audit for Level 2.

    python label_analysis.py \
  --csv /l/users/roba.majzoub/scale/preprocessed/wbc_attr.csv \
  --features /l/users/roba.majzoub/scale/features \
  --dataset wbc_attr

    python label_analysis.py \
  --csv /l/users/roba.majzoub/scale/preprocessed/lld_cell.csv \
  --features /l/users/roba.majzoub/scale/features \
  --dataset lld_cell

Two questions, asked per morphologic attribute.

TEST 1 -- is the attribute just the cell type in disguise?
    Predict the attribute from the cell-type label alone, by assigning each
    class its most common attribute value. An attribute scoring near ceiling
    here carries no information beyond Level 1: any encoder that can name the
    cell gets the attribute for free, so probing it measures nothing new.
    The mapping is fitted on all the data, so this is an UPPER BOUND on what
    the class label can supply -- an attribute that scores low even under the
    most favourable estimate is genuinely independent of the class.
    Reported alongside the trivial majority-class baseline, since a
    95%-imbalanced attribute scores high for uninteresting reasons.

TEST 2 -- how much of the attribute is readable from colour and texture alone?
    Probe the handcrafted descriptor (110-d colour / texture / edges / shape)
    against the attribute, using the same protocol as the main experiments.
    This replaces an a-priori split into "colour" and "structural" attributes
    with a measured one, which is a claim about data rather than about naming.

Both tests are scored on the SAME label space: attribute values with fewer
than --min_count examples are dropped before either test runs, so
class_baseline_ba and handcrafted_ba are directly comparable.

The attributes worth reporting at Level 2 are those low on BOTH axes: not
recoverable from the class label, and not recoverable from low-level cues.
"""

import os
import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, normalized_mutual_info_score
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# identical to linear_probe.py: the handcrafted floor here must be comparable
# to the handcrafted floor in the main table
C_GRID = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1e3, 1e4]
N_OUTER, N_INNER = 5, 4

# an attribute is "explained by the class label" above this; fixed in advance
CLASS_REDUNDANT_AT = 0.85


# --------------------------------------------------------------- shared -----
def clean_attribute(df, a, min_count):
    """
    Rows with a usable value for attribute `a`, restricted to values seen at
    least `min_count` times. Both tests use this, so they score the same
    label space.
    """
    if a not in df.columns:
        return None
    s = df[a]
    m = s.notna() & (s.astype(str).str.lower() != "nan")
    if m.sum() == 0:
        return None
    vals = s[m].astype(str)
    keep_vals = vals.value_counts()
    keep_vals = set(keep_vals[keep_vals >= min_count].index)
    m &= s.astype(str).isin(keep_vals)
    if m.sum() == 0 or vals[m[m].index].nunique() < 2:
        return None
    return m


# --------------------------------------------------------------- test 1 -----
def class_redundancy(df, attrs, class_col="class", min_count=20):
    rows = []
    for a in attrs:
        m = clean_attribute(df, a, min_count)
        if m is None:
            print(f"  {a}: constant, empty or absent, skipped")
            continue
        sub = df.loc[m, [class_col, a]].dropna()
        sub[a] = sub[a].astype(str)
        if sub[a].nunique() < 2:
            print(f"  {a}: single value after min_count filter, skipped")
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


def class_crosstabs(df, attrs, class_col="class", max_show=3, min_count=20):
    """Prints class x attribute tables for the most class-redundant attributes.

    High balanced accuracy with low NMI usually means one class drives the
    redundancy; the table shows whether that is the case.
    """
    red = class_redundancy(df, attrs, class_col, min_count).sort_values(
        "class_baseline_ba", ascending=False)
    for a in red["attribute"].head(max_show):
        print(f"\n{class_col} x {a}:")
        print(pd.crosstab(df[class_col], df[a]).to_string())


# --------------------------------------------------------------- test 2 -----
def _usable_groups(groups):
    bad = {"", "nan", "none"}
    return (len(set(groups)) > N_OUTER
            and not any(str(g).strip().lower() in bad for g in groups))


def probe_attribute(X, y, groups, seed=0):
    """
    Grouped CV probe of one attribute, matching the main probe: C searched over
    the full grid inside each training partition, with the inner split grouped
    by patient too, so no patient informs the choice of C for a fold it is
    tested in.
    """
    y = np.asarray(y)
    groups = np.asarray(groups)
    if len(set(y)) < 2:
        return np.nan, np.nan, 0

    grouped = _usable_groups(groups)
    outer = (StratifiedGroupKFold(n_splits=N_OUTER, shuffle=True, random_state=seed)
             if grouped else
             StratifiedKFold(n_splits=N_OUTER, shuffle=True, random_state=seed))
    split = outer.split(X, y, groups) if grouped else outer.split(X, y)

    scores = []
    for tr, te in split:
        pipe = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=20000, tol=1e-3, class_weight="balanced"))
        g_tr = groups[tr]
        inner_grouped = grouped and len(set(g_tr)) > N_INNER
        inner = (StratifiedGroupKFold(n_splits=N_INNER, shuffle=True,
                                      random_state=seed)
                 if inner_grouped else
                 StratifiedKFold(n_splits=N_INNER, shuffle=True, random_state=seed))
        gs = GridSearchCV(pipe, {"logisticregression__C": C_GRID}, cv=inner,
                          scoring="balanced_accuracy", n_jobs=4)
        fit_kw = {"groups": g_tr} if inner_grouped else {}
        gs.fit(X[tr], y[tr], **fit_kw)
        scores.append(
            balanced_accuracy_score(y[te], gs.best_estimator_.predict(X[te])))
    return float(np.mean(scores)), float(np.std(scores)), len(set(y))


def colour_dependence(feature_file, df, attrs, seed=0, min_count=20):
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
    unmatched = df["_row"].isna().sum()
    df = df.dropna(subset=["_row"])
    print(f"  matched {len(df)}/{len(paths)} images to csv rows"
          + (f"  ({unmatched} csv rows had no feature)" if unmatched else ""))

    idx = df["_row"].astype(int).values
    Xa = X[idx]
    groups = df.get("patient", pd.Series([""] * len(df), index=df.index)) \
        .astype(str).values

    rows = []
    for a in attrs:
        m = clean_attribute(df, a, min_count)
        if m is None or m.sum() < 50:
            continue
        mv = m.values
        ba, sd, k = probe_attribute(Xa[mv], df.loc[m, a].astype(str).values,
                                    groups[mv], seed)
        rows.append({"attribute": a, "handcrafted_ba": ba,
                     "handcrafted_sd": sd, "n_classes_kept": k})
        print(f"  {a:26s} handcrafted BA {ba:.3f} ± {sd:.3f}  ({k} values)")
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- main -----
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
    ap.add_argument("--min_count", type=int, default=20,
                    help="drop attribute values rarer than this, in BOTH tests")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    from data.labelMaps import WBCATT_ATTRS, LLD_ATTRS
    attrs = args.attrs or (LLD_ATTRS if "lld" in args.dataset else WBCATT_ATTRS)

    df = pd.read_csv(args.csv)
    if "lld" in args.dataset:
        from data.labelMaps import LLD_ATTR_NA
        for a in attrs:
            if a in df.columns:
                df.loc[df[a] == LLD_ATTR_NA, a] = np.nan
    print(f"{len(df)} rows, {len(attrs)} attributes, "
          f"min_count {args.min_count}\n")

    print("TEST 1: predictable from the cell-type label alone?")
    red = class_redundancy(df, attrs, args.class_col, args.min_count)

    out = red
    if args.features:
        f = os.path.join(args.features, f"handcrafted_{args.dataset}.pt")
        if os.path.isfile(f):
            print("\nTEST 2: predictable from low-level colour/texture alone?")
            col = colour_dependence(f, df, attrs, args.seed, args.min_count)
            out = red.merge(col, on="attribute", how="left")
            mismatch = out[out.n_values != out.n_classes_kept].dropna(
                subset=["n_classes_kept"])
            if len(mismatch):
                print("\n  WARNING: label spaces differ between tests for: "
                      + ", ".join(mismatch.attribute))
        else:
            print(f"\nno handcrafted features at {f}; skipping test 2")

    out = out.sort_values("class_baseline_ba", ascending=False)
    print("\n" + "=" * 78)
    print(out.round(3).to_string(index=False))

    keep = out[out["class_baseline_ba"] < CLASS_REDUNDANT_AT]
    print(f"\nattributes carrying information beyond cell type "
          f"(class_baseline_ba < {CLASS_REDUNDANT_AT}): {len(keep)}/{len(out)}")
    print("  " + ", ".join(keep["attribute"]))
    if "handcrafted_ba" in out.columns:
        best = keep.dropna(subset=["handcrafted_ba"]).nsmallest(5, "handcrafted_ba")
        print("\nleast recoverable from low-level cues (best Level-2 candidates):")
        print("  " + ", ".join(f"{r.attribute} ({r.handcrafted_ba:.2f})"
                               for r in best.itertuples()))

    path = args.out or f"analysis_results/attribute_audit_{args.dataset}_handcrafted.csv"
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    out.to_csv(path, index=False)
    print(f"\n-> {path}")