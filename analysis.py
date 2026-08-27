"""
Step 1 of the registered analysis: headroom, normalisation, dataset inclusion.

    python analysis.py \
        --results probe_results/all_results.csv \
        --handcrafted probe_results/all_results_Handcrafted.csv \
        --out_dir analysis

Implements PREREGISTRATION.md sections 2 and 3.

SECTION 2 -- inclusion. A dataset enters the main table only if
    (a) headroom  = best_encoder_BA - handcrafted_floor_BA >= 0.10
    (b) range     = max_BA - min_BA  >  MDD
where MDD is the smallest difference resolvable given that dataset's noise.
Below (a) a trivial descriptor already solves the task; below (b) the spread
across encoders is smaller than the measurement error, so ranking encoders
there is ranking noise.

SECTION 3 -- normalisation. Raw balanced accuracy is not comparable across
tasks of different difficulty, so cross-dataset aggregation uses

    N = (BA - floor) / (1 - floor)          clipped at 0

the fraction of the room above a trivial baseline that the encoder captures.
Both raw and normalised values are reported, because dividing by (1 - floor)
inflates N wherever the floor is high.

Outputs
    dataset_diagnostics.csv   one row per dataset: floor, headroom, MDD, verdict
    normalised_scores.csv     one row per (model, dataset): raw and normalised
    category_gaps.csv         FM-minus-natural gap per category, raw and normalised
"""

import os
import argparse

import numpy as np
import pandas as pd

# --- fixed by the pre-registration -------------------------------------------
HEADROOM_MIN = 0.10
FLOOR_MODEL = "handcrafted"

# a single-split MDD resting on fewer than this many bootstrap SEs is reported
# but flagged: one encoder's SE standing in for all of them is not an estimate
MIN_SE_MODELS = 3

CATEGORY = {
    "acevedo": "cells",
    "wbc_attr": "cells",
    "matek": "cells",
    "helmholtz_cell": "cells",
    "lld_cell": "cells",

    # the paired stain subsets are handled by the dedicated stain analysis
    # "fnac_paired_mgg": "cytology",
    # "fnac_paired_pap": "cytology",
    "fnac": "cytology",

    "pannuke": "nuclei",
    "nucls": "nuclei",

    "breakhis": "tissue",
    "databiox": "tissue",
    "kather5k": "tissue",
    "patchcamelyon": "tissue",
    # the full TCGA-TIL extraction is stored under tcga-til_original; the
    # short "tcga-til" name holds a truncated run and is hard-excluded below
    "tcga-til_original": "tissue",
}

FAMILY = {
    "uni": "histo", "virchow": "histo", "gigapath": "histo", "optimus": "histo",
    "phikon": "histo", "conch": "histo", "keep": "histo",
    "dinobloom": "cell", "redDino": "cell", "reddino": "cell", "cellvit": "cell",
    "unicas": "cytology",
    "biomedclip": "medical", "medgemma": "medical",
    "dinov2": "natural", "siglip2": "natural",
}

# excluded from all comparative claims regardless of the numeric criteria
HARD_EXCLUDE = {
    "lld_patient": "13 test patients; nine encoders within 0.01 of each other",
    "lld_tile": "692 test tiles from 13 patients; below useful resolution",
    "tcga-til": "truncated extraction (n_train 4,777 vs 247,822); "
                "superseded by tcga-til_original",
}

ANALYSIS_EXCLUDE = {
    "fnac_paired_mgg",
    "fnac_paired_pap",
}


# --- minimum detectable difference -------------------------------------------
def mdd_for(g):
    """
    Minimum difference between two encoders that is resolvable on this dataset.

    Multi-fold: the model-by-fold residual SD after removing fold difficulty.
    Two encoders on the same folds are a paired comparison, so the relevant
    noise is the residual, not the raw across-fold spread -- a fold that is hard
    for one encoder is hard for all of them, and that shared difficulty cancels.
    2.77 = 1.96 * sqrt(2), the two-sided 95% factor for a difference of means.

    Single split: no folds, so the bootstrap standard error takes the place of
    the residual SD and the sqrt(n_folds) term drops out. Returns the number of
    encoders contributing an SE so the caller can flag a thin estimate.
    """
    folds = sorted(g["fold"].unique())
    if len(folds) > 1:
        p = g.pivot_table(index="fold", columns="model", values="balanced_acc")

        # keep only models/folds with complete measurements
        p = p.dropna(axis=0, how="any").dropna(axis=1, how="any")
        n_folds, n_models = p.shape
        if n_folds < 2 or n_models < 2:
            return np.nan, "insufficient", 0

        # two-way additive model: score = grand + fold + model + residual
        grand_mean = p.values.mean()
        fold_mean = p.mean(axis=1)
        model_mean = p.mean(axis=0)
        residual = (p
                    - fold_mean.to_numpy()[:, None]
                    - model_mean.to_numpy()[None, :]
                    + grand_mean)

        df_resid = (n_folds - 1) * (n_models - 1)
        resid_sd = np.sqrt(np.sum(residual.to_numpy() ** 2) / df_resid)
        mdd = 1.96 * np.sqrt(2) * resid_sd / np.sqrt(n_folds)
        return mdd, "model_fold_residual", n_models

    # single test split
    if "ba_se" in g.columns and g["ba_se"].notna().any():
        se = g.loc[g["ba_se"].notna(), "ba_se"]
        n_se = se.groupby(g.loc[se.index, "model"]).size().shape[0]
        mdd = 1.96 * np.sqrt(2) * se.mean()
        src = "bootstrap_se" if n_se >= MIN_SE_MODELS else "bootstrap_se(thin)"
        return mdd, src, n_se

    return np.nan, "none", 0


def diagnostics(enc, floor):
    rows = []
    for ds, g in enc.groupby("dataset"):
        per_model = g.groupby("model")["balanced_acc"].mean()
        f = floor.get(ds, np.nan)
        mdd, src, n_mdd = mdd_for(g)
        n_cls = g["n_classes_test"].dropna()
        chance = 1.0 / n_cls.iloc[0] if len(n_cls) else np.nan

        head = per_model.max() - f if np.isfinite(f) else np.nan
        rng = per_model.max() - per_model.min()

        if ds in HARD_EXCLUDE:
            verdict, why = "excluded", HARD_EXCLUDE[ds]
        elif ds not in CATEGORY:
            verdict, why = "excluded", "no category assigned"
        elif not np.isfinite(f):
            verdict, why = "no floor", "handcrafted features missing"
        elif head < HEADROOM_MIN:
            verdict, why = "excluded", f"headroom {head:.3f} < {HEADROOM_MIN}"
        elif np.isfinite(mdd) and rng <= mdd:
            verdict, why = "excluded", f"range {rng:.3f} <= MDD {mdd:.3f}"
        else:
            near = head < HEADROOM_MIN + 0.02
            verdict = "included (near-threshold)" if near else "included"
            why = f"headroom {head:.3f}, range {rng:.3f}" + (
                f" > MDD {mdd:.3f}" if np.isfinite(mdd) else "")
            if src.endswith("(thin)"):
                why += f"; MDD from {n_mdd} encoder SE(s) only"

        rows.append({
            "dataset": ds, "category": CATEGORY.get(ds, ""),
            "n_models": len(per_model), "n_folds": g["fold"].nunique(),
            "chance": chance, "floor": f,
            "best": per_model.max(), "worst": per_model.min(),
            "headroom": head, "range": rng, "mdd": mdd, "mdd_source": src,
            "mdd_n": n_mdd, "verdict": verdict, "reason": why,
        })
    return pd.DataFrame(rows).sort_values(["category", "dataset"])


def normalise(enc, floor):
    """N = (BA - floor) / (1 - floor), clipped at 0."""
    d = enc.groupby(["model", "dataset"])["balanced_acc"].mean().reset_index()
    d["floor"] = d["dataset"].map(floor)
    d["norm"] = ((d["balanced_acc"] - d["floor"]) / (1 - d["floor"])).clip(lower=0)
    d["category"] = d["dataset"].map(CATEGORY)
    d["family"] = d["model"].map(FAMILY)
    return d


def category_gaps(norm, keep, n_boot=2000, seed=0):
    """
    Histo-FM minus natural-image gap per category, raw and normalised, with a
    bootstrap CI over the datasets in the category. Reported both ways because
    the normalisation amplifies datasets whose floor is close to ceiling.
    """
    d = norm[norm["dataset"].isin(keep)]
    rng = np.random.default_rng(seed)
    rows = []
    for cat, g in d.groupby("category"):
        per_ds_raw, per_ds_norm = [], []
        for ds, gg in g.groupby("dataset"):
            h = gg[gg.family == "histo"]["balanced_acc"].mean()
            n = gg[gg.family == "natural"]["balanced_acc"].mean()
            hn = gg[gg.family == "histo"]["norm"].mean()
            nn = gg[gg.family == "natural"]["norm"].mean()
            if np.isfinite(h) and np.isfinite(n):
                per_ds_raw.append(h - n)
                per_ds_norm.append(hn - nn)
        if not per_ds_raw:
            continue
        a, b = np.array(per_ds_raw), np.array(per_ds_norm)
        bo = b[rng.integers(0, len(b), (n_boot, len(b)))].mean(axis=1)
        rows.append({
            "category": cat, "n_datasets": len(a),
            "gap_raw": a.mean(), "gap_norm": b.mean(),
            "norm_lo": np.percentile(bo, 2.5), "norm_hi": np.percentile(bo, 97.5),
            "per_dataset_norm_min": b.min(), "per_dataset_norm_max": b.max(),
        })
    order = {"cells": 0, "cytology": 1, "nuclei": 2, "tissue": 3}
    return pd.DataFrame(rows).sort_values("category", key=lambda s: s.map(order))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True, help="encoder all_results.csv")
    ap.add_argument("--handcrafted", default=None,
                    help="floor results; omit if handcrafted rows are in --results")
    ap.add_argument("--out_dir", default="analysis")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    df = pd.read_csv(args.results)
    if args.handcrafted:
        df = pd.concat([df, pd.read_csv(args.handcrafted)], ignore_index=True)

    # datasets reserved for dedicated analyses
    df_analysis = df[~df.dataset.isin(ANALYSIS_EXCLUDE)].copy()

    # any dataset present in the results but not mapped is a silent drop later,
    # so say so now
    unmapped = sorted(set(df_analysis.dataset.unique())
                      - set(CATEGORY) - set(HARD_EXCLUDE))
    if unmapped:
        print("NOTE: no category assigned, excluded from category gaps: "
              + ", ".join(unmapped))

    floor = (df_analysis[df_analysis.model == FLOOR_MODEL]
             .groupby("dataset")["balanced_acc"].mean())
    if floor.empty:
        raise SystemExit(f"no '{FLOOR_MODEL}' rows found; the floor is required")

    missing_floor = sorted(set(CATEGORY) & set(df_analysis.dataset.unique())
                           - set(floor.index))
    if missing_floor:
        print("NOTE: no handcrafted floor for: " + ", ".join(missing_floor))

    enc = df_analysis[df_analysis.model != FLOOR_MODEL].copy()

    diag = diagnostics(enc, floor)
    norm = normalise(enc, floor)
    keep = diag.loc[diag.verdict.str.startswith("included"), "dataset"]
    gaps = category_gaps(norm, set(keep))

    pd.set_option("display.width", 220)

    print("=" * 100)
    print("DATASET DIAGNOSTICS  (pre-registration section 2)")
    print("=" * 100)
    print(diag[["dataset", "category", "chance", "floor", "best", "headroom",
                "range", "mdd", "mdd_source", "verdict"]]
          .round(3).to_string(index=False))

    print(f"\nincluded: {len(keep)}/{len(diag)}")
    for _, r in diag[~diag.verdict.str.startswith("included")].iterrows():
        print(f"  EXCLUDED {r.dataset:20s} {r.reason}")

    thin = diag[diag.mdd_source.str.endswith("(thin)", na=False)]
    if len(thin):
        print("\n  MDD estimated from too few bootstrap SEs to be reliable:")
        for _, r in thin.iterrows():
            print(f"    {r.dataset:20s} {int(r.mdd_n)} encoder SE(s)")

    print("\n" + "=" * 100)
    print("FM ADVANTAGE BY CATEGORY  (histo minus natural-image)")
    print("=" * 100)
    print(gaps.round(3).to_string(index=False))
    print("\ngap_raw is in balanced-accuracy points; gap_norm is the same gap as a")
    print("fraction of the room above the handcrafted floor. Where the two tell")
    print("different stories, the pre-registration requires reporting both.")

    diag.to_csv(os.path.join(args.out_dir, "dataset_diagnostics.csv"), index=False)
    norm.to_csv(os.path.join(args.out_dir, "normalised_scores.csv"), index=False)
    gaps.to_csv(os.path.join(args.out_dir, "category_gaps.csv"), index=False)

    print(f"\n-> {args.out_dir}/dataset_diagnostics.csv, "
          "normalised_scores.csv, category_gaps.csv")