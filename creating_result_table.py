"""
Build the main-results table from all_results.csv.

    python make_main_table.py --results all_results.csv --out_dir tables
    python make_main_table.py --results all_results.csv --floor all_results_Handcrafted.csv

Writes
    main_table.csv        one row per model, one column per dataset, "mean ± sd"
    main_table_wide.csv   the same numbers unformatted, for further analysis
    main_table.tex        booktabs body with best/second-best marked
    table_mdd.csv         per-dataset MDD, chance level and marking thresholds

Marking rule. The best encoder on a dataset is bolded only if its margin over
the runner-up exceeds that dataset's minimum detectable difference; otherwise
the top group is left unmarked, because a gap smaller than the MDD is not
distinguishable from fold noise. Second best is underlined under the same rule.
"""

import os
import argparse
import numpy as np
import pandas as pd

# ----------------------------------------------------------------- layout ---
# column order and grouping in the printed table
CATEGORY_ORDER = ["cells", "clusters", "nuclei", "tissue"]
CATEGORY_LABEL = {
    "cells": "Dissociated single cells",
    "clusters": "Dissociated clusters",
    "nuclei": "Sectioned nuclei",
    "tissue": "Sectioned tissue",
}
CATEGORY = {
    "acevedo": "cells", "wbc_attr": "cells", "matek": "cells",
    "helmholtz_cell": "cells", "lld_cell": "cells",
    "fnac": "clusters", "fnac_paired_mgg": "clusters",
    "fnac_paired_pap": "clusters",
    "pannuke": "nuclei", "nucls": "nuclei",
    "breakhis": "tissue", "databiox": "tissue", "kather5k": "tissue",
    "tcga-til": "tissue", "patchcamelyon": "tissue",
}
DATASET_LABEL = {
    "acevedo": "Acevedo", "wbc_attr": "WBCAtt", "matek": "AML-LMU",
    "helmholtz_cell": "AML-MLL", "lld_cell": "LLD",
    "fnac": "FNAC", "fnac_paired_mgg": "FNAC-MGG",
    "fnac_paired_pap": "FNAC-PAP",
    "pannuke": "PanNuke", "nucls": "NuCLS",
    "breakhis": "BreakHis", "databiox": "DataBiox", "kather5k": "Kather-5K",
    "tcga-til": "TCGA-TIL", "patchcamelyon": "PCam",
}

# row order and grouping
FAMILY_ORDER = ["Natural", "Medical", "Histo.", "Cell", "Cytology"]
FAMILY = {
    "dinov2": "Natural", "siglip2": "Natural",
    "biomedclip": "Medical", "medgemma": "Medical",
    "uni": "Histo.", "virchow": "Histo.", "optimus": "Histo.",
    "gigapath": "Histo.", "phikon": "Histo.", "conch": "Histo.",
    "keep": "Histo.",
    "dinobloom": "Cell", "redDino": "Cell", "cellvit": "Cell",
    "unicas": "Cytology",
}
MODEL_ORDER = ["dinov2", "siglip2", "biomedclip", "medgemma",
               "uni", "virchow", "gigapath", "optimus", "phikon", "conch",
               "keep", "dinobloom", "redDino", "cellvit", "unicas"]
MODEL_LABEL = {
    "dinov2": "DINOv2 ViT-L/14", "siglip2": "SigLIP\\,2 ViT-B/16",
    "biomedclip": "BiomedCLIP", "medgemma": "MedGemma 1.5",
    "uni": "UNI2-h", "virchow": "Virchow2", "gigapath": "Prov-GigaPath",
    "optimus": "H-Optimus-1", "phikon": "Phikon-v2", "conch": "CONCH",
    "keep": "KEEP", "dinobloom": "DinoBloom-L", "redDino": "RedDino-L",
    "cellvit": "CellViT", "unicas": "UniCAS",
}
FLOOR_MODEL = "handcrafted"


# -------------------------------------------------------------------- mdd ---
def mdd_for(g):
    """
    Smallest encoder-to-encoder gap distinguishable from noise on this dataset.

    Multi-fold: every encoder sees the same folds, so fold difficulty is shared
    and cancels in a pairwise comparison. Remove the fold effect and the model
    effect, and the residual is the noise that a comparison actually faces.
    1.96*sqrt(2) is the two-sided 95% factor for a difference of two means.

    Single split: no folds, so the bootstrap SE replaces the residual SD.
    """
    folds = sorted(g["fold"].unique())
    if len(folds) > 1:
        p = (g.pivot_table(index="fold", columns="model", values="balanced_acc")
             .dropna(axis=0, how="any").dropna(axis=1, how="any"))
        k, m = p.shape
        if k < 2 or m < 2:
            return np.nan, "insufficient", k
        resid = (p - p.mean(axis=1).to_numpy()[:, None]
                   - p.mean(axis=0).to_numpy()[None, :] + p.values.mean())
        s_r = np.sqrt((resid.to_numpy() ** 2).sum() / ((k - 1) * (m - 1)))
        return 1.96 * np.sqrt(2) * s_r / np.sqrt(k), "fold_residual", k
    if g["ba_se"].notna().any():
        return 1.96 * np.sqrt(2) * g["ba_se"].mean(), "bootstrap_se", 1
    return np.nan, "none", 0


def build(results, floor_csv=None, decimals=3):
    df = pd.read_csv(results)
    if floor_csv:
        df = pd.concat([df, pd.read_csv(floor_csv)], ignore_index=True)

    df = df[df["dataset"].isin(CATEGORY)].copy()
    enc = df[df["model"] != FLOOR_MODEL]

    # ---- per (model, dataset): mean and sd over folds
    agg = (enc.groupby(["model", "dataset"])["balanced_acc"]
           .agg(["mean", "std", "size"]).reset_index()
           .rename(columns={"mean": "ba", "std": "sd", "size": "k"}))
    agg.loc[agg["k"] < 2, "sd"] = np.nan        # single split: no fold sd

    # ---- per dataset: mdd, chance, floor, headroom
    meta = []
    for ds, g in enc.groupby("dataset"):
        mdd, src, k = mdd_for(g)
        per_model = g.groupby("model")["balanced_acc"].mean()
        n_cls = g["n_classes_test"].dropna()
        fl = np.nan
        if floor_csv or (df["model"] == FLOOR_MODEL).any():
            f = df[(df.model == FLOOR_MODEL) & (df.dataset == ds)]["balanced_acc"]
            fl = f.mean() if len(f) else np.nan
        meta.append({
            "dataset": ds, "category": CATEGORY[ds],
            "label": DATASET_LABEL.get(ds, ds),
            "n_folds": k, "mdd": mdd, "mdd_source": src,
            "chance": 1.0 / n_cls.max() if len(n_cls) else np.nan,
            "floor": fl,
            "best": per_model.max(), "worst": per_model.min(),
            "range": per_model.max() - per_model.min(),
            "headroom": per_model.max() - fl if np.isfinite(fl) else np.nan,
        })
    meta = pd.DataFrame(meta)

    # ---- rank within dataset, and decide what may be marked
    agg["rank"] = agg.groupby("dataset")["ba"].rank(ascending=False,
                                                    method="min")
    mdd_map = meta.set_index("dataset")["mdd"]
    marks = {}
    for ds, g in agg.groupby("dataset"):
        s = g.sort_values("ba", ascending=False).reset_index(drop=True)
        mdd = mdd_map.get(ds, np.nan)
        # bold the leader only when it clears the runner-up by more than the MDD
        if len(s) > 1 and np.isfinite(mdd) and (s.ba[0] - s.ba[1]) > mdd:
            marks[(s.model[0], ds)] = "best"
        if len(s) > 2 and np.isfinite(mdd) and (s.ba[1] - s.ba[2]) > mdd:
            marks[(s.model[1], ds)] = "second"
    agg["mark"] = [marks.get((m, d), "") for m, d in zip(agg.model, agg.dataset)]

    # ---- formatted cell text
    def cell(r):
        if np.isnan(r.ba):
            return "--"
        t = f"{r.ba:.{decimals}f}"
        if np.isfinite(r.sd):
            t += f" ± {r.sd:.{decimals}f}"
        return t
    agg["text"] = agg.apply(cell, axis=1)

    # ---- column and row ordering
    cols = [d for c in CATEGORY_ORDER for d in
            sorted([x for x in CATEGORY if CATEGORY[x] == c and
                    x in set(agg.dataset)],
                   key=lambda x: list(DATASET_LABEL).index(x))]
    rows = [m for m in MODEL_ORDER if m in set(agg.model)]

    wide = agg.pivot(index="model", columns="dataset", values="ba").reindex(
        index=rows, columns=cols)
    sd = agg.pivot(index="model", columns="dataset", values="sd").reindex(
        index=rows, columns=cols)
    txt = agg.pivot(index="model", columns="dataset", values="text").reindex(
        index=rows, columns=cols)
    mk = agg.pivot(index="model", columns="dataset", values="mark").reindex(
        index=rows, columns=cols)

    for f in (wide, sd, txt, mk):
        f.index = [MODEL_LABEL.get(m, m) for m in f.index]
        f.columns = [DATASET_LABEL.get(c, c) for c in f.columns]
    fam = pd.Series([FAMILY.get(m, "") for m in rows], index=wide.index,
                    name="family")
    meta = meta.set_index("dataset").reindex(cols)
    return wide, sd, txt, mk, fam, meta


def to_latex(txt, mk, fam, meta):
    out = []
    for cat in CATEGORY_ORDER:
        n = int((meta["category"] == cat).sum())
        if n:
            out.append((CATEGORY_LABEL[cat], n))
    header = " & ".join(["\\textbf{Family}", "\\textbf{Model}"]
                        + list(txt.columns)) + " \\\\"

    lines = ["\\toprule",
             "& & " + " & ".join(
                 f"\\multicolumn{{{n}}}{{c}}{{\\textbf{{{lab}}}}}"
                 for lab, n in out) + " \\\\",
             header, "\\midrule"]

    chance = ["\\multicolumn{2}{@{}l}{Chance}"] + [
        f"{v:.3f}" if np.isfinite(v) else "--" for v in meta["chance"]]
    lines.append(" & ".join(chance) + " \\\\")
    if meta["floor"].notna().any():
        fl = ["\\multicolumn{2}{@{}l}{Handcrafted}"] + [
            f"{v:.3f}" if np.isfinite(v) else "--" for v in meta["floor"]]
        lines.append(" & ".join(fl) + " \\\\")
    lines.append("\\midrule")

    prev = None
    for model in txt.index:
        f = fam[model]
        cells = []
        for c in txt.columns:
            t, m = txt.loc[model, c], mk.loc[model, c]
            if m == "best":
                t = f"\\textbf{{{t}}}"
            elif m == "second":
                t = f"\\underline{{{t}}}"
            cells.append(t)
        famcell = ""
        if f != prev:
            k = int((fam == f).sum())
            famcell = f"\\multirow{{{k}}}{{*}}{{{f}}}"
            if prev is not None:
                lines.append("\\midrule")
            prev = f
        lines.append(f"{famcell} & {model} & " + " & ".join(cells) + " \\\\")

    lines += ["\\bottomrule"]
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--floor", default=None, help="handcrafted all_results.csv")
    ap.add_argument("--out_dir", default="tables")
    ap.add_argument("--decimals", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    wide, sd, txt, mk, fam, meta = build(a.results, a.floor, a.decimals)

    formatted = txt.copy()
    formatted.insert(0, "Family", fam)
    formatted.to_csv(os.path.join(a.out_dir, "main_table.csv"))

    flat = wide.copy()
    flat.insert(0, "Family", fam)
    flat.to_csv(os.path.join(a.out_dir, "main_table_wide.csv"))
    sd.to_csv(os.path.join(a.out_dir, "main_table_sd.csv"))

    meta.round(4).to_csv(os.path.join(a.out_dir, "table_mdd.csv"))

    with open(os.path.join(a.out_dir, "main_table.tex"), "w") as f:
        f.write(to_latex(txt, mk, fam, meta) + "\n")

    print(formatted.to_string())
    print("\nper-dataset diagnostics:")
    print(meta[["label", "category", "n_folds", "chance", "floor",
                "best", "range", "mdd", "mdd_source"]].round(3).to_string())

    n_bold = int((mk == "best").sum().sum())
    print(f"\n{n_bold}/{len(txt.columns)} datasets have a leader clearing the "
          "MDD; the rest are left unmarked.")
    print(f"\n-> {a.out_dir}/main_table.csv, main_table_wide.csv, "
          "main_table_sd.csv, table_mdd.csv, main_table.tex")