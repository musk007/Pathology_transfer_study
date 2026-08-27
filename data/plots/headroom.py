"""
Three figures for the dataset-diagnostics and normalisation section.

    python plot_diagnostics.py --results all_results.csv --floor floor.csv \
        --out_dir figures

  headroom.png     per dataset: handcrafted floor, best encoder, and the gap
                   between them. Datasets below the headroom threshold cannot
                   separate encoders and are shaded.
  mdd.png          per dataset: the spread across encoders against the MDD.
                   A dataset whose spread falls below its MDD is ranking noise.
  normalised.png   per encoder: normalised score (BA - floor)/(1 - floor),
                   one point per dataset, grouped by material category.

Normalised values are only meaningful on datasets that pass both criteria, so
the third figure uses the passing datasets only and says how many were dropped.
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# ------------------------------------------------------------------ style ---
FS_TICK, FS_LABEL, FS_TITLE, FS_LEGEND, FS_ANNOT = 15, 16, 17, 12, 11
MS_POINT = 130      # dumbbell / scatter markers
LW_LINK  = 4.5      # dumbbell connector
ROW_H    = 0.58     # vertical space per row; grow with the font
plt.rcParams.update({
    "font.weight": "bold", "axes.labelweight": "bold",
    "axes.titleweight": "bold", "axes.linewidth": 1.4,
    "xtick.major.width": 1.4, "ytick.major.width": 1.4,
})

HEADROOM_MIN = 0.10
FLOOR_MODEL = "handcrafted"

CATEGORY_ORDER = ["cells", "clusters", "nuclei", "tissue"]
CAT_LABEL = {"cells": "Smear-based single cells", "clusters": "FNAC cell clusters",
             "nuclei": "Sectioned nuclei", "tissue": "Sectioned tissue"}
CAT_COLOR = {"cells": "#d62728", "clusters": "#2ca02c",
             "nuclei": "#9467bd", "tissue": "#1f77b4"}
CATEGORY = {
    "acevedo": "cells", "wbc_attr": "cells", "matek": "cells",
    "helmholtz_cell": "cells", "lld_cell": "cells",
    "fnac": "clusters", "fnac_paired_mgg": "clusters",
    "fnac_paired_pap": "clusters",
    "pannuke": "nuclei", "nucls": "nuclei",
    "breakhis": "tissue", "databiox": "tissue", "kather5k": "tissue",
    "patchcamelyon": "tissue",
}
DATASET_LABEL = {
    "acevedo": "Acevedo", "wbc_attr": "WBCAtt", "matek": "AML-LMU",
    "helmholtz_cell": "AML-MLL", "lld_cell": "LLD", "fnac": "FNAC",
    "fnac_paired_mgg": "FNAC-MGG", "fnac_paired_pap": "FNAC-PAP",
    "pannuke": "PanNuke", "nucls": "NuCLS", "breakhis": "BreakHis",
    "databiox": "DataBiox", "kather5k": "Kather-5K", "patchcamelyon": "PCam",
}
MODEL_LABEL = {
    "dinov2": "DINOv2", "siglip2": "SigLIP2", "biomedclip": "BiomedCLIP",
    "medgemma": "MedGemma 1.5", "uni": "UNI2", "virchow": "Virchow2",
    "gigapath": "ProvGigaPath", "optimus": "H-Optimus-1", "phikon": "Phikon",
    "conch": "CONCH", "keep": "KEEP", "dinobloom": "DinoBloom",
    "redDino": "RedDino", "cellvit": "CellViT", "unicas": "UniCAS",
}
MODEL_ORDER = ["dinov2", "siglip2", "biomedclip", "medgemma", "uni", "virchow",
               "gigapath", "optimus", "phikon", "conch", "keep", "dinobloom",
               "redDino", "cellvit", "unicas"]


def _bold_x(ax):
    """rcParams do not reach tick labels set explicitly, so bold them here."""
    ax.tick_params(axis="x", labelsize=FS_TICK)
    for t in ax.get_xticklabels():
        t.set_fontweight("bold")


def ds_label(d):
    return DATASET_LABEL.get(d, d)


def m_label(m):
    return MODEL_LABEL.get(m, m)


# -------------------------------------------------------------------- mdd ---
def mdd_for(g):
    """Smallest encoder gap distinguishable from noise (see analysis.py)."""
    if g["fold"].nunique() > 1:
        p = (g.pivot_table(index="fold", columns="model", values="balanced_acc")
             .dropna(axis=0, how="any").dropna(axis=1, how="any"))
        k, m = p.shape
        if k < 2 or m < 2:
            return np.nan
        resid = (p - p.mean(axis=1).to_numpy()[:, None]
                   - p.mean(axis=0).to_numpy()[None, :] + p.values.mean())
        s_r = np.sqrt((resid.to_numpy() ** 2).sum() / ((k - 1) * (m - 1)))
        return 1.96 * np.sqrt(2) * s_r / np.sqrt(k)
    if "ba_se" in g.columns and g["ba_se"].notna().any():
        return 1.96 * np.sqrt(2) * g["ba_se"].mean()
    return np.nan


def prepare(results, floor_csv):
    df = pd.read_csv(results)
    if floor_csv:
        df = pd.concat([df, pd.read_csv(floor_csv)], ignore_index=True)
    df = df[df.dataset.isin(CATEGORY)].copy()

    floor = (df[df.model == FLOOR_MODEL]
             .groupby("dataset")["balanced_acc"].mean())
    enc = df[df.model != FLOOR_MODEL].copy()

    per = enc.groupby(["model", "dataset"])["balanced_acc"].mean().reset_index()
    rows = []
    for ds, g in enc.groupby("dataset"):
        s = g.groupby("model")["balanced_acc"].mean()
        f = floor.get(ds, np.nan)
        rows.append({"dataset": ds, "category": CATEGORY[ds],
                     "floor": f, "best": s.max(), "worst": s.min(),
                     "headroom": s.max() - f, "range": s.max() - s.min(),
                     "mdd": mdd_for(g)})
    meta = pd.DataFrame(rows)
    meta["pass_headroom"] = meta.headroom >= HEADROOM_MIN
    meta["pass_mdd"] = meta["range"] > meta["mdd"]
    meta["included"] = meta.pass_headroom & meta.pass_mdd
    meta = meta.sort_values(
        ["category", "headroom"],
        key=lambda s: s.map(lambda v: CATEGORY_ORDER.index(v))
        if s.name == "category" else s)

    per["floor"] = per.dataset.map(floor)
    per["norm"] = ((per.balanced_acc - per.floor) / (1 - per.floor)).clip(lower=0)
    per["category"] = per.dataset.map(CATEGORY)
    return per, meta


# ---------------------------------------------------------------- figures ---
def plot_headroom(meta, out):
    m = meta.iloc[::-1].reset_index(drop=True)      # top of plot = first cat
    y = np.arange(len(m))

    fig, ax = plt.subplots(figsize=(9.5, ROW_H * len(m) + 2.2))
    ax.hlines(y, m.floor * 100, m.best * 100, color="0.75", lw=LW_LINK, zorder=1)
    ax.scatter(m.floor * 100, y, s=MS_POINT, color="0.35", zorder=2)
    ax.scatter(m.best * 100, y, s=MS_POINT,
               color=[CAT_COLOR[c] for c in m.category], zorder=2)

    for i, r in m.iterrows():
        ax.annotate(f"{r.headroom*100:.1f}",
                    ((r.floor + r.best) / 2 * 100, i), fontsize=FS_ANNOT,
                    fontweight="bold", ha="center", va="bottom", color="0.25")
        if not r.pass_headroom:
            ax.axhspan(i - 0.45, i + 0.45, color="#d62728", alpha=0.08, zorder=0)

    ax.set_yticks(y)
    ax.set_yticklabels([ds_label(d) for d in m.dataset],
                       fontsize=FS_TICK, fontweight="bold")
    _bold_x(ax)
    for t, c in zip(ax.get_yticklabels(), m.category):
        t.set_color(CAT_COLOR[c])
    ax.set_xlabel("Balanced Accuracy (%)", fontsize=FS_LABEL)
    ax.set_title(f"Headroom Above the Handcrafted Floor ", fontsize=FS_TITLE)
                #  f"(threshold {HEADROOM_MIN*100:.0f} pp)", fontsize=FS_TITLE)
    ax.grid(axis="x", alpha=0.3)

    handles = [Line2D([], [], marker="o", ls="", color="0.35",
                      label="handcrafted floor")]
    handles += [Line2D([], [], marker="o", ls="", color=CAT_COLOR[c],
                       label=f"best encoder ({CAT_LABEL[c]})")
                for c in CATEGORY_ORDER if c in set(m.category)]
    ax.legend(handles=handles, fontsize=FS_LEGEND, loc="upper left",
              bbox_to_anchor=(0.01, 1.0), frameon=False)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    print(f"-> {out}")


def plot_mdd(meta, out):
    m = meta.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(m))

    fig, ax = plt.subplots(figsize=(10.5, ROW_H * len(m) + 2.2))
    ax.barh(y, m["range"] * 100, color=[CAT_COLOR[c] for c in m.category],
            alpha=0.85, zorder=2, label="_")
    ax.scatter(m.mdd * 100, y, marker="|", s=520, color="k", lw=3.0, zorder=3)

    for i, r in m.iterrows():
        if not r.pass_mdd:
            ax.axhspan(i - 0.45, i + 0.45, color="#d62728", alpha=0.08, zorder=0)

    ax.set_yticks(y)
    ax.set_yticklabels([ds_label(d) for d in m.dataset],
                       fontsize=FS_TICK, fontweight="bold")
    _bold_x(ax)
    for t, c in zip(ax.get_yticklabels(), m.category):
        t.set_color(CAT_COLOR[c])
    ax.set_xlabel("Balanced accuracy (pp)", fontsize=FS_LABEL)
    ax.set_title("Spread across encoders vs. minimum detectable difference",
                 fontsize=FS_TITLE)
    ax.grid(axis="x", alpha=0.3)
    ax.legend(handles=[
        Line2D([], [], marker="s", ls="", color="0.5", label="encoder spread"),
        Line2D([], [], marker="|", ls="", color="k", ms=12, mew=2.2, label="MDD"),
    ], fontsize=FS_LEGEND, loc="lower right", framealpha=0.9)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    print(f"-> {out}")


def plot_normalised(per, meta, out):
    keep = set(meta.loc[meta.included, "dataset"])
    d = per[per.dataset.isin(keep)].copy()
    order = [m for m in MODEL_ORDER if m in set(d.model)]
    ymap = {m: i for i, m in enumerate(order[::-1])}

    fig, ax = plt.subplots(figsize=(10.5, ROW_H * len(order) + 2.2))
    for cat in CATEGORY_ORDER:
        s = d[d.category == cat]
        if s.empty:
            continue
        ax.scatter(s.norm * 100, [ymap[m] for m in s.model], s=MS_POINT,
                   color=CAT_COLOR[cat], alpha=0.85, edgecolors="none",
                   label=CAT_LABEL[cat], zorder=3)

    med = d.groupby("model")["norm"].median()
    for m in order:
        ax.scatter(med[m] * 100, ymap[m], marker="|", s=520, color="k",
                   lw=3.0, zorder=4)

    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([m_label(m) for m in order[::-1]],
                       fontsize=FS_TICK, fontweight="bold")
    _bold_x(ax)
    ax.set_xlabel("Normalised score  $(\\mathrm{BA}-\\mathrm{floor})/"
                  "(1-\\mathrm{floor})$  (%)", fontsize=FS_LABEL)
    n_drop = len(meta) - len(keep)
    ax.set_title(f"Normalised performance on the {len(keep)} included datasets"
                 + (f"  ({n_drop} excluded)" if n_drop else ""),
                 fontsize=FS_TITLE)
    ax.grid(axis="x", alpha=0.3)
    h, l = ax.get_legend_handles_labels()
    h.append(Line2D([], [], marker="|", ls="", color="k", ms=12, mew=2.2,
                    label="median"))
    ax.legend(handles=h, fontsize=FS_LEGEND, loc="upper left",
              bbox_to_anchor=(1.01, 1.0), frameon=False)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    print(f"-> {out}")


def plot_normalised_bars(per, meta, out, split=True):
    """Grouped bars: one bar per material category per encoder.
 
    A single bar per encoder would imply a stable level that the data does not
    support -- the per-dataset spread within an encoder is larger than the
    differences between encoders. Splitting by category keeps the in-domain /
    out-of-domain contrast visible, which is what the averages are for.
 
    split=True splits the encoder list across two side-by-side panels, so the
    figure is wide rather than tall and sits alongside other figures. Both
    panels share one x-axis range and one legend.
    """
    keep = set(meta.loc[meta.included, "dataset"])
    d = per[per.dataset.isin(keep)].copy()
    order = [m for m in MODEL_ORDER if m in set(d.model)]
    cats = [c for c in CATEGORY_ORDER if c in set(d.category)]
 
    g = d.groupby(["model", "category"])["norm"].agg(["mean", "std", "size"])
    h = 0.8 / len(cats)
 
    # split the encoder list in half, first half in the left panel
    if split:
        half = (len(order) + 1) // 2
        blocks = [order[:half], order[half:]]
    else:
        blocks = [order]
 
    # a shared x limit so the two panels are directly comparable
    xmax = max((g["mean"] + g["std"].fillna(0)).max() * 100 * 1.05, 1)
 
    fig, axes = plt.subplots(
        1, len(blocks), sharex=True,
        figsize=(6.2 * len(blocks) + 2.4,
                 (ROW_H + 0.28) * max(len(b) for b in blocks) + 3.2))
    axes = np.atleast_1d(axes)
 
    nmax = max(len(b) for b in blocks)
    for ax, block in zip(axes, blocks):
        # pad at the bottom so both panels align at the top row
        y = np.arange(len(block)) + (nmax - len(block))
        for j, cat in enumerate(cats):
            vals, errs = [], []
            for m in block[::-1]:
                r = g.loc[(m, cat)] if (m, cat) in g.index else None
                vals.append(r["mean"] * 100 if r is not None else np.nan)
                # sd over datasets in the category, not a CI
                errs.append(r["std"] * 100
                            if r is not None and r["size"] > 1 else 0)
            off = (j - (len(cats) - 1) / 2) * h
            ax.barh(y + off, vals, height=h * 0.92, color=CAT_COLOR[cat],
                    alpha=0.9, label=CAT_LABEL[cat], zorder=2,
                    xerr=errs, error_kw=dict(lw=0.8, capsize=2, ecolor="0.35"))
 
        ax.set_yticks(y)
        ax.set_yticklabels([m_label(m) for m in block[::-1]],
                           fontsize=FS_TICK, fontweight="bold")
        _bold_x(ax)
        ax.set_ylim(-0.6, nmax - 0.4)
        ax.set_xlim(0, xmax)
        ax.grid(axis="x", alpha=0.3)
 
    fig.supxlabel("Normalised score  $(\\mathrm{BA}-\\mathrm{floor})/"
                  "(1-\\mathrm{floor})$  (%)", fontsize=FS_LABEL,
                  fontweight="bold")
 
    n_drop = len(meta) - len(keep)
    fig.suptitle(f"Normalised performance by pathology domain "
                 f"({len(keep)} datasets"
                 + (f", {n_drop} excluded)" if n_drop else ")"),
                 fontsize=FS_TITLE, fontweight="bold")
 
    # one legend for the whole figure, to the right of the last panel
    handles, labels = axes[0].get_legend_handles_labels()
    axes[-1].legend(handles, labels, fontsize=FS_LEGEND, loc="lower left",
                    bbox_to_anchor=(0.43, -0.018), frameon=False,
                    title="mean $\\pm$ sd over datasets",
                    title_fontsize=FS_LEGEND)
 
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"-> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--floor", required=True, help="handcrafted results csv")
    ap.add_argument("--out_dir", default="figures")
    ap.add_argument("--norm_style", default="both",
                    choices=["strip", "bars", "both"],
                    help="strip = one point per dataset; bars = grouped by "
                         "pathology domain")
    ap.add_argument("--bars_single_panel", action="store_true",
                help="one tall panel instead of two side by side")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    per, meta = prepare(a.results, a.floor)

    plot_headroom(meta, os.path.join(a.out_dir, "headroom.png"))
    plot_mdd(meta, os.path.join(a.out_dir, "mdd.png"))
    if a.norm_style in ("strip", "both"):
        plot_normalised(per, meta, os.path.join(a.out_dir, "normalised.png"))
    if a.norm_style in ("bars", "both"):
        plot_normalised_bars(per, meta,
                        os.path.join(a.out_dir, "normalised_bars.png"),
                        split=not a.bars_single_panel)

    print("\nper-dataset diagnostics:")
    show = meta.copy()
    show["dataset"] = show.dataset.map(ds_label)
    print(show[["dataset", "category", "floor", "best", "headroom", "range",
                "mdd", "pass_headroom", "pass_mdd", "included"]]
          .round(3).to_string(index=False))

    bad = meta[~meta.included]
    if len(bad):
        print("\nexcluded:")
        for _, r in bad.iterrows():
            why = []
            if not r.pass_headroom:
                why.append(f"headroom {r.headroom:.3f} < {HEADROOM_MIN}")
            if not r.pass_mdd:
                why.append(f"range {r['range']:.3f} <= MDD {r.mdd:.3f}")
            print(f"  {ds_label(r.dataset):12s} " + "; ".join(why))

    meta.to_csv(os.path.join(a.out_dir, "diagnostics.csv"), index=False)
    per.to_csv(os.path.join(a.out_dir, "normalised_scores.csv"), index=False)
    print(f"\n-> {a.out_dir}/diagnostics.csv, normalised_scores.csv")