"""
Dataset-diagnostics and normalisation figures, from the main probe results.

    python plot_diagnostics.py --results probe_results/all_results.csv \
        --floor probe_results/isbi_handcrafted/all_results.csv --out_dir figures

  headroom.png         per dataset: handcrafted floor, best encoder, and the
                       inclusion threshold floor + MDD_MULT x MDD.
  mdd.png              per dataset: best-worst and best-second gaps vs. the MDD.
  normalised.png       per encoder: N = (BA - floor)/(1 - floor), one point per
                       included dataset, coloured by category.
  normalised_bars.png  per encoder: mean N per category (sd over datasets).

The inclusion rule, the MDD and the dataset/category map are imported from
analysis.py, so the figures cannot disagree with the tables. N is NOT clipped:
encoders below the floor appear as negative values.
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import sys
sys.path.insert(0, "/home/roba.majzoub/research/scale")
from analysis import CATEGORY, MDD_MULT, FLOOR_MODEL, mdd_for as _mdd_for

# ------------------------------------------------------------------ style ---
FS_TICK, FS_LABEL, FS_TITLE, FS_LEGEND, FS_ANNOT = 20, 22, 24, 19, 19
MS_POINT = 130
LW_LINK = 4.5
ROW_H = 0.58
plt.rcParams.update({
    "font.weight": "bold", "axes.labelweight": "bold",
    "axes.titleweight": "bold", "axes.linewidth": 1.4,
    "xtick.major.width": 1.4, "ytick.major.width": 1.4,
})

# ---------------------------------------------------------------- labels ---
CATEGORY_ORDER = ["cells", "cytology", "nuclei", "tissue"]
CAT_LABEL = {"cells": "Single cells", "cytology": "Cytology",
             "nuclei": "Nuclei", "tissue": "Tissue"}

# same hues as the table column colours, strengthened for plotting
CAT_COLOR = {"cells": "#346fb2",      # blue     <- singlecell (242,248,255)
             "cytology": "#2c966c",   # green    <- cluster    (242,252,248)
             "nuclei": "#d14751",     # rose-red <- nuclei     (255,240,240)
             "tissue": "#724db2"}     # violet   <- tissue     (242,238,255)

DATASET_LABEL = {
    "acevedo": "Acevedo", "wbc_attr": "WBC-Att", "matek": "AML-LMU",
    "helmholtz_cell": "AML-MLL", "lld_cell": "LLD",
    "fnac": "FNAC", "multicyto_agnor": "MultiCyto",
    "pannuke": "PanNuke", "nucls": "NuCLS",
    "breakhis": "BreakHis", "databiox": "DataBiox", "kather5k": "Kather-5K",
    "patchcamelyon": "PCam",
}
MODEL_LABEL = {
    "dinov2": "DINOv2", "siglip2": "SigLIP2",
    "biomedclip": "BiomedCLIP", "medgemma": "MedGemma",
    "uni": "UNI2-h", "virchow": "Virchow2", "gigapath": "Prov-GigaPath",
    "optimus": "H-Optimus-1", "phikon": "Phikon-v2", "conch": "CONCH",
    "keep": "KEEP",
    "dinobloom": "DinoBloom", "redDino": "RedDino", "cellvit": "CellViT",
    "unicas": "UniCAS", "cytofm": "CytoFM", "crown": "CROWN",
}
MODEL_ORDER = list(MODEL_LABEL)


def ds_label(d):
    return DATASET_LABEL.get(d, d)


def m_label(m):
    return MODEL_LABEL.get(m, m)


def _bold_ticks(ax):
    ax.tick_params(axis="both", labelsize=FS_TICK)
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set_fontweight("bold")


def _colour_yticks(ax, cats):
    for t, c in zip(ax.get_yticklabels(), cats):
        t.set_color(CAT_COLOR[c])


# ------------------------------------------------------------------- data ---
def prepare(results, floor_csv):
    df = pd.read_csv(results)
    if floor_csv:
        df = pd.concat([df, pd.read_csv(floor_csv)], ignore_index=True)
    df = df[df.dataset.isin(CATEGORY)].copy()

    floor = df[df.model == FLOOR_MODEL].groupby("dataset")["balanced_acc"].mean()
    enc = df[df.model != FLOOR_MODEL].copy()

    rows = []
    for ds, g in enc.groupby("dataset"):
        s = g.groupby("model")["balanced_acc"].mean().sort_values(ascending=False)
        f = floor.get(ds, np.nan)
        rows.append({
            "dataset": ds, "category": CATEGORY[ds], "floor": f,
            "best": s.iloc[0], "second": s.iloc[1] if len(s) > 1 else np.nan,
            "worst": s.iloc[-1],
            "headroom": s.iloc[0] - f, "range": s.iloc[0] - s.iloc[-1],
            "top2_gap": s.iloc[0] - s.iloc[1] if len(s) > 1 else np.nan,
            "mdd": _mdd_for(g)[0],
        })
    meta = pd.DataFrame(rows)
    meta["pass_headroom"] = meta.headroom >= MDD_MULT * meta.mdd
    meta["pass_mdd"] = meta["range"] > meta.mdd
    meta["included"] = meta.pass_headroom & meta.pass_mdd
    meta["winner_resolved"] = meta.top2_gap > meta.mdd
    meta["_c"] = meta.category.map(CATEGORY_ORDER.index)
    meta = meta.sort_values(["_c", "headroom"]).drop(columns="_c").reset_index(drop=True)

    per = enc.groupby(["model", "dataset"])["balanced_acc"].mean().reset_index()
    per["floor"] = per.dataset.map(floor)
    per["norm"] = (per.balanced_acc - per.floor) / (1 - per.floor)   # not clipped
    per["below_floor"] = per.balanced_acc < per.floor
    per["category"] = per.dataset.map(CATEGORY)
    return per, meta


# ---------------------------------------------------------------- figures ---
def plot_headroom(meta, out):
    m = meta.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(m))

    fig, ax = plt.subplots(figsize=(15.5, ROW_H * len(m) + 2.2))
    ax.hlines(y, m.floor * 100, m.best * 100, color="0.75", lw=LW_LINK, zorder=1)
    ax.scatter(m.floor * 100, y, s=MS_POINT, color="0.35", zorder=2)
    ax.scatter(m.best * 100, y, s=MS_POINT,
               color=[CAT_COLOR[c] for c in m.category], zorder=2)
    ax.scatter((m.floor + MDD_MULT * m.mdd) * 100, y, marker="|", s=520,
               color="k", lw=3.0, zorder=3)

    for i, r in m.iterrows():
        ax.annotate(f"{r.headroom * 100:.1f}",
                    ((r.floor + r.best) / 2 * 100, i), fontsize=FS_ANNOT,
                    fontweight="bold", ha="center", va="bottom", color="0.25")
        if not r.pass_headroom:
            ax.axhspan(i - 0.45, i + 0.45, color="0.5", alpha=0.12, zorder=0)

    ax.set_yticks(y)
    ax.set_yticklabels([ds_label(d) for d in m.dataset])
    _bold_ticks(ax)
    _colour_yticks(ax, m.category)
    ax.set_xlabel("Balanced accuracy (%)", fontsize=FS_LABEL)
    ax.set_title(f"Headroom above the handcrafted floor "
                 f"(inclusion: $\\mathcal{{H}} \\geq {MDD_MULT}\\times$MDD)",
                 fontsize=FS_TITLE)
    ax.grid(axis="x", alpha=0.3)

    handles = [Line2D([], [], marker="o", ls="", color="0.35", ms=10,
                      label="handcrafted floor"),
               Line2D([], [], marker="|", ls="", color="k", ms=12, mew=2.2,
                      label=f"floor + {MDD_MULT}$\\times$MDD")]
    handles += [Line2D([], [], marker="o", ls="", color=CAT_COLOR[c], ms=10,
                       label=f"best encoder ({CAT_LABEL[c]})")
                for c in CATEGORY_ORDER if c in set(m.category)]
    ax.legend(handles=handles, fontsize=FS_LEGEND, loc="upper left",
              bbox_to_anchor=(1.01, 1.0), frameon=False)
    fig.tight_layout(); fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"-> {out}")


def plot_mdd(meta, out):
    m = meta.iloc[::-1].reset_index(drop=True)
    y = np.arange(len(m))

    fig, ax = plt.subplots(figsize=(10.5, ROW_H * len(m) + 2.2))
    ax.barh(y, m["range"] * 100, color=[CAT_COLOR[c] for c in m.category],
            alpha=0.85, zorder=2)
    ax.scatter(m.mdd * 100, y, marker="|", s=520, color="k", lw=3.0, zorder=3)
    ax.scatter(m.top2_gap * 100, y, marker="D", s=95, facecolor="white",
               edgecolor="k", linewidth=1.8, zorder=4)

    for i, r in m.iterrows():
        if not r.pass_mdd:
            ax.axhspan(i - 0.45, i + 0.45, color="0.5", alpha=0.12, zorder=0)

    ax.set_yticks(y)
    ax.set_yticklabels([ds_label(d) for d in m.dataset])
    _bold_ticks(ax)
    _colour_yticks(ax, m.category)
    ax.set_xlabel("Balanced accuracy (pp)", fontsize=FS_LABEL)
    ax.set_title("Spread across encoders vs. minimum detectable difference",
                 fontsize=FS_TITLE)
    ax.grid(axis="x", alpha=0.3)
    ax.legend(handles=[
        Line2D([], [], marker="s", ls="", color="0.5", ms=10,
               label="best $-$ worst encoder"),
        Line2D([], [], marker="D", ls="", markerfacecolor="white",
               markeredgecolor="k", markeredgewidth=1.8, ms=9,
               label="best $-$ second encoder"),
        Line2D([], [], marker="|", ls="", color="k", ms=12, mew=2.2, label="MDD"),
    ], fontsize=FS_LEGEND, loc="lower right", framealpha=0.9)
    fig.tight_layout(); fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"-> {out}")


def plot_normalised(per, meta, out):
    keep = set(meta.loc[meta.included, "dataset"])
    d = per[per.dataset.isin(keep)]
    order = [m for m in MODEL_ORDER if m in set(d.model)]
    ymap = {m: i for i, m in enumerate(order[::-1])}

    fig, ax = plt.subplots(figsize=(10.5, ROW_H * len(order) + 2.2))
    ax.axvline(0, color="0.3", lw=1.2, zorder=1)          # the floor
    for cat in CATEGORY_ORDER:
        s = d[d.category == cat]
        if len(s):
            ax.scatter(s.norm * 100, [ymap[m] for m in s.model], s=MS_POINT,
                       color=CAT_COLOR[cat], alpha=0.85, edgecolors="none",
                       label=CAT_LABEL[cat], zorder=3)

    med = d.groupby("model")["norm"].median()
    for mdl in order:
        ax.scatter(med[mdl] * 100, ymap[mdl], marker="|", s=520, color="k",
                   lw=3.0, zorder=4)

    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([m_label(m) for m in order[::-1]])
    _bold_ticks(ax)
    ax.set_xlabel("Normalised score $(\\mathrm{BA}-\\mathrm{floor})/"
                  "(1-\\mathrm{floor})$ (%)", fontsize=FS_LABEL)
    n_drop = len(meta) - len(keep)
    ax.set_title(f"Normalised performance on the {len(keep)} included datasets"
                 + (f" ({n_drop} excluded)" if n_drop else ""), fontsize=FS_TITLE)
    ax.grid(axis="x", alpha=0.3)
    h, _ = ax.get_legend_handles_labels()
    h.append(Line2D([], [], marker="|", ls="", color="k", ms=12, mew=2.2,
                    label="median"))
    ax.legend(handles=h, fontsize=FS_LEGEND, loc="upper left",
              bbox_to_anchor=(1.01, 1.0), frameon=False)
    fig.tight_layout(); fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"-> {out}")


def plot_normalised_bars(per, meta, out, split=True):
    """Mean N per category for each encoder; error bars are sd over datasets."""
    keep = set(meta.loc[meta.included, "dataset"])
    d = per[per.dataset.isin(keep)]
    order = [m for m in MODEL_ORDER if m in set(d.model)]
    cats = [c for c in CATEGORY_ORDER if c in set(d.category)]
    g = d.groupby(["model", "category"])["norm"].agg(["mean", "std", "size"])
    h = 0.8 / len(cats)

    blocks = ([order[:(len(order) + 1) // 2], order[(len(order) + 1) // 2:]]
              if split else [order])
    sd = g["std"].fillna(0)
    xmax = max((g["mean"] + sd).max() * 105, 1)
    xmin = min((g["mean"] - sd).min() * 105, 0)
    nmax = max(len(b) for b in blocks)

    fig, axes = plt.subplots(1, len(blocks), sharex=True,
                             figsize=(6.2 * len(blocks) + 2.4,
                                      (ROW_H + 0.28) * nmax + 2.2))
    axes = np.atleast_1d(axes)

    for ax, block in zip(axes, blocks):
        y = np.arange(len(block)) + (nmax - len(block))
        for j, cat in enumerate(cats):
            vals, errs = [], []
            for mdl in block[::-1]:
                if (mdl, cat) in g.index:
                    r = g.loc[(mdl, cat)]
                    vals.append(r["mean"] * 100)
                    errs.append(r["std"] * 100 if r["size"] > 1 else 0)
                else:
                    vals.append(np.nan); errs.append(0)
            off = (j - (len(cats) - 1) / 2) * h
            ax.barh(y + off, vals, height=h * 0.92, color=CAT_COLOR[cat],
                    alpha=0.9, label=CAT_LABEL[cat], zorder=2, xerr=errs,
                    error_kw=dict(lw=0.8, capsize=2, ecolor="0.35"))
        ax.axvline(0, color="0.3", lw=1.2, zorder=1)
        ax.set_yticks(y)
        ax.set_yticklabels([m_label(m) for m in block[::-1]])
        _bold_ticks(ax)
        ax.set_ylim(-0.6, nmax - 0.4)
        ax.set_xlim(xmin, xmax)
        ax.grid(axis="x", alpha=0.3)

    fig.supxlabel("Normalised score $(\\mathrm{BA}-\\mathrm{floor})/"
                  "(1-\\mathrm{floor})$ (%)", fontsize=FS_LABEL, fontweight="bold")
    n_drop = len(meta) - len(keep)
    fig.suptitle(f"Normalised performance by category ({len(keep)} datasets"
                 + (f", {n_drop} excluded)" if n_drop else ")"),
                 fontsize=FS_TITLE, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    axes[-1].legend(handles, labels, fontsize=FS_LEGEND, loc="upper left",
                    bbox_to_anchor=(1.01, 1.0), frameon=False,
                    title="mean $\\pm$ sd over datasets", title_fontsize=FS_LEGEND)
    fig.tight_layout(rect=[0, 0.03, 1, 0.95])
    fig.savefig(out, dpi=150, bbox_inches="tight"); plt.close(fig)
    print(f"-> {out}")


# ------------------------------------------------------------------- main ---
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--floor", required=True, help="handcrafted all_results.csv")
    ap.add_argument("--out_dir", default="figures")
    ap.add_argument("--bars_single_panel", action="store_true")
    ap.add_argument("--norm_style", default="both", choices=["strip", "bars", "both"])
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    per, meta = prepare(a.results, a.floor)

    plot_headroom(meta, os.path.join(a.out_dir, "headroom.png"))
    plot_mdd(meta, os.path.join(a.out_dir, "mdd.png"))
    if a.norm_style in ("strip", "both"):
        plot_normalised(per, meta, os.path.join(a.out_dir, "normalised.png"))
    if a.norm_style in ("bars", "both"):
        plot_normalised_bars(per, meta, os.path.join(a.out_dir, "normalised_bars.png"),
                             split=not a.bars_single_panel)

    show = meta.assign(dataset=meta.dataset.map(ds_label))
    print("\nper-dataset diagnostics:")
    print(show[["dataset", "category", "floor", "best", "headroom", "range",
                "top2_gap", "mdd", "pass_headroom", "pass_mdd", "included",
                "winner_resolved"]].round(3).to_string(index=False))

    print(f"\nincluded: {int(meta.included.sum())}/{len(meta)}")
    for _, r in meta[~meta.included].iterrows():
        why = []
        if not r.pass_headroom:
            why.append(f"headroom {r.headroom:.3f} < {MDD_MULT} x MDD {r.mdd:.3f}")
        if not r.pass_mdd:
            why.append(f"range {r['range']:.3f} <= MDD {r.mdd:.3f}")
        print(f"  EXCLUDED {ds_label(r.dataset):12s} " + "; ".join(why))

    print(f"\nleader separable from runner-up on {int(meta.winner_resolved.sum())}"
          f"/{len(meta)} datasets (top2_gap > MDD)")
    kept = per[per.dataset.isin(meta.loc[meta.included, "dataset"])]
    print(f"encoder-dataset pairs below the floor: {int(kept.below_floor.sum())}/{len(kept)}")

    meta.to_csv(os.path.join(a.out_dir, "diagnostics.csv"), index=False)
    per.to_csv(os.path.join(a.out_dir, "normalised_scores.csv"), index=False)
    print(f"\n-> {a.out_dir}/diagnostics.csv, normalised_scores.csv")