"""
Relative-performance figures based on within-dataset z-scores.

    python plot_zscores.py --results all_results_no_til.csv --out_dir figures

Balanced accuracy is not comparable across datasets: a 2-class problem and a
12-class problem live on different scales. For each dataset we therefore
express every encoder's score as its distance from the mean of the encoders
evaluated on that same dataset, in units of their spread:

    z = (BA - mean over encoders) / (sd over encoders)

z = 0 is average for that dataset, z = +1 is one standard deviation above the
field. Dataset difficulty cancels, so z can be averaged across datasets.

  z_by_encoder.png   one row per encoder, one point per dataset coloured by
                     material, median marked. Shows both the overall ranking
                     and how consistent each encoder is.
  z_by_family.png    family x material means. Shows where each pretraining
                     domain gains and loses.
  z_variance.png     variance in z explained by encoder identity vs by
                     pretraining family.
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

FS_TICK, FS_LABEL, FS_TITLE, FS_LEGEND, FS_ANNOT = 15, 16, 17, 12, 12
MS_POINT, ROW_H = 130, 0.58
plt.rcParams.update({
    "font.weight": "bold", "axes.labelweight": "bold",
    "axes.titleweight": "bold", "axes.linewidth": 1.4,
    "xtick.major.width": 1.4, "ytick.major.width": 1.4,
})

CATEGORY_ORDER = ["cells", "clusters", "nuclei", "tissue"]
CAT_LABEL = {"cells": "Smear-based\nSingle Cells", "clusters": "FNAC Cell Clusters",
             "nuclei": "Sectioned Nuclei", "tissue": "Sectioned Tissue"}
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
FAMILY_ORDER = ["Natural", "Medical", "Histo.", "Cell", "Cytology"]
FAMILY = {
    "dinov2": "Natural", "siglip2": "Natural",
    "biomedclip": "Medical", "medgemma": "Medical",
    "uni": "Histo.", "virchow": "Histo.", "gigapath": "Histo.",
    "optimus": "Histo.", "phikon": "Histo.", "conch": "Histo.",
    "keep": "Histo.",
    "dinobloom": "Cell", "redDino": "Cell", "cellvit": "Cell",
    "unicas": "Cytology",
}
FAM_COLOR = {"Natural": "#7f7f7f", "Medical": "#8c564b", "Histo.": "#1f77b4",
             "Cell": "#d62728", "Cytology": "#2ca02c"}
MODEL_LABEL = {
    "dinov2": "DINOv2", "siglip2": "SigLIP2", "biomedclip": "BiomedCLIP",
    "medgemma": "MedGemma 1.5", "uni": "UNI2", "virchow": "Virchow2",
    "gigapath": "ProvGigaPath", "optimus": "H-Optimus-1", "phikon": "Phikon",
    "conch": "CONCH", "keep": "KEEP", "dinobloom": "DinoBloom",
    "redDino": "RedDino", "cellvit": "CellViT", "unicas": "UniCAS",
}


def _bold_x(ax):
    ax.tick_params(axis="x", labelsize=FS_TICK)
    for t in ax.get_xticklabels():
        t.set_fontweight("bold")


def prepare(results):
    d = pd.read_csv(results)
    d = d[d.dataset.isin(CATEGORY)]
    g = d.groupby(["model", "dataset"])["balanced_acc"].mean().reset_index()
    # the z-score itself: one dataset at a time, across encoders
    g["z"] = g.groupby("dataset")["balanced_acc"].transform(
        lambda s: (s - s.mean()) / s.std())
    g["category"] = g.dataset.map(CATEGORY)
    g["family"] = g.model.map(FAMILY)
    return g


def r2_of(g, col):
    """Fraction of the variance in z explained by grouping on `col`."""
    gm = g.z.mean()
    tot = ((g.z - gm) ** 2).sum()
    between = sum(len(s) * (s.z.mean() - gm) ** 2 for _, s in g.groupby(col))
    return between / tot


def plot_by_encoder(g, out):
    order = g.groupby("model").z.mean().sort_values().index.tolist()
    ymap = {m: i for i, m in enumerate(order)}

    fig, ax = plt.subplots(figsize=(13.5, ROW_H * len(order) + 2.2))
    ax.axvline(0, color="0.4", lw=1.4, ls="--", zorder=1)
    for cat in CATEGORY_ORDER:
        s = g[g.category == cat]
        ax.scatter(s.z, [ymap[m] for m in s.model], s=MS_POINT,
                   color=CAT_COLOR[cat], alpha=0.85, edgecolors="none",
                   label=CAT_LABEL[cat], zorder=3)
    mean = g.groupby("model").z.mean()
    for m in order:
        ax.scatter(mean[m], ymap[m], marker="|", s=520, color="k", lw=3,
                   zorder=4)

    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([MODEL_LABEL.get(m, m) for m in order],
                       fontsize=FS_TICK, fontweight="bold")
    for t, m in zip(ax.get_yticklabels(), order):
        t.set_color(FAM_COLOR[FAMILY[m]])
    _bold_x(ax)
    ax.set_xlabel("Within-dataset $z$-score", fontsize=FS_LABEL)
    ax.set_title("Relative performance across datasets", fontsize=FS_TITLE)
    ax.grid(axis="x", alpha=0.3)

    h, _ = ax.get_legend_handles_labels()
    h.append(Line2D([], [], marker="|", ls="", color="k", ms=13, mew=3,
                    label="mean"))
    h += [Line2D([], [], marker="s", ls="", color=FAM_COLOR[f], label=f)
          for f in FAMILY_ORDER]
    ax.legend(handles=h, fontsize=FS_LEGEND, loc="lower left",
              bbox_to_anchor=(0.01, 0.2), frameon=False)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    print(f"-> {out}")


def plot_by_family(g, out):
    p = (g.pivot_table(index="family", columns="category", values="z",
                       aggfunc="mean")
         .reindex(index=FAMILY_ORDER, columns=CATEGORY_ORDER))
    x = np.arange(len(CATEGORY_ORDER))
    w = 0.8 / len(FAMILY_ORDER)

    fig, ax = plt.subplots(figsize=(11, 6.2))
    ax.axhline(0, color="0.4", lw=1.4, zorder=1)
    for j, fam in enumerate(FAMILY_ORDER):
        off = (j - (len(FAMILY_ORDER) - 1) / 2) * w
        ax.bar(x + off, p.loc[fam].values, width=w * 0.9,
               color=FAM_COLOR[fam], label=fam, zorder=2)

    ax.set_xticks(x)
    ax.set_xticklabels([CAT_LABEL[c] for c in CATEGORY_ORDER],
                       fontsize=FS_TICK - 2, fontweight="bold")
    ax.tick_params(axis="y", labelsize=FS_TICK)
    for t in ax.get_yticklabels():
        t.set_fontweight("bold")
    ax.set_ylabel("Mean within-dataset $z$-score", fontsize=FS_LABEL)
    ax.set_title("Mean within-dataset z-score by encoder family and domain",fontsize=FS_TITLE)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=FS_LEGEND, loc="lower left", bbox_to_anchor=(0.01, 0.0),
              frameon=False, title="Encoder family", title_fontsize=FS_LEGEND)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    print(f"-> {out}")


def plot_variance(g, out):
    vals = {"Pretraining\nfamily": r2_of(g, "family"),
            "Encoder\nidentity": r2_of(g, "model")}
    fig, ax = plt.subplots(figsize=(6.4, 5.6))
    ax.bar(list(vals), [v * 100 for v in vals.values()],
           color=["#8c564b", "#1f77b4"], width=0.6)
    for i, v in enumerate(vals.values()):
        ax.text(i, v * 100 + 1.5, f"{v*100:.1f}%", ha="center",
                fontsize=FS_ANNOT + 2, fontweight="bold")
    ax.set_ylim(0, max(vals.values()) * 100 * 1.25)
    ax.tick_params(labelsize=FS_TICK)
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set_fontweight("bold")
    ax.set_ylabel("Variance in $z$ explained (%)", fontsize=FS_LABEL)
    ax.set_title("What predicts performance?", fontsize=FS_TITLE)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    print(f"-> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out_dir", default="figures")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    g = prepare(a.results)
    plot_by_encoder(g, os.path.join(a.out_dir, "z_by_encoder.png"))
    plot_by_family(g, os.path.join(a.out_dir, "z_by_family.png"))
    plot_variance(g, os.path.join(a.out_dir, "z_variance.png"))

    g.to_csv(os.path.join(a.out_dir, "zscores.csv"), index=False)

    print("\nmean z by encoder:")
    print(g.groupby(["family", "model"]).z.mean().round(2)
          .sort_values(ascending=False).to_string())
    print("\nmean z by family x material:")
    print(g.pivot_table(index="family", columns="category", values="z",
                        aggfunc="mean")
          .reindex(index=FAMILY_ORDER, columns=CATEGORY_ORDER)
          .round(2).to_string())
    print(f"\nvariance explained: family {r2_of(g,'family'):.3f}, "
          f"encoder {r2_of(g,'model'):.3f} "
          f"({r2_of(g,'model')/r2_of(g,'family'):.2f}x)")
    print(f"\n-> {a.out_dir}/zscores.csv")