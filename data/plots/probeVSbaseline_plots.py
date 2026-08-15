"""
Plots from all_results.csv (and optionally baseline_results.csv).

python data/probeVSbaseline_plots.py --results probe_results/all_results.csv --baselines /l/users/roba.majzoub/scale/ba

Writes four PNGs to --out_dir.
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# display order; anything not listed is appended
MODEL_ORDER = ["dinov2", "siglip2", "biomedclip", "medgemma",
               "uni", "virchow", "gigapath", "optimus", "phikon", "conch", "keep",
               "dinobloom", "reddino", "cellvit"]

CATEGORY = {
    "acevedo": "cells", "wbc_attr": "cells", "matek": "cells",
    "helmholtz_cell": "cells", "lld_cell": "cells",
    "fnac": "cytology", "fnac_paired_mgg": "cytology", "fnac_paired_pap": "cytology",
    "pannuke": "nuclei", "nucls": "nuclei",
    "breakhis": "tissue", "databiox": "tissue", "kather5k": "tissue",
    "pcam": "tissue", "tcga_tils": "tissue",
}


def order(models):
    known = [m for m in MODEL_ORDER if m in models]
    return known + sorted(set(models) - set(known))


# ---------------------------------------------------------------- 1. heatmap
def heatmap(df, out):
    piv = df.pivot_table(index="model", columns="dataset", values="balanced_acc")
    piv = piv.reindex(order(piv.index))
    cols = sorted(piv.columns, key=lambda d: (CATEGORY.get(d, "zz"), d))
    piv = piv[cols]

    fig, ax = plt.subplots(figsize=(1 + 0.55 * len(cols), 1 + 0.35 * len(piv)))
    im = ax.imshow(piv.values, cmap="viridis", aspect="auto", vmin=0.3, vmax=1.0)

    ax.set_xticks(range(len(cols)), cols, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(piv)), piv.index, fontsize=8)
    for i in range(len(piv)):
        for j in range(len(cols)):
            v = piv.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v*100:.0f}", ha="center", va="center",
                        fontsize=6, color="w" if v < 0.75 else "k")
    fig.colorbar(im, ax=ax, label="balanced accuracy", shrink=0.7)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"-> {out}")


# ------------------------------------------------------ 2. bars per category
def category_bars(df, out):
    d = df.copy()
    d["category"] = d["dataset"].map(CATEGORY)
    d = d.dropna(subset=["category"])
    piv = d.pivot_table(index="model", columns="category", values="balanced_acc")
    piv = piv.reindex(order(piv.index))
    cats = [c for c in ["cells", "cytology", "nuclei", "tissue"] if c in piv.columns]

    x = np.arange(len(piv))
    w = 0.8 / len(cats)
    fig, ax = plt.subplots(figsize=(1.2 + 0.7 * len(piv), 4))
    for i, c in enumerate(cats):
        ax.bar(x + i * w, piv[c], w, label=c)
    ax.set_xticks(x + 0.4 - w / 2, piv.index, rotation=45, ha="right", fontsize=8)
    ax.set_ylabel("balanced accuracy")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8, ncol=len(cats))
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"-> {out}")


# -------------------------------------------------------- 3. headroom scatter
def headroom(df, base, out):
    best = df.groupby("dataset")["balanced_acc"].max()
    ref = (base.groupby("dataset")["balanced_acc"].mean()
           if base is not None else pd.Series(dtype=float))
    chance = (base.groupby("dataset")["chance"].first()
              if base is not None else pd.Series(dtype=float))

    ds = [d for d in best.index if d in chance.index]
    if not ds:
        print("no overlap between results and baselines; skipping headroom plot")
        return

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.scatter(chance[ds], best[ds], s=40, label="best encoder")
    ax.scatter(chance[ds], ref[ds], s=40, marker="^", label="ResNet-18")
    for d in ds:
        ax.annotate(d, (chance[d], best[d]), fontsize=7,
                    xytext=(3, 3), textcoords="offset points")
    lim = [0, 1]
    ax.plot(lim, lim, "k--", lw=0.8, alpha=0.5, label="chance")
    ax.set_xlabel("chance (1 / n classes)")
    ax.set_ylabel("balanced accuracy")
    ax.set_xlim(0, 0.6); ax.set_ylim(0, 1.05)
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"-> {out}")


# ------------------------------------------------------------- 4. stain slope
def stain_slope(df, out, a="fnac_paired_mgg", b="fnac_paired_pap"):
    piv = df.pivot_table(index="model", columns="dataset", values="balanced_acc")
    if a not in piv.columns or b not in piv.columns:
        print("paired FNAC results not found; skipping slope plot")
        return
    piv = piv[[a, b]].dropna()

    fig, ax = plt.subplots(figsize=(4, 5))
    for m, row in piv.iterrows():
        ax.plot([0, 1], [row[a], row[b]], "-o", ms=4, lw=1)
        ax.annotate(m, (1, row[b]), fontsize=7,
                    xytext=(4, -2), textcoords="offset points")
    ax.set_xticks([0, 1], ["MGG\n(Romanowsky)", "PAP\n(hematoxylin)"], fontsize=9)
    ax.set_xlim(-0.15, 1.5)
    ax.set_ylabel("balanced accuracy")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"-> {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True)
    p.add_argument("--baselines", default=None)
    p.add_argument("--out_dir", default="figures")
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    df = pd.read_csv(args.results)
    base = pd.read_csv(args.baselines) if args.baselines else None

    heatmap(df, os.path.join(args.out_dir, "heatmap.png"))
    category_bars(df, os.path.join(args.out_dir, "category_bars.png"))
    stain_slope(df, os.path.join(args.out_dir, "stain_slope.png"))
    if base is not None:
        headroom(df, base, os.path.join(args.out_dir, "headroom.png"))