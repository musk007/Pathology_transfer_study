"""
Radar plot of the main-table results, by material category.

    python plot_radar.py --results all_results_no_til.csv --out_dir figures
    python plot_radar.py --results all_results_no_til.csv --metric z

  --metric z     mean within-dataset z-score per category (default)
  --metric norm  normalised score, needs --floor
  --panels one   all encoders on one radar (dense)
  --panels fam   one radar per family (default, readable)
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FS_TICK, FS_LABEL, FS_TITLE, FS_LEGEND = 13, 14, 15, 10
plt.rcParams.update({"font.weight": "bold", "axes.labelweight": "bold",
                     "axes.titleweight": "bold"})

CAT_ORDER = ["cells", "clusters", "nuclei", "tissue"]
CAT_LABEL = {"cells": "Smear-based\nsingle cells", "clusters": "FNAC\ncell clusters",
             "nuclei": "Sectioned\nnuclei", "tissue": "Sectioned\ntissue"}
CATEGORY = {"acevedo": "cells", "wbc_attr": "cells", "matek": "cells",
            "helmholtz_cell": "cells", "lld_cell": "cells",
            "fnac": "clusters", "fnac_paired_mgg": "clusters",
            "fnac_paired_pap": "clusters",
            "pannuke": "nuclei", "nucls": "nuclei",
            "breakhis": "tissue", "databiox": "tissue", "kather5k": "tissue",
            "patchcamelyon": "tissue"}
FAM_ORDER = ["Natural", "Medical", "Histo.", "Cell", "Cytology"]
FAMILY = {"dinov2": "Natural", "siglip2": "Natural",
          "biomedclip": "Medical", "medgemma": "Medical",
          "uni": "Histo.", "virchow": "Histo.", "gigapath": "Histo.",
          "optimus": "Histo.", "phikon": "Histo.", "conch": "Histo.",
          "keep": "Histo.",
          "dinobloom": "Cell", "redDino": "Cell", "cellvit": "Cell",
          "unicas": "Cytology"}
# Explicit per-encoder colours. Each family keeps one hue region, but the
# shades inside a family are chosen by hand rather than sampled from a ramp,
# so that no two encoders come out near-identical.
MODEL_COLOR = {
    # Natural -- greys, well separated in lightness
    "dinov2": "#1a1a1a", "siglip2": "#9e9e9e",
    # Medical -- olive / amber
    "biomedclip": "#8c6d1f", "medgemma": "#e0a800",
    # Histopathology -- violet through magenta to warm pink
    "uni": "#4a1486", "virchow": "#7b3294", "gigapath": "#a63ba1",
    "optimus": "#c2549b", "phikon": "#d96ba8", "conch": "#e392c0",
    "keep": "#f0b6d6",
    # Cell -- teal through blue
    "dinobloom": "#0b5d69", "redDino": "#1f8fa8", "cellvit": "#6fc4d6",
    # Cytology -- green
    "unicas": "#2e8b3d",
}
FAM_COLOR = {"Natural": "#1a1a1a", "Medical": "#8c6d1f", "Histo.": "#7b3294",
             "Cell": "#1f8fa8", "Cytology": "#2e8b3d"}


def enc_color(m):
    return MODEL_COLOR.get(str(m), MODEL_COLOR.get(str(m).lower(), "#777777"))


MODEL_LABEL = {"dinov2": "DINOv2", "siglip2": "SigLIP2",
               "biomedclip": "BiomedCLIP", "medgemma": "MedGemma 1.5",
               "uni": "UNI2", "virchow": "Virchow2", "gigapath": "ProvGigaPath",
               "optimus": "H-Optimus-1", "phikon": "Phikon", "conch": "CONCH",
               "keep": "KEEP", "dinobloom": "DinoBloom", "redDino": "RedDino",
               "cellvit": "CellViT", "unicas": "UniCAS"}


def m_label(m):
    return MODEL_LABEL.get(str(m).lower(), m)


def prepare(results, metric, floor_csv=None):
    d = pd.read_csv(results)
    if floor_csv:
        d = pd.concat([d, pd.read_csv(floor_csv)], ignore_index=True)
    d = d[d.dataset.isin(CATEGORY)]
    floor = (d[d.model == "handcrafted"].groupby("dataset")["balanced_acc"].mean()
             if (d.model == "handcrafted").any() else None)
    enc = d[d.model != "handcrafted"]

    g = enc.groupby(["model", "dataset"])["balanced_acc"].mean().reset_index()
    if metric == "raw":
        g["v"] = g.balanced_acc * 100
    elif metric == "z":
        g["v"] = g.groupby("dataset")["balanced_acc"].transform(
            lambda s: (s - s.mean()) / s.std())
    else:
        if floor is None:
            raise SystemExit("--metric norm needs a handcrafted floor")
        g["v"] = ((g.balanced_acc - g.dataset.map(floor))
                  / (1 - g.dataset.map(floor))).clip(lower=0) * 100
    g["category"] = g.dataset.map(CATEGORY)
    g["family"] = g.model.map(FAMILY)
    return g.pivot_table(index="model", columns="category", values="v",
                         aggfunc="mean").reindex(columns=CAT_ORDER)


def _axes(fig, pos, cats, rmin, rmax, ticks):
    ax = fig.add_subplot(*pos, polar=True)
    ang = np.linspace(0, 2 * np.pi, len(cats), endpoint=False)
    ax.set_xticks(ang)
    ax.set_xticklabels([CAT_LABEL[c] for c in cats], fontsize=FS_TICK - 1,
                       fontweight="bold")
    ax.set_ylim(rmin, rmax)
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{t:g}" for t in ticks], fontsize=FS_TICK - 3)
    ax.grid(alpha=0.35)
    return ax, ang


def radar(piv, out, metric, panels="fam"):
    cats = list(piv.columns)
    rmin = np.floor(piv.values.min() * 10) / 10
    rmax = np.ceil(piv.values.max() * 10) / 10
    pad = (rmax - rmin) * 0.08
    rmin, rmax = rmin - pad, rmax + pad
    ticks = np.round(np.linspace(rmin, rmax, 5), 2)

    fams = [f for f in FAM_ORDER if f in {FAMILY.get(m) for m in piv.index}]
    fams_all = fams
    n = len(fams) if panels == "fam" else 1
    ncol = min(3, n)
    nrow = int(np.ceil(n / ncol))
    # grid must hold every panel, not just ncol*nrow-1 of them
    while nrow * ncol < n:
        nrow += 1
    fig = plt.figure(figsize=((5.2 * ncol, 6.4 * nrow) if panels == "fam"
                          else (10.5, 8.5)))

    def close(v):
        return np.concatenate([v, v[:1]])

    if panels == "one":
        ax, ang = _axes(fig, (1, 1, 1), cats, rmin, rmax, ticks)
        styles = ["-", "--", "-.", ":", (0, (3, 1, 1, 1)),
                  (0, (5, 2)), (0, (1, 1))]
        handles = []
        for fam in fams_all:
            members = [m for m in piv.index if FAMILY[m] == fam]
            shades = [enc_color(m) for m in members]
            for si, m in enumerate(members):
                ln, = ax.plot(close(ang), close(piv.loc[m].values), lw=2.0,
                              color=shades[si], ls=styles[si % len(styles)],
                              marker="o", ms=4, label=m_label(m))
                handles.append(ln)
        ax.legend(handles=handles, fontsize=FS_LEGEND - 1, loc="upper left",
                  bbox_to_anchor=(1.14, 1.03), frameon=False, ncol=1)
    else:
        for i, fam in enumerate(fams):
            ax, ang = _axes(fig, (nrow, ncol, i + 1), cats, rmin, rmax, ticks)
            # every encoder faintly, for context
            for m in piv.index:
                ax.plot(close(ang), close(piv.loc[m].values), lw=0.8,
                        color="0.88", zorder=1)
            members = [m for m in piv.index if FAMILY[m] == fam]
            shades = [enc_color(m) for m in members]
            styles = ["-", "--", "-.", ":", (0, (3, 1, 1, 1)),
                      (0, (5, 2)), (0, (1, 1))]
            for si, m in enumerate(members):
                v = close(piv.loc[m].values)
                ax.plot(close(ang), v, lw=2.2, color=shades[si],
                        ls=styles[si % len(styles)],
                        marker="o", ms=5, label=m_label(m), zorder=3)
            ax.set_title(fam, fontsize=FS_TITLE, color=FAM_COLOR[fam], pad=22)
            leg_ncol = 2 if len(ax.get_lines()) > 8 else 1
            ax.legend(fontsize=FS_LEGEND - 1, loc="upper center",
                      bbox_to_anchor=(0.5, -0.12), frameon=False,
                      ncol=leg_ncol)

    lab = {"raw": "Balanced accuracy (%)",
           "z": "Mean within-dataset $z$-score",
           "norm": "Normalised score (%)"}[metric]
    fig.suptitle(f"{lab} by material category", fontsize=FS_TITLE + 1,
                 fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"-> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--floor", default=None)
    ap.add_argument("--metric", default="raw", choices=["raw", "z", "norm"])
    ap.add_argument("--panels", default="fam", choices=["fam", "one"])
    ap.add_argument("--out_dir", default="figures")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    piv = prepare(a.results, a.metric, a.floor)
    radar(piv, os.path.join(a.out_dir, f"radar_{a.metric}_{a.panels}.png"),
          a.metric, a.panels)
    print()
    print(piv.round(2).to_string())