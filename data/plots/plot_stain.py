"""
Alternative views of the stain probe.

    python plot_stain2.py --csv stain_probe.csv --out_dir figures --style all

  slope     : within -> cross as a slope chart. Two vertical axes; each encoder
              is a line. Steeper line = larger cross-stain penalty. Reads as
              "what happens when the stain changes" rather than as two points.
  scatter   : diagnostic accuracy against cross-stain penalty, with the fitted
              trend. Shows that most of the penalty ordering tracks how strong
              the encoder was to begin with, which the ranked bars hide.
  grouped   : paired bars, within vs cross, one pair per encoder. Familiar and
              compact; the gap between the pair is the penalty.
  stainvcon : stain decodability against diagnostic accuracy, with the y=x
              line. One panel showing that every encoder reads the stain far
              more easily than the diagnosis.
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats

FS_TICK, FS_LABEL, FS_TITLE, FS_LEGEND, FS_ANNOT = 14, 15, 16, 11, 11
plt.rcParams.update({
    "font.weight": "bold", "axes.labelweight": "bold",
    "axes.titleweight": "bold", "axes.linewidth": 1.3,
    "xtick.major.width": 1.3, "ytick.major.width": 1.3,
})

MODEL_DISPLAY = {
    "biomedclip": "BiomedCLIP", "cellvit": "CellViT", "conch": "CONCH",
    "dinobloom": "DinoBloom", "dinov2": "DINOv2", "gigapath": "Prov\nGigaPath",
    "keep": "KEEP", "medgemma": "MedGemma\n1.5", "optimus": "H-Optimus-1",
    "phikon": "Phikon", "reddino": "RedDino", "siglip2": "SigLIP2",
    "uni": "UNI2", "unicas": "UniCAS", "virchow": "Virchow2",
}
FAMILY = {
    "dinov2": "Natural", "siglip2": "Natural",
    "biomedclip": "Medical", "medgemma": "Medical",
    "uni": "Histo.", "virchow": "Histo.", "gigapath": "Histo.",
    "optimus": "Histo.", "phikon": "Histo.", "conch": "Histo.", "keep": "Histo.",
    "dinobloom": "Cell", "reddino": "Cell", "cellvit": "Cell",
    "unicas": "Cytology",
}
FAM_COLOR = {"Natural": "#7f7f7f", "Medical": "#8c564b", "Histo.": "#1f77b4",
             "Cell": "#d62728", "Cytology": "#2ca02c"}
FAM_ORDER = ["Natural", "Medical", "Histo.", "Cell", "Cytology"]
C_WITHIN, C_CROSS = "#1f77b4", "#d62728"


def m_label(m):
    return MODEL_DISPLAY.get(str(m).lower(), m)


def fam_of(m):
    return FAMILY.get(str(m).lower(), "Natural")


def _bold(ax):
    ax.tick_params(labelsize=FS_TICK)
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set_fontweight("bold")


def prepare(csv):
    d = pd.read_csv(csv)
    d["within"] = d[["within_MGG", "within_PAP"]].mean(axis=1, skipna=False)
    d["cross"] = d[["MGG2PAP", "PAP2MGG"]].mean(axis=1, skipna=False)
    d["penalty"] = d["within"] - d["cross"]
    g = d.groupby("model").agg(
        within=("within", "mean"), cross=("cross", "mean"),
        penalty=("penalty", "mean"), sd=("penalty", "std"),
        k=("penalty", "size"), content=("content", "mean"),
        stain=("stain", "mean"))
    g["ci"] = stats.t.ppf(0.975, g["k"] - 1) * g["sd"] / np.sqrt(g["k"])
    g["sig"] = g["penalty"] - g["ci"] > 0
    return g.sort_values("penalty")


# ------------------------------------------------------------------ slope ---
def slope(g, out):
    """Each encoder is a line from its within-stain to its cross-stain score."""
    fig, ax = plt.subplots(figsize=(7.5, 8.5))
    for m, r in g.iterrows():
        c = FAM_COLOR[fam_of(m)]
        ax.plot([0, 1], [r.within * 100, r.cross * 100], color=c, lw=2.4,
                marker="o", ms=9, alpha=0.9, zorder=2)
        ax.annotate(m_label(m), (0, r.within * 100), xytext=(-8, 0),
                    textcoords="offset points", ha="right", va="center",
                    fontsize=FS_ANNOT, fontweight="bold", color=c)
        ax.annotate(f"{r.penalty*100:.1f}", (1, r.cross * 100), xytext=(8, 0),
                    textcoords="offset points", ha="left", va="center",
                    fontsize=FS_ANNOT, fontweight="bold", color=c)

    ax.set_xlim(-0.55, 1.4)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Within stain", "Cross stain"],
                       fontsize=FS_LABEL, fontweight="bold")
    ax.set_ylabel("Diagnostic accuracy (%)", fontsize=FS_LABEL)
    ax.set_title("Effect of changing the stain", fontsize=FS_TITLE)
    _bold(ax)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(handles=[Line2D([], [], color=FAM_COLOR[f], lw=3, label=f)
                       for f in FAM_ORDER],
              fontsize=FS_LEGEND, loc="lower left", framealpha=0.9)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    print(f"-> {out}")


# ---------------------------------------------------------------- scatter ---
def scatter_penalty(g, out):
    """Penalty against the encoder's own accuracy, with the trend line."""
    x, y = g.content * 100, g.penalty * 100
    fig, ax = plt.subplots(figsize=(8.5, 6.4))

    for f in FAM_ORDER:
        s = g[[fam_of(m) == f for m in g.index]]
        if s.empty:
            continue
        ax.errorbar(s.content * 100, s.penalty * 100, yerr=s.ci * 100,
                    fmt="o", ms=11, color=FAM_COLOR[f], label=f,
                    elinewidth=1.1, capsize=3, ecolor="0.5", zorder=3)
    for m, r in g.iterrows():
        ax.annotate(m_label(m), (r.content * 100, r.penalty * 100),
                    xytext=(0, 11), textcoords="offset points", ha="center",
                    fontsize=FS_ANNOT - 2, fontweight="bold", color="0.25")

    b, a0, r, p, _ = stats.linregress(x, y)
    xs = np.linspace(x.min() - 1, x.max() + 1, 50)
    ax.plot(xs, a0 + b * xs, "k--", lw=1.6, zorder=1,
            label=f"fit ($r={r:.2f}$, $p={p:.3f}$)")
    ax.axhline(0, color="0.4", lw=1.1)

    ax.set_xlabel("Within-stain diagnostic accuracy (%)", fontsize=FS_LABEL)
    ax.set_ylabel("Cross-stain penalty (pp)", fontsize=FS_LABEL)
    ax.set_title("Weaker encoders lose more when the stain changes",
                 fontsize=FS_TITLE)
    _bold(ax); ax.grid(alpha=0.3)
    ax.legend(fontsize=FS_LEGEND, loc="upper right", framealpha=0.9)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    print(f"-> {out}")


# ---------------------------------------------------------------- grouped ---
def grouped_bars(g, out):
    y = np.arange(len(g))
    h = 0.38
    fig, ax = plt.subplots(figsize=(8.5, 0.52 * len(g) + 2.0))
    ax.barh(y + h / 2, g.within * 100, height=h, color=C_WITHIN,
            label="within stain", zorder=2)
    ax.barh(y - h / 2, g.cross * 100, height=h, color=C_CROSS,
            label="cross stain", zorder=2)
    for i, (m, r) in enumerate(g.iterrows()):
        ax.annotate(f"$-${r.penalty*100:.1f}", (max(r.within, r.cross) * 100, i),
                    xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=FS_ANNOT, fontweight="bold", color="0.25")
    ax.set_yticks(y)
    ax.set_yticklabels([m_label(m) for m in g.index], fontsize=FS_TICK,
                       fontweight="bold")
    ax.set_xlim(0, max(g.within.max(), g.cross.max()) * 100 * 1.18)
    ax.set_xlabel("Diagnostic accuracy (%)", fontsize=FS_LABEL)
    ax.set_title("Diagnostic accuracy within vs. across stain", fontsize=FS_TITLE)
    _bold(ax); ax.grid(axis="x", alpha=0.3)
    ax.legend(fontsize=FS_LEGEND, loc="lower right", framealpha=0.9)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    print(f"-> {out}")


# -------------------------------------------------------------- stain v c ---
def stain_vs_content(g, out, adjust=True):
    """Stain decodability against diagnostic accuracy.

    The encoders occupy a small corner of the full square, so drawing the
    complete y=x diagonal wastes most of the canvas and forces the labels into
    a crowded cluster. We zoom to the data instead and mark the equal-difficulty
    reference with the gap annotation, which carries the same point: every
    encoder reads the stain far more easily than the diagnosis.
    """
    fig, ax = plt.subplots(figsize=(10.0, 7.0))

    x, y = g.content * 100, g.stain * 100
    padx = (x.max() - x.min()) * 0.10
    pady = (y.max() - y.min()) * 0.22

    for f in FAM_ORDER:
        s_ = g[[fam_of(m) == f for m in g.index]]
        if s_.empty:
            continue
        ax.scatter(s_.content * 100, s_.stain * 100, s=190,
                   color=FAM_COLOR[f], label=f, zorder=4,
                   edgecolors="white", linewidths=1.6)

    # seed each label just above its marker; adjust_text then separates them
    # without pulling any back on top of a point
    dy = (y.max() - y.min()) * 0.045
    texts = [ax.text(r.content * 100, r.stain * 100 + dy, m_label(m),
                     fontsize=FS_ANNOT, fontweight="bold",
                     color=FAM_COLOR[fam_of(m)], ha="center", va="bottom",
                     zorder=5)
             for m, r in g.iterrows()]

    ax.set_xlim(x.min() - padx, x.max() + padx)
    ax.set_ylim(y.min() - pady, y.max() + pady)

    if adjust:
        try:
            from adjustText import adjust_text
            adjust_text(texts, ax=ax,
                        # x/y give the markers as obstacles, so a label is
                        # never pushed back on top of a point
                        x=x.values, y=y.values,
                        only_move={"text": "y+", "static": "y+",
                                   "explode": "y+", "pull": "y+"},
                        expand=(1.10, 1.45),
                        force_text=(0.20, 0.45), force_static=(0.25, 0.55),
                        force_explode=(0.10, 0.35),
                        arrowprops=dict(arrowstyle="-", color="0.5", lw=0.9),
                        min_arrow_len=8)
        except Exception as e:
            print(f"    adjustText unavailable ({e}); labels may overlap")

    # equal-difficulty reference, stated rather than drawn: the diagonal lies
    # far below the data and would occupy the whole canvas
    gap = (g.stain - g.content) * 100
    ax.text(0.02, 0.03,
            f"Every encoder reads the stain more easily than the diagnosis\n"
            f"(gap {gap.min():.0f}--{gap.max():.0f} pp; equal difficulty would "
            f"put a point on $y=x$, far below this view)",
            transform=ax.transAxes, fontsize=FS_LEGEND, fontweight="bold",
            color="0.3", va="bottom", ha="left")

    ax.set_xlabel("Diagnostic accuracy, benign vs. malignant (%)",
                  fontsize=FS_LABEL)
    ax.set_ylabel("Stain accuracy, MGG vs. PAP (%)", fontsize=FS_LABEL)
    ax.set_title("The stain is easier to read than the diagnosis",
                 fontsize=FS_TITLE)
    _bold(ax); ax.grid(alpha=0.3)
    ax.legend(fontsize=FS_LEGEND, loc="lower right", framealpha=0.95)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    print(f"-> {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="stain_probe.csv")
    p.add_argument("--out_dir", default="figures")
    p.add_argument("--style", default="all",
                   choices=["all", "slope", "scatter", "grouped", "stainvcon"])
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    g = prepare(a.csv)

    if a.style in ("all", "slope"):
        slope(g, os.path.join(a.out_dir, "stain_slope.png"))
    if a.style in ("all", "scatter"):
        scatter_penalty(g, os.path.join(a.out_dir, "stain_scatter.png"))
    if a.style in ("all", "grouped"):
        grouped_bars(g, os.path.join(a.out_dir, "stain_grouped.png"))
    if a.style in ("all", "stainvcon"):
        stain_vs_content(g, os.path.join(a.out_dir, "stain_vs_content.png"))