"""
Visualise stain_probe.csv.

    python plot_stain.py --csv stain_probe.csv --out_dir figures

Two panels:
  left  -- content vs stain accuracy per encoder. Points above the diagonal
           mean the stain is easier to read off the features than the diagnosis.
  right -- within-stain vs cross-stain content accuracy. The drop is what a
           probe actually loses when moved from one stain to the other.
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(csv, out_dir):
    df = pd.read_csv(csv)
    g = df.groupby("model").mean(numeric_only=True)
    e = df.groupby("model").std(numeric_only=True)          # spread over folds

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 5))

    # ---- panel 1: content vs stain
    ax1.errorbar(g["content"], g["stain"],
                 xerr=e["content"], yerr=e["stain"],
                 fmt="o", ms=6, capsize=2, lw=0.8)
    for m in g.index:
        ax1.annotate(m, (g.loc[m, "content"], g.loc[m, "stain"]), fontsize=7,
                     xytext=(4, 4), textcoords="offset points")
    ax1.plot([0.4, 1.02], [0.4, 1.02], "k--", lw=0.8, alpha=0.5)
    ax1.axhline(0.5, color="grey", lw=0.6, ls=":")
    ax1.axvline(0.5, color="grey", lw=0.6, ls=":")
    ax1.set_xlabel("Content Accuracy (benign vs malignant)")
    ax1.set_ylabel("Stain Accuracy (MGG vs PAP)")
    ax1.set_title("Is the stain easier to read than the diagnosis?", fontsize=10)
    ax1.grid(alpha=0.3)

    # ---- panel 2: within vs cross stain
    within = g[["within_MGG", "within_PAP"]].mean(axis=1)
    cross = g[["MGG2PAP", "PAP2MGG"]].mean(axis=1)

    ax2.scatter(within, cross, s=40)
    for m in g.index:
        ax2.annotate(m, (within[m], cross[m]), fontsize=7,
                     xytext=(4, 4), textcoords="offset points")
    lo = float(np.nanmin([within.min(), cross.min()])) - 0.05
    hi = float(np.nanmax([within.max(), cross.max()])) + 0.05
    ax2.plot([lo, hi], [lo, hi], "k--", lw=0.8, alpha=0.5,
             label="no cross-stain penalty")
    ax2.axhline(0.5, color="grey", lw=0.6, ls=":")
    ax2.set_xlabel("within-stain content accuracy")
    ax2.set_ylabel("cross-stain content accuracy")
    ax2.set_title("What is lost when the probe changes stain?", fontsize=10)
    ax2.legend(fontsize=8)
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    out = os.path.join(out_dir, "stain_probe.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"-> {out}")

    # ---- ranked bar of the cross-stain penalty
    pen = (within - cross).sort_values()
    fig, ax = plt.subplots(figsize=(6, 0.35 * len(pen) + 1.5))
    ax.barh(range(len(pen)), pen.values)
    ax.set_yticks(range(len(pen)), pen.index, fontsize=8)
    ax.axvline(0, color="k", lw=0.8)
    ax.set_xlabel("accuracy lost when trained on one stain, tested on the other")
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    out = os.path.join(out_dir, "stain_penalty.png")
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"-> {out}")

    print("\nmean over folds:")
    show = pd.DataFrame({"content": g["content"], "stain": g["stain"],
                         "within": within, "cross": cross,
                         "penalty": within - cross})
    print((show * 100).round(1).sort_values("penalty").to_string())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="stain_probe.csv")
    p.add_argument("--out_dir", default="figures")
    a = p.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    plot(a.csv, a.out_dir)