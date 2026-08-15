"""
Visualise feature_rank.csv.

    python plot_rank.py --csv feature_rank.csv --out_dir figures

Two figures:
  rank_heatmap.png -- effective rank as a fraction of nominal dimension,
                      models x datasets. Read DOWN a column: a model far below
                      its peers on the same dataset is more likely broken than
                      merely weak.
  rank_vs_acc.png  -- effective rank against balanced accuracy (needs
                      --results). Collapsed features and poor accuracy
                      travelling together is the signature of an extraction bug.
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def heatmap(df, out):
    piv = df.pivot_table(index="model", columns="dataset", values="eff_frac")

    fig, ax = plt.subplots(figsize=(1 + 0.55 * piv.shape[1],
                                    1 + 0.35 * piv.shape[0]))
    im = ax.imshow(piv.values * 100, cmap="magma", aspect="auto")
    ax.set_xticks(range(piv.shape[1]), piv.columns, rotation=45, ha="right",
                  fontsize=8)
    ax.set_yticks(range(piv.shape[0]), piv.index, fontsize=8)

    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v*100:.0f}", ha="center", va="center",
                        fontsize=6, color="w" if v * 100 < 40 else "k")

    fig.colorbar(im, ax=ax, label="effective rank / dim (%)", shrink=0.7)
    ax.set_title("Fraction of the feature space actually used", fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"-> {out}")


def rank_vs_acc(rank, results, out):
    acc = (results.groupby(["model", "dataset"])["balanced_acc"]
           .mean().reset_index())
    m = rank.merge(acc, on=["model", "dataset"], how="inner")
    if m.empty:
        print("no overlap between rank and results; skipping scatter")
        return

    datasets = sorted(m["dataset"].unique())
    cmap = plt.get_cmap("tab20")(np.linspace(0, 1, max(len(datasets), 2)))

    fig, ax = plt.subplots(figsize=(7, 5.5))
    for d, c in zip(datasets, cmap):
        s = m[m["dataset"] == d]
        ax.scatter(s["eff_frac"] * 100, s["balanced_acc"], s=28,
                   color=c, label=d, alpha=0.8)

    # label only the clear outliers: low rank AND low accuracy
    thr_r = m["eff_frac"].quantile(0.15)
    thr_a = m["balanced_acc"].quantile(0.15)
    for _, r in m[(m["eff_frac"] <= thr_r) & (m["balanced_acc"] <= thr_a)].iterrows():
        ax.annotate(f"{r['model']}/{r['dataset']}",
                    (r["eff_frac"] * 100, r["balanced_acc"]), fontsize=6,
                    xytext=(4, 4), textcoords="offset points")

    ax.set_xlabel("effective rank / dim (%)")
    ax.set_ylabel("balanced accuracy")
    ax.legend(fontsize=6, ncol=2, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"-> {out}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--csv", default="feature_rank.csv")
    p.add_argument("--results", default=None,
                   help="probe all_results.csv, for the second figure")
    p.add_argument("--out_dir", default="figures")
    a = p.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    rank = pd.read_csv(a.csv)

    heatmap(rank, os.path.join(a.out_dir, "rank_heatmap.png"))
    if a.results:
        rank_vs_acc(rank, pd.read_csv(a.results),
                    os.path.join(a.out_dir, "rank_vs_acc.png"))

    print("\nlowest effective rank per dataset:")
    print(rank.loc[rank.groupby("dataset")["eff_frac"].idxmin(),
                   ["dataset", "model", "eff_frac", "dim"]].to_string(index=False))