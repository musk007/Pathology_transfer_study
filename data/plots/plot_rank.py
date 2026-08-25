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
 

# ------------------------------------------------------------------ style ---
# bump every size here to rescale the whole figure set at once
FS_TICK = 17        # dataset / model tick labels
FS_CELL = 12        # numbers inside the heatmap cells
FS_TITLE = 16       # figure title
FS_LABEL = 14       # axis and colorbar labels
FS_LEGEND = 12       # legend entries
FS_ANNOT = 12        # scatter point annotations

N_LABEL = 5         # how many outliers to annotate on the scatter

# ------------------------------------------------------------ display names --
# keys are matched case-insensitively; anything absent falls back to the raw
# name and is reported at startup
DISPLAY = {
    "acevedo": "Acevedo",
    "breakhis": "BreakHis",
    "fnac": "FNAC",
    "fnac_paired_mgg": "FNAC-MGG",
    "fnac_paired_pap": "FNAC-PAP",
    "fnac_patient": "FNAC-Patient",
    "helmholtz_cell": "AML-MLL",
    "helmholtz_patient": "AML-MLL-Patient",
    "kather5k": "Kather-5K",
    "lld_cell": "LLD",
    "lld_tile": "LLD-Tile",
    "lld_patient": "LLD-Patient",
    "matek": "AML-LMU",
    "nucls": "NuCLS",
    "pannuke": "PanNuke",
    "patchcamelyon": "PatchCamelyon",
    "tcga-til": "TCGA-TIL",
    "wbc_attr": "WBCAttr",
}
 
 
def display_of(ds):
    return DISPLAY.get(str(ds).lower(), ds)
 
 
# --------------------------------------------------------- model display ----
MODEL_DISPLAY = {
    "biomedclip": "BiomedCLIP",
    "cellvit": "CellViT",
    "conch": "CONCH",
    "dinobloom": "DinoBloom",
    "dinov2": "DINOv2",
    "gigapath": "ProvGigaPath",
    "keep": "KEEP",
    "medgemma": "MedGemma 1.5",
    "optimus": "H-Optimus-1",
    "phikon": "Phikon",
    "reddino": "RedDino",
    "siglip2": "SigLIP2",
    "uni": "UNI2",
    "unicas": "UniCAS",
    "virchow": "Virchow2",
}
 
 
def model_display_of(mdl):
    return MODEL_DISPLAY.get(str(mdl).lower(), mdl)
 
 
def warn_undisplayed(datasets, models=()):
    missing = sorted(d for d in datasets if str(d).lower() not in DISPLAY)
    if missing:
        print("NOTE: no display name, using raw label: " + ", ".join(missing))
    missing_m = sorted(m for m in models
                       if str(m).lower() not in MODEL_DISPLAY)
    if missing_m:
        print("NOTE: no model display name, using raw label: "
              + ", ".join(missing_m))
 
plt.rcParams.update({
    "font.weight": "bold",
    "axes.labelweight": "bold",
    "axes.titleweight": "bold",
    "axes.linewidth": 1.2,
    "xtick.major.width": 1.2,
    "ytick.major.width": 1.2,
})
 
 
def heatmap(df, out):
    piv = df.pivot_table(index="model", columns="dataset", values="eff_frac")
 
    fig, ax = plt.subplots(figsize=(1.5 + 0.72 * piv.shape[1],
                                    1.5 + 0.46 * piv.shape[0]))
    im = ax.imshow(piv.values * 100, cmap="cividis", aspect="auto")
 
    ax.set_xticks(range(piv.shape[1]))
    ax.set_xticklabels([display_of(c) for c in piv.columns], rotation=45,
                       ha="right", fontsize=FS_TICK, fontweight="bold")
    ax.set_yticks(range(piv.shape[0]))
    ax.set_yticklabels([model_display_of(m) for m in piv.index],
                       fontsize=FS_TICK, fontweight="bold")
 
    for i in range(piv.shape[0]):
        for j in range(piv.shape[1]):
            v = piv.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v*100:.0f}", ha="center", va="center",
                        fontsize=FS_CELL, fontweight="bold",
                        color="w" if v * 100 < 40 else "k")
 
    cb = fig.colorbar(im, ax=ax, shrink=0.7)
    cb.set_label("Effective Rank / Achievable Rank (%)", fontsize=FS_LABEL,
                 fontweight="bold")
    cb.ax.tick_params(labelsize=FS_TICK - 1)
    for t in cb.ax.get_yticklabels():
        t.set_fontweight("bold")
 
    ax.set_title("Fraction of the feature space actually used",
                 fontsize=FS_TITLE, fontweight="bold")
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
 
    fig, ax = plt.subplots(figsize=(10.5, 6.5))
    for d, c in zip(datasets, cmap):
        s = m[m["dataset"] == d]
        ax.scatter(s["eff_frac"] * 100, s["balanced_acc"], s=44,
                   color=c, label=display_of(d), alpha=0.8)
 
    # --- outliers: low rank AND low accuracy -------------------------------
    # label only the N most extreme; stack them at fixed positions with leader
    # lines so they cannot print on top of each other
    m = m.copy()
    m["score"] = (m["eff_frac"].rank(pct=True)
                  + m["balanced_acc"].rank(pct=True))
    # cand = m[(m["eff_frac"] <= m["eff_frac"].quantile(0.15))
    #          & (m["balanced_acc"] <= m["balanced_acc"].quantile(0.15))]
    # cand = cand.sort_values("score")
 
    # for k, (_, r) in enumerate(cand.head(N_LABEL).iterrows()):
    #     ax.annotate(f"{model_display_of(r['model'])}/"
    #                 f"{display_of(r['dataset'])}",
    #                 xy=(r["eff_frac"] * 100, r["balanced_acc"]),
    #                 xytext=(0.58, 0.30 - 0.055 * k),
    #                 textcoords="axes fraction",
    #                 fontsize=FS_ANNOT, fontweight="bold",
    #                 ha="left", va="center",
    #                 arrowprops=dict(arrowstyle="-", lw=0.8, color="0.45",
    #                                 shrinkA=2, shrinkB=4))
 
    # if len(cand) > N_LABEL:
    #     print(f"\n{len(cand)} joint low-rank/low-accuracy points "
    #           f"({N_LABEL} labelled on the figure):")
    #     out_tbl = cand.assign(dataset=cand["dataset"].map(display_of),
    #                           model=cand["model"].map(model_display_of))
    #     print(out_tbl[["model", "dataset", "eff_frac", "balanced_acc"]]
    #           .to_string(index=False))
 
    ax.set_xlabel("Effective Rank / Dim (%)", fontsize=FS_LABEL,
                  fontweight="bold")
    ax.set_ylabel("Balanced Accuracy", fontsize=FS_LABEL, fontweight="bold")
    ax.tick_params(labelsize=FS_TICK - 1)
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set_fontweight("bold")
 
    leg = ax.legend(fontsize=FS_LEGEND, ncol=1, loc="upper left",
                    bbox_to_anchor=(1.01, 1.0), frameon=False)
    for t in leg.get_texts():
        t.set_fontweight("bold")
 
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
    warn_undisplayed(rank["dataset"].unique(), rank["model"].unique())
 
    heatmap(rank, os.path.join(a.out_dir, "rank_heatmap.png"))
    if a.results:
        rank_vs_acc(rank, pd.read_csv(a.results),
                    os.path.join(a.out_dir, "rank_vs_acc.png"))
 
    print("\nlowest effective rank per dataset:")
    summary = rank.loc[rank.groupby("dataset")["eff_frac"].idxmin(),
                       ["dataset", "model", "eff_frac", "dim"]]
    summary["dataset"] = summary["dataset"].map(display_of)
    summary["model"] = summary["model"].map(model_display_of)
    print(summary.to_string(index=False))