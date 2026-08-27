"""
Figures for the per-class recall analysis, from the combined per-model file.

    python plot_perclass_all.py --per_model perclass_per_model.csv \
        --recall perclass_recall.csv --out_dir figures

Delta and its bootstrap CI are RECOMPUTED here from the per-model table, not
read from perclass_summary.csv: that file is written per run, so a summary from
a partial run would disagree with the combined data.

    delta = [cell - histo] on immune  -  [cell - histo] on tissue-only

Outputs
    perclass_delta.png     per encoder, immune minus tissue-only recall, with
                           family means and delta with its CI in the title.
    perclass_heatmap.png   recall per class per encoder, immune classes first.
    perclass_scatter.png   immune vs tissue-only recall, with the y=x line.
    perclass_summary_recomputed.csv
"""

import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

FS_TICK, FS_LABEL, FS_TITLE, FS_LEGEND, FS_ANNOT = 14, 15, 16, 11, 11
plt.rcParams.update({"font.weight": "bold", "axes.labelweight": "bold",
                     "axes.titleweight": "bold", "axes.linewidth": 1.3,
                     "xtick.major.width": 1.3, "ytick.major.width": 1.3})

MATERIAL = 0.05
CELL_ENCODERS = {"dinobloom", "reddino", "cellvit"}
TISSUE_FMS = {"uni", "virchow", "gigapath", "optimus", "phikon", "conch", "keep"}

# soft, muted palette: sage-teal = cell-pretrained, dusty mauve =
# histopathology, muted apricot = everything else
FAM_COLOR = {"cell": "#6aada6", "histo": "#a98cbf", "other": "#e0a184"}
# saturated versions of the same hues, for text that has to read against the
# dark end of the heatmap colormap
FAM_COLOR_TEXT = {"cell": "#0d6e63", "histo": "#6b2fa0", "other": "#c4551f"}
FAM_LABEL = {"cell": "Cell-pretrained", "histo": "Histopathology",
             "other": "Other"}
DS_LABEL = {"nucls": "NuCLS", "pannuke": "PanNuke"}
MODEL_LABEL = {
    "biomedclip": "BiomedCLIP", "cellvit": "CellViT", "conch": "CONCH",
    "dinobloom": "DinoBloom", "dinov2": "DINOv2", "gigapath": "ProvGigaPath",
    "keep": "KEEP", "medgemma": "MedGemma 1.5", "optimus": "H-Optimus-1",
    "phikon": "Phikon", "reddino": "RedDino", "siglip2": "SigLIP2",
    "uni": "UNI2", "unicas": "UniCAS", "virchow": "Virchow2",
}
CLASS_LABEL = {
    "lymphocyte": "Lymphocyte", "plasma_cell": "Plasma cell",
    "macrophage": "Macrophage", "neutrophil": "Neutrophil",
    "eosinophil": "Eosinophil", "inflammatory": "Inflammatory",
    "tumor": "Tumour", "fibroblast": "Fibroblast",
    "vascular_endothelium": "Vascular endoth.", "myoepithelium": "Myoepithelium",
    "ductal_epithelium": "Ductal epith.", "mitotic_figure": "Mitotic figure",
    "apoptotic_body": "Apoptotic body", "neoplastic": "Neoplastic",
    "connective": "Connective", "epithelial": "Epithelial", "dead": "Dead",
}


def m_label(m):
    return MODEL_LABEL.get(str(m).lower(), m)


def c_label(c):
    return CLASS_LABEL.get(str(c), str(c).replace("_", " "))


def fam_of(m):
    m = str(m).lower()
    return "cell" if m in CELL_ENCODERS else "histo" if m in TISSUE_FMS else "other"


def _bold(ax):
    ax.tick_params(labelsize=FS_TICK)
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set_fontweight("bold")


# ------------------------------------------------------------------ stats ---
def delta_ci(pm_ds, n_boot=5000, seed=0):
    """Difference of differences, with a bootstrap over encoders per family."""
    cell = pm_ds[pm_ds.family == "cell"]
    histo = pm_ds[pm_ds.family == "histo"]
    if cell.empty or histo.empty:
        return None
    ci_, ct_ = cell.immune.values, cell.tissue_only.values
    hi_, ht_ = histo.immune.values, histo.tissue_only.values
    delta = (ci_.mean() - hi_.mean()) - (ct_.mean() - ht_.mean())

    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        a = rng.integers(0, len(ci_), len(ci_))      # paired within encoder
        c = rng.integers(0, len(hi_), len(hi_))
        boots[b] = ((ci_[a].mean() - hi_[c].mean())
                    - (ct_[a].mean() - ht_[c].mean()))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"dataset": pm_ds.dataset.iloc[0],
            "n_cell": len(ci_), "n_histo": len(hi_),
            "cell_immune": ci_.mean(), "histo_immune": hi_.mean(),
            "cell_tissue": ct_.mean(), "histo_tissue": ht_.mean(),
            "gap_immune": ci_.mean() - hi_.mean(),
            "gap_tissue": ct_.mean() - ht_.mean(),
            "delta": delta, "ci_lo": lo, "ci_hi": hi,
            "material": bool(abs(delta) >= MATERIAL and (lo > 0 or hi < 0))}


# ---------------------------------------------------------------- figures ---
def plot_delta(pm, summ, out):
    dss = [d for d in ["nucls", "pannuke"] if d in set(pm.dataset)]
    fig, axes = plt.subplots(1, len(dss),
                             figsize=(6.6 * len(dss) + 2.6,
                                      0.42 * pm.groupby("dataset").size().max()
                                      + 3.0))
    axes = np.atleast_1d(axes)

    for ax, ds in zip(axes, dss):
        s = pm[pm.dataset == ds].sort_values("immune_minus_tissue")
        y = np.arange(len(s))
        ax.barh(y, s.immune_minus_tissue,
                color=[FAM_COLOR[f] for f in s.family], zorder=2)
        ax.axvline(0, color="k", lw=1.2, zorder=3)
        for fam in ("cell", "histo"):
            v = s[s.family == fam].immune_minus_tissue.mean()
            if np.isfinite(v):
                ax.axvline(v, color=FAM_COLOR[fam], ls="--", lw=2.0,
                           alpha=0.9, zorder=1)
        ax.set_yticks(y)
        ax.set_yticklabels([m_label(m) for m in s.model], fontsize=FS_TICK,
                           fontweight="bold")
        for t, f in zip(ax.get_yticklabels(), s.family):
            t.set_color(FAM_COLOR[f])
        _bold(ax); ax.grid(axis="x", alpha=0.3)
        ax.set_xlabel("Recall on immune $-$ recall on tissue-only",
                      fontsize=FS_LABEL)
        r = summ[summ.dataset == ds]
        ax.set_title(
            f"{DS_LABEL.get(ds, ds)}\n$\\Delta$ = {r.delta.iloc[0]:+.3f} "
            f"[{r.ci_lo.iloc[0]:+.3f}, {r.ci_hi.iloc[0]:+.3f}]"
            if len(r) else DS_LABEL.get(ds, ds), fontsize=FS_TITLE)

    axes[-1].legend(handles=[
        Line2D([], [], marker="s", ls="", color=FAM_COLOR[f], label=FAM_LABEL[f])
        for f in ("cell", "histo", "other") if f in set(pm.family)]
        + [Line2D([], [], ls="--", color="0.4", lw=2, label="family mean")],
        fontsize=FS_LEGEND, loc="lower left", bbox_to_anchor=(0.6, 0.0),
        frameon=False)
    fig.tight_layout(); fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig); print(f"-> {out}")


def plot_heatmap(rec, out):
    dss = [d for d in ["nucls", "pannuke"] if d in set(rec.dataset)]
    heights = [0.40 * rec[rec.dataset == d].model.nunique() + 3.0 for d in dss]
    fig, axes = plt.subplots(
        len(dss), 1, figsize=(2.0 + 1.15 * rec["class"].nunique(), sum(heights)),
        gridspec_kw={"height_ratios": heights})
    axes = np.atleast_1d(axes)

    for ax, ds in zip(axes, dss):
        s = rec[rec.dataset == ds]
        imm = sorted(s[s.group == "immune"]["class"].unique())
        tis = sorted(s[s.group == "tissue_only"]["class"].unique())
        cols = imm + tis
        piv = s.pivot_table(index="model", columns="class", values="recall")
        order = sorted(piv.index, key=lambda m: (
            {"cell": 0, "histo": 1, "other": 2}[fam_of(m)], m))
        piv = piv.reindex(index=order, columns=cols)
        vals = piv.values * 100

        im = ax.imshow(vals, cmap="viridis", aspect="auto", vmin=0, vmax=100)
        ax.axvline(len(imm) - 0.5, color="w", lw=3)
        # rule between families
        fams = [fam_of(m) for m in order]
        for i in range(1, len(fams)):
            if fams[i] != fams[i - 1]:
                ax.axhline(i - 0.5, color="w", lw=2)

        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([c_label(c) for c in cols], rotation=40, ha="right",
                           fontsize=FS_TICK - 2, fontweight="bold")
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([m_label(m) for m in order], fontsize=FS_TICK - 1,
                           fontweight="bold")
        for t, m in zip(ax.get_yticklabels(), order):
            t.set_color(FAM_COLOR_TEXT[fam_of(m)])
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                if np.isfinite(vals[i, j]):
                    ax.text(j, i, f"{vals[i, j]:.0f}", ha="center", va="center",
                            fontsize=FS_ANNOT - 2, fontweight="bold",
                            color="w" if vals[i, j] < 55 else "k")
        ax.set_title(f"{DS_LABEL.get(ds, ds)}   "
                     f"(immune classes left of the white rule)",
                     fontsize=FS_TITLE)
        fig.colorbar(im, ax=ax, shrink=0.85, label="Recall (%)")

    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    print(f"-> {out}")


def plot_scatter(pm, out):
    dss = [d for d in ["nucls", "pannuke"] if d in set(pm.dataset)]
    fig, axes = plt.subplots(1, len(dss), figsize=(6.6 * len(dss), 6.2))
    axes = np.atleast_1d(axes)
    for ax, ds in zip(axes, dss):
        s = pm[pm.dataset == ds]
        lo = min(s.immune.min(), s.tissue_only.min()) * 100 - 4
        hi = max(s.immune.max(), s.tissue_only.max()) * 100 + 4
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.5, alpha=0.6, label="equal recall")
        for fam in ("cell", "histo", "other"):
            t = s[s.family == fam]
            if t.empty:
                continue
            ax.scatter(t.tissue_only * 100, t.immune * 100, s=170,
                       color=FAM_COLOR[fam], label=FAM_LABEL[fam], zorder=3,
                       edgecolors="white", linewidths=1.4)
        for _, r in s.iterrows():
            ax.annotate(m_label(r.model), (r.tissue_only * 100, r.immune * 100),
                        xytext=(0, 12), textcoords="offset points", ha="center",
                        fontsize=FS_ANNOT - 1, fontweight="bold",
                        color=FAM_COLOR[r.family])
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_xlabel("Recall, tissue-only classes (%)", fontsize=FS_LABEL)
        ax.set_ylabel("Recall, immune classes (%)", fontsize=FS_LABEL)
        ax.set_title(DS_LABEL.get(ds, ds), fontsize=FS_TITLE)
        _bold(ax); ax.grid(alpha=0.3)
        ax.legend(fontsize=FS_LEGEND, loc="lower right", framealpha=0.95)
    fig.tight_layout(); fig.savefig(out, dpi=150); plt.close(fig)
    print(f"-> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_model", required=True)
    ap.add_argument("--recall", default=None)
    ap.add_argument("--out_dir", default="figures")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    pm = pd.read_csv(a.per_model).drop_duplicates(["dataset", "model"])
    pm["family"] = pm.model.map(fam_of)          # recompute, don't trust the file

    summ = pd.DataFrame([r for r in
                         (delta_ci(pm[pm.dataset == ds], seed=a.seed)
                          for ds in sorted(set(pm.dataset))) if r])
    summ.to_csv(os.path.join(a.out_dir, "perclass_summary_recomputed.csv"),
                index=False)

    plot_delta(pm, summ, os.path.join(a.out_dir, "perclass_delta.png"))
    plot_scatter(pm, os.path.join(a.out_dir, "perclass_scatter.png"))
    if a.recall:
        rec = pd.read_csv(a.recall).drop_duplicates(["dataset", "model", "class"])
        plot_heatmap(rec, os.path.join(a.out_dir, "perclass_heatmap.png"))

    print("\nencoders per family:")
    print(pm.drop_duplicates(["dataset", "model"])
          .groupby(["dataset", "family"]).size().to_string())
    print("\nrecomputed summary:")
    print(summ[["dataset", "n_cell", "n_histo", "gap_immune", "gap_tissue",
                "delta", "ci_lo", "ci_hi", "material"]].round(3)
          .to_string(index=False))

    print("\nleave-one-encoder-out sensitivity of delta:")
    for ds in sorted(set(pm.dataset)):
        s = pm[pm.dataset == ds]
        base = delta_ci(s, seed=a.seed)["delta"]
        print(f"  {DS_LABEL.get(ds, ds):9s} all {base:+.3f}")
        for m in s[s.family.isin(["cell", "histo"])].model:
            r = delta_ci(s[s.model != m], seed=a.seed)
            if r:
                print(f"    without {m_label(m):14s} {r['delta']:+.3f}"
                      f"  ({r['delta'] - base:+.3f})")