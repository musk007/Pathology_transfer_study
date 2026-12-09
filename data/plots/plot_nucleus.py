"""
Figures for the per-class recall analysis (Finding 6), from nuc_crop_analysis.py outputs.

    python plot_nucleus.py --per_model perclass_per_model.csv \
        --recall perclass_recall.csv --out_dir figures

Delta and its bootstrap CI are recomputed from the per-model table:

    delta = [cell - histo] on immune  -  [cell - histo] on tissue-only

Cell family = DinoBloom, RedDino (CellViT is excluded: trained on PanNuke).
Histo family = the seven histopathology FMs. All other encoders are shown for
context (family colours as in the other figures) but do not enter delta.

Outputs
    perclass_delta.png     per encoder, immune minus tissue-only recall, with
                           cell / histo family means and delta [CI] in the title
    perclass_heatmap.png   recall per class per encoder, immune classes first
    perclass_scatter.png   immune vs tissue-only recall, with the y=x line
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

# same sizes as plot_diagnostics.py / plot_scale.py
FS_TICK, FS_LABEL, FS_TITLE, FS_LEGEND, FS_ANNOT = 20, 22, 24, 19, 19
plt.rcParams.update({"font.weight": "bold", "axes.labelweight": "bold",
                     "axes.titleweight": "bold", "axes.linewidth": 1.4,
                     "xtick.major.width": 1.4, "ytick.major.width": 1.4})

MATERIAL = 0.05
CELL_ENCODERS = {"dinobloom", "reddino"}                 # CellViT excluded (PanNuke)
TISSUE_FMS = {"uni", "virchow", "gigapath", "optimus", "phikon", "conch", "keep"}

# family palette shared with the other figures
FAMILY = {
    "dinov2": "Natural", "siglip2": "Natural",
    "biomedclip": "Medical", "medgemma": "Medical",
    "uni": "Histo", "virchow": "Histo", "gigapath": "Histo", "optimus": "Histo",
    "phikon": "Histo", "conch": "Histo", "keep": "Histo",
    "dinobloom": "Cell", "reddino": "Cell", "cellvit": "Cell",
    "unicas": "Cytology", "cytofm": "Cytology", "crown": "Cytology",
}
FAM_ORDER = ["Natural", "Medical", "Histo", "Cell", "Cytology"]
FAM_COLOR = {"Natural": "#7f7f7f", "Medical": "#8c564b", "Histo": "#724db2",
             "Cell": "#346fb2", "Cytology": "#2c966c"}
MODEL_LABEL = {
    "dinov2": "DINOv2", "siglip2": "SigLIP2", "biomedclip": "BiomedCLIP",
    "medgemma": "MedGemma 1.5", "uni": "UNI2-h", "virchow": "Virchow2",
    "gigapath": "Prov-GigaPath", "optimus": "H-Optimus-1", "phikon": "Phikon-v2",
    "conch": "CONCH", "keep": "KEEP", "dinobloom": "DinoBloom", "reddino": "RedDino",
    "cellvit": "CellViT$^{\\dagger}$", "unicas": "UniCAS", "cytofm": "CytoFM",
    "crown": "CROWN",
}
DS_LABEL = {"nucls": "NuCLS", "pannuke": "PanNuke"}
CELL_MARKER = {"dinobloom": "D", "reddino": "^"}
CLASS_LABEL = {
    "lymphocyte": "Lymphocyte", "plasma_cell": "Plasma cell",
    "macrophage": "Macrophage", "neutrophil": "Neutrophil",
    "eosinophil": "Eosinophil", "inflammatory": "Inflammatory",
    "tumor": "Tumor", "fibroblast": "Fibroblast",
    "vascular_endothelium": "Vasc. endoth.", "myoepithelium": "Myoepithelium",
    "ductal_epithelium": "Ductal epith.", "mitotic_figure": "Mitotic figure",
    "apoptotic_body": "Apoptotic body", "neoplastic": "Neoplastic",
    "connective": "Connective", "epithelial": "Epithelial", "dead": "Dead",
}


def key(m):
    return str(m).lower()


def m_label(m):
    return MODEL_LABEL.get(key(m), m)


def c_label(c):
    return CLASS_LABEL.get(str(c), str(c).replace("_", " "))


def color(m):
    return FAM_COLOR[FAMILY.get(key(m), "Natural")]


def group(m):
    """Role in the delta statistic."""
    k = key(m)
    return "cell" if k in CELL_ENCODERS else "histo" if k in TISSUE_FMS else "other"


def _bold(ax):
    ax.tick_params(labelsize=FS_TICK)
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set_fontweight("bold")


def fam_legend(models, extra=()):
    fams = [f for f in FAM_ORDER if f in {FAMILY.get(key(m)) for m in models}]
    return [Line2D([], [], marker="s", ls="", ms=13, color=FAM_COLOR[f], label=f)
            for f in fams] + list(extra)


# ------------------------------------------------------------------ stats ---
def delta_ci(pm_ds, n_boot=5000, seed=0):
    """Difference of differences, with a bootstrap over encoders per family."""
    cell = pm_ds[pm_ds.group == "cell"]
    histo = pm_ds[pm_ds.group == "histo"]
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
    n = pm.groupby("dataset").size().max()
    fig, axes = plt.subplots(1, len(dss), figsize=(8.5 * len(dss), 0.55 * n + 3.2))
    axes = np.atleast_1d(axes)

    for ax, ds in zip(axes, dss):
        s = pm[pm.dataset == ds].sort_values("immune_minus_tissue")
        y = np.arange(len(s))
        bars = ax.barh(y, s.immune_minus_tissue, color=[color(m) for m in s.model], zorder=2)
        for b, g in zip(bars, s.group):              # fade encoders that do not enter delta
            if g == "other":
                b.set_alpha(0.4)
        ax.axvline(0, color="k", lw=1.4, zorder=3)
        for g, fam in (("cell", "Cell"), ("histo", "Histo")):
            v = s[s.group == g].immune_minus_tissue.mean()
            if np.isfinite(v):
                ax.axvline(v, color=FAM_COLOR[fam], ls="--", lw=2.6, zorder=4)
        ax.set_yticks(y)
        ax.set_yticklabels([m_label(m) for m in s.model])
        _bold(ax)
        for t, m in zip(ax.get_yticklabels(), s.model):
            t.set_color(color(m))
        ax.grid(axis="x", alpha=0.3)
        ax.set_xlabel("Recall, immune $-$ tissue-only", fontsize=FS_LABEL)
        r = summ[summ.dataset == ds]
        ttl = DS_LABEL.get(ds, ds)
        if len(r):
            ttl += (f"\n$\\Delta$ = {r.delta.iloc[0]:+.3f} "
                    f"[{r.ci_lo.iloc[0]:+.3f}, {r.ci_hi.iloc[0]:+.3f}]")
        ax.set_title(ttl, fontsize=FS_TITLE, loc="left")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)

    extra = [Line2D([], [], ls="--", color=FAM_COLOR["Cell"], lw=2.6, label="Cell mean"),
             Line2D([], [], ls="--", color=FAM_COLOR["Histo"], lw=2.6, label="Histo mean")]
    fig.legend(handles=fam_legend(pm.model, extra), loc="upper center", ncol=7,
               fontsize=FS_LEGEND, frameon=False, bbox_to_anchor=(0.5, 1.07),
               handletextpad=0.3, columnspacing=1.0)
    fig.text(0.5, -0.02, "Faded bars: not part of $\\Delta$.   "
             "$^{\\dagger}$CellViT excluded (trained on PanNuke).",
             ha="center", fontsize=FS_LEGEND - 2, color="0.35")
    fig.tight_layout(); fig.savefig(out, dpi=200, bbox_inches="tight")
    fig.savefig(out.rsplit(".", 1)[0] + ".pdf", bbox_inches="tight")
    plt.close(fig); print(f"-> {out}")


def plot_heatmap(rec, out):
    dss = [d for d in ["nucls", "pannuke"] if d in set(rec.dataset)]
    ncls = max(rec[rec.dataset == d]["class"].nunique() for d in dss)
    n = rec.model.nunique()
    fig, axes = plt.subplots(1, len(dss), figsize=(2.2 * ncls * len(dss) + 6, 0.6 * n + 3.5),
                             gridspec_kw={"wspace": 0.45})
    axes = np.atleast_1d(axes)

    for ax, ds in zip(axes, dss):
        s = rec[rec.dataset == ds]
        imm = sorted(s[s.group == "immune"]["class"].unique())
        tis = sorted(s[s.group == "tissue_only"]["class"].unique())
        cols = imm + tis
        piv = s.pivot_table(index="model", columns="class", values="recall")
        order = sorted(piv.index, key=lambda m: (
            FAM_ORDER.index(FAMILY.get(key(m), "Natural")), key(m)))
        piv = piv.reindex(index=order, columns=cols)
        vals = piv.values * 100

        im = ax.imshow(vals, cmap="YlGnBu", aspect="auto", vmin=0, vmax=100)
        ax.axvline(len(imm) - 0.5, color="#d14751", lw=3.5)
        fams = [FAMILY.get(key(m)) for m in order]
        for i in range(1, len(fams)):
            if fams[i] != fams[i - 1]:
                ax.axhline(i - 0.5, color="w", lw=2.5)

        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([c_label(c) for c in cols], rotation=40, ha="right")
        ax.set_yticks(range(len(order)))
        ax.set_yticklabels([m_label(m) for m in order])
        _bold(ax)
        for t, m in zip(ax.get_yticklabels(), order):
            t.set_color(color(m))
        for i in range(vals.shape[0]):
            for j in range(vals.shape[1]):
                if np.isfinite(vals[i, j]):
                    ax.text(j, i, f"{vals[i, j]:.0f}", ha="center", va="center",
                            fontsize=FS_ANNOT - 3, fontweight="bold",
                            color="w" if vals[i, j] > 55 else "k")
        ax.set_title(f"{DS_LABEL.get(ds, ds)}: immune | tissue-only",
                     fontsize=FS_TITLE, loc="left")
    cb = fig.colorbar(im, ax=axes, shrink=0.8, pad=0.02)
    cb.set_label("Recall (%)", fontsize=FS_LABEL)
    cb.ax.tick_params(labelsize=FS_TICK - 2)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    fig.savefig(out.rsplit(".", 1)[0] + ".pdf", bbox_inches="tight")
    plt.close(fig); print(f"-> {out}")


def plot_scatter(pm, out):
    dss = [d for d in ["nucls", "pannuke"] if d in set(pm.dataset)]
    fig, axes = plt.subplots(1, len(dss), figsize=(8.5 * len(dss), 8.0))
    axes = np.atleast_1d(axes)
    for ax, ds in zip(axes, dss):
        s = pm[pm.dataset == ds]
        lo = min(s.immune.min(), s.tissue_only.min()) * 100 - 3
        hi = max(s.immune.max(), s.tissue_only.max()) * 100 + 3
        ax.plot([lo, hi], [lo, hi], "k--", lw=1.5, alpha=0.6)
        for _, r in s.iterrows():
            mk = CELL_MARKER.get(key(r.model), "o")      # cell encoders get their own marker
            ax.scatter(r.tissue_only * 100, r.immune * 100, s=330 if mk != "o" else 260,
                       marker=mk, color=color(r.model),
                       alpha=1.0 if r.group != "other" else 0.4,
                       edgecolors="k" if mk != "o" else "white",
                       linewidths=1.6 if mk != "o" else 1.4, zorder=4 if mk != "o" else 3)
        ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
        ax.set_xlabel("Recall, tissue-only classes (%)", fontsize=FS_LABEL)
        ax.set_ylabel("Recall, immune classes (%)", fontsize=FS_LABEL)
        ax.set_title(DS_LABEL.get(ds, ds), fontsize=FS_TITLE, loc="left")
        _bold(ax); ax.grid(alpha=0.3)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    extra = [Line2D([], [], marker=CELL_MARKER[k], ls="", ms=14, color=FAM_COLOR["Cell"],
                    mec="k", label=MODEL_LABEL[k]) for k in ("dinobloom", "reddino")]
    extra.append(Line2D([], [], ls="--", color="k", label="equal recall"))
    fig.legend(handles=fam_legend(pm.model, extra),
               loc="upper center", ncol=8, fontsize=FS_LEGEND, frameon=False,
               bbox_to_anchor=(0.5, 1.06), handletextpad=0.3, columnspacing=1.0)
    fig.tight_layout(); fig.savefig(out, dpi=200, bbox_inches="tight")
    fig.savefig(out.rsplit(".", 1)[0] + ".pdf", bbox_inches="tight")
    plt.close(fig); print(f"-> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_model", required=True)
    ap.add_argument("--recall", default=None)
    ap.add_argument("--summary", default=None,
                    help="perclass_summary.csv from nuc_crop_analysis.py; if given, its "
                         "delta and CI are shown in the titles so figure and text match")
    ap.add_argument("--out_dir", default="figures")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    pm = pd.read_csv(a.per_model).drop_duplicates(["dataset", "model"])
    pm["group"] = pm.model.map(group)            # recompute, don't trust the file

    summ = pd.DataFrame([r for r in
                         (delta_ci(pm[pm.dataset == ds], seed=a.seed)
                          for ds in sorted(set(pm.dataset))) if r])
    summ.to_csv(os.path.join(a.out_dir, "perclass_summary_recomputed.csv"), index=False)

    shown = pd.read_csv(a.summary) if a.summary else summ
    plot_delta(pm, shown, os.path.join(a.out_dir, "perclass_delta.png"))
    plot_scatter(pm, os.path.join(a.out_dir, "perclass_scatter.png"))
    if a.recall:
        rec = pd.read_csv(a.recall).drop_duplicates(["dataset", "model", "class"])
        plot_heatmap(rec, os.path.join(a.out_dir, "perclass_heatmap.png"))

    print("\nencoders per group:")
    print(pm.groupby(["dataset", "group"]).size().to_string())
    print("\nrecomputed summary:")
    print(summ[["dataset", "n_cell", "n_histo", "gap_immune", "gap_tissue",
                "delta", "ci_lo", "ci_hi", "material"]].round(3).to_string(index=False))

    print("\nleave-one-encoder-out sensitivity of delta:")
    for ds in sorted(set(pm.dataset)):
        s = pm[pm.dataset == ds]
        base = delta_ci(s, seed=a.seed)["delta"]
        print(f"  {DS_LABEL.get(ds, ds):9s} all {base:+.3f}")
        for m in s[s.group.isin(["cell", "histo"])].model:
            r = delta_ci(s[s.model != m], seed=a.seed)
            if r:
                print(f"    without {m:14s} {r['delta']:+.3f}  ({r['delta'] - base:+.3f})")