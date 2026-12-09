# plot_prep.py
# Cross-preparation transfer on hematoxylin-only images (BreakHis <-> FNAC Pap).
#   python plot_prep.py prep_coral_h.csv --out prep_transfer.pdf
# Per encoder: B-Acc of a probe trained on the target (within, open circle),
# trained on the other preparation (raw, filled, 95% t-CI over folds),
# after mean alignment (x) and after CORAL (square). Bottom row: mean over
# encoders per fold. Dashed line: chance (0.5).
import argparse
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats

MODEL_DISPLAY = {
    "dinov2": "DINOv2", "siglip2": "SigLIP2",
    "biomedclip": "BiomedCLIP", "medgemma": "MedGemma 1.5",
    "uni": "UNI2-h", "virchow": "Virchow2", "gigapath": "Prov-GigaPath",
    "optimus": "H-Optimus-1", "phikon": "Phikon-v2", "conch": "CONCH", "keep": "KEEP",
    "dinobloom": "DinoBloom", "redDino": "RedDino", "cellvit": "CellViT",
    "unicas": "UniCAS", "cytofm": "CytoFM", "crown": "CROWN",
}
FAMILY = {
    "dinov2": "Natural", "siglip2": "Natural",
    "biomedclip": "Medical", "medgemma": "Medical",
    "uni": "Histo", "virchow": "Histo", "gigapath": "Histo", "optimus": "Histo",
    "phikon": "Histo", "conch": "Histo", "keep": "Histo",
    "dinobloom": "Cell", "redDino": "Cell", "cellvit": "Cell",
    "unicas": "Cytology", "cytofm": "Cytology", "crown": "Cytology",
}
FAM_COLOR = {"Natural": "#7f7f7f", "Medical": "#8c564b", "Histo": "#724db2",
             "Cell": "#346fb2", "Cytology": "#2c966c"}
ALIGN_C = "#d14751"
POOLED = "Mean over encoders"
DIRECTIONS = {"breakhis->fnac": ("fnac->fnac", r"BreakHis $\rightarrow$ FNAC (Pap)"),
              "fnac->breakhis": ("breakhis->breakhis", r"FNAC (Pap) $\rightarrow$ BreakHis")}


def tci(x):
    x = np.asarray(x, float); n = len(x)
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return x.mean(), x.mean() - h, x.mean() + h


ap = argparse.ArgumentParser()
ap.add_argument("csv", help="prep_coral_h.csv from prep_coral.py")
ap.add_argument("--out", default="prep_transfer.pdf")
args = ap.parse_args()
d = pd.read_csv(args.csv)

models = [m for m in MODEL_DISPLAY if m in set(d.model)]
rows = models + [POOLED]
y = np.arange(len(rows))[::-1].astype(float)
y[-1] -= 0.6

fig, axes = plt.subplots(1, 2, figsize=(7.0, 4.8), sharey=True, sharex=True)
for ax, (dr, (within_dir, title)) in zip(axes, DIRECTIONS.items()):
    cross = d[d.direction == dr].pivot_table(index=["model", "fold"], columns="condition", values="ba")
    within = d[(d.direction == within_dir) & (d.condition == "within")].set_index(["model", "fold"]).ba
    w = cross.join(within.rename("within")).reset_index()
    groups = {m: w[w.model == m] for m in models}
    groups[POOLED] = w.groupby("fold").mean(numeric_only=True)        # mean over encoders per fold

    for r, yi in zip(rows, y):
        g = groups[r]
        c = "black" if r == POOLED else FAM_COLOR[FAMILY[r]]
        wi = g.within.mean()
        m, lo, hi = tci(g.raw)
        ax.plot([m, wi], [yi, yi], color="0.85", lw=2.5, zorder=0)          # transfer penalty
        ax.plot(wi, yi, "o", ms=5, mfc="white", mec=c, mew=1.1)              # within
        ax.plot([lo, hi], [yi, yi], color=c, lw=1.1)
        ax.plot(m, yi, "D" if r == POOLED else "o", ms=5, color=c)           # raw transfer
        ax.plot(g["mean"].mean(), yi, "x", ms=4.5, color="0.35", mew=1.1)    # mean alignment
        ax.plot(g.coral.mean(), yi, "s", ms=3.8, color=ALIGN_C)              # CORAL

    ax.axvline(0.5, color="0.6", lw=0.8, ls="--", zorder=0)
    ax.set_title(title, fontsize=10)
    ax.tick_params(axis="x", labelsize=8)
    ax.grid(axis="x", color="0.92", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

axes[0].set_yticks(y, [MODEL_DISPLAY.get(r, r) for r in rows], fontsize=8)
fig.supxlabel("Balanced accuracy on the target preparation", fontsize=9)
handles = [Line2D([], [], marker="o", ls="", color=c, label=f) for f, c in FAM_COLOR.items()]
handles += [Line2D([], [], marker="o", ls="", mfc="white", mec="k", label="trained on target"),
            Line2D([], [], marker="x", ls="", color="0.35", label="mean alignment"),
            Line2D([], [], marker="s", ls="", color=ALIGN_C, label="CORAL")]
fig.legend(handles=handles, loc="upper center", ncol=8, frameon=False, fontsize=7,
           bbox_to_anchor=(0.55, 1.0), handletextpad=0.2, columnspacing=0.7)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(args.out, bbox_inches="tight")
fig.savefig(args.out.rsplit(".", 1)[0] + ".png", dpi=200, bbox_inches="tight")
print("saved", args.out)