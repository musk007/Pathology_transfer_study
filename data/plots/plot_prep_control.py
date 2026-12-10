"""
Appendix figure for the two preparation controls.

    python plot_prep_controls.py \
        --site_dir site_transfer_h \
        --direction probe_direction_h.csv \
        --out prep_controls.pdf

(A) cross-site penalty per encoder (train on some FNAC Pap sites, test on unseen
    sites), with the pooled cross-site and cross-preparation penalties as bands.
(B) cosine between the BreakHis and FNAC probe directions per encoder, next to
    the cosine between two probes fitted on patient-disjoint halves of the SAME
    dataset; grey band = +/-2 SD of the cosine of two random directions.
All values are read from the scripts' CSVs; nothing is computed here except
means over folds.
"""
import os
import argparse

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLUE, ORANGE = "#257de0", "#f47230"            # categorical slots 1, 2
INK, MUTED, GRID = "#222222", "#8a8a8a", "#e6e6e6"
LABEL = {"dinov2": "DINOv2", "siglip2": "SigLIP 2", "biomedclip": "BiomedCLIP",
         "medgemma": "MedGemma 1.5", "uni": "UNI2-h", "virchow": "Virchow2",
         "gigapath": "Prov-GigaPath", "optimus": "H-Optimus-1", "phikon": "Phikon-v2",
         "conch": "CONCH", "keep": "KEEP", "dinobloom": "DinoBloom-L",
         "redDino": "RedDino-L", "cellvit": "CellViT", "unicas": "UniCAS",
         "cytofm": "CytoFM", "crown": "CROWN"}

plt.rcParams.update({"font.size": 7, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.linewidth": 0.6,
                     "pdf.fonttype": 42})


def style(ax):
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(length=2)


def band(ax, row, color, text, y_text):
    ax.axvspan(row["lo"], row["hi"], color=color, alpha=0.15, lw=0, zorder=1)
    ax.axvline(row["mean"], color=color, lw=1.2, zorder=2)
    ax.text(row["mean"], y_text, text, color=INK, ha="center", va="bottom", fontsize=6.5)


ap = argparse.ArgumentParser()
ap.add_argument("--site_dir", required=True)
ap.add_argument("--direction", required=True)
ap.add_argument("--out", default="prep_controls.pdf")
a = ap.parse_args()

t = pd.read_csv(os.path.join(a.site_dir, "site_transfer_tests.csv"))
t = t[t.model != "handcrafted"].sort_values("penalty")
pool = pd.read_csv(os.path.join(a.site_dir, "site_transfer_pooled.csv")).set_index("test")
d = pd.read_csv(a.direction)
if "half_breakhis" not in d.columns:
    raise SystemExit("re-run the updated probe_direction.py (needs half_* columns)")

fig, (A, B) = plt.subplots(1, 2, figsize=(7.0, 3.3), gridspec_kw={"wspace": 0.55})

# ---- (A) penalties
y = np.arange(len(t))
A.errorbar(t.penalty, y, xerr=[t.penalty - t.lo, t.hi - t.penalty], fmt="o", ms=3.5,
           color=INK, ecolor=MUTED, elinewidth=0.8, capsize=0, zorder=3)
top = len(t) - 0.4
band(A, pool.loc["cross-site penalty (within - cross)"], BLUE, "cross-site\n(pooled)", top)
prep = [i for i in pool.index if i.startswith("cross-preparation") and "(raw)" in i]
if prep:
    band(A, pool.loc[prep[0]], ORANGE, "cross-preparation\nBreakHis→FNAC", top)
A.axvline(0, color=MUTED, lw=0.6, ls=":", zorder=1)
A.set_yticks(y, [LABEL.get(m, m) for m in t.model])
A.set_ylim(-0.7, len(t) + 1.2)
A.set_xlabel("Penalty in B-Acc (within − transferred)")
A.set_title("(A) Cross-site vs cross-preparation", loc="left", fontsize=7.5, color=INK)
style(A)

# ---- (B) directions
m = d.groupby("model")[["cos_cross", "half_breakhis", "half_fnac", "chance_sd"]].mean()
m = m.drop(index="handcrafted", errors="ignore").sort_values("cos_cross")
y = np.arange(len(m))
sd2 = 2 * m.chance_sd.mean()
B.axvspan(-sd2, sd2, color=GRID, lw=0, zorder=1)
B.text(0, len(m) - 0.4, "random\ndirections", ha="center", va="bottom", fontsize=6.5, color=MUTED)
B.scatter(m.half_breakhis, y, marker="s", s=14, facecolor="white", edgecolor=MUTED,
          lw=0.8, zorder=3, label="BreakHis half vs half")
B.scatter(m.half_fnac, y, marker="^", s=16, facecolor="white", edgecolor=MUTED,
          lw=0.8, zorder=3, label="FNAC half vs half")
B.scatter(m.cos_cross, y, marker="o", s=16, color=BLUE, edgecolor="white", lw=0.5,
          zorder=4, label="BreakHis vs FNAC")
B.set_yticks(y, [LABEL.get(i, i) for i in m.index])
B.set_ylim(-0.7, len(m) + 1.2)
B.set_xlabel("Cosine between probe directions")
B.set_title("(B) Benign-vs-malignant direction", loc="left", fontsize=7.5, color=INK)
B.legend(frameon=False, fontsize=6.5, loc="upper center", bbox_to_anchor=(0.3, -0.16),
         ncol=3, handletextpad=0.2, columnspacing=0.8)
style(B)

fig.savefig(a.out, bbox_inches="tight")
fig.savefig(os.path.splitext(a.out)[0] + ".png", dpi=200, bbox_inches="tight")
print(f"-> {a.out}")