"""
Two-panel figure for the WBCAtt feature-level (attribute) analysis.

Panel A : morphology-vs-stain crossover.
Panel B : attribute x model dot plot of gain over class baseline.
          cytoplasm_vacuole is broken out onto its own scale because its
          gain (~0.40) is 3x the others and otherwise compresses the panel.
"""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D

CSV = "/mnt/user-data/uploads/wbc_attrib_analysis.csv"
OUT = "/mnt/user-data/outputs"

df = pd.read_csv(CSV)
df["delta"] = df["balanced_acc"] - df["class_baseline_ba"]
wide = df.pivot(index="model", columns="attribute", values="delta")
lowpower = df.groupby("attribute")["low_power"].any().to_dict()

FAMILY = {
    "uni": "Histopathology", "virchow": "Histopathology", "gigapath": "Histopathology",
    "conch": "Histopathology", "phikon": "Histopathology", "optimus": "Histopathology",
    "keep": "Histopathology", "cellvit": "Histopathology",
    "dinobloom": "Cytology / hematology", "redDino": "Cytology / hematology",
    "unicas": "Cytology / hematology",
    "biomedclip": "Biomedical generalist", "medgemma": "Biomedical generalist",
    "dinov2": "Natural image", "siglip2": "Natural image",
}
DISPLAY = {
    "uni": "UNI2", "virchow": "Virchow2", "gigapath": "GigaPath", "conch": "CONCH",
    "phikon": "Phikon-v2", "optimus": "H-Optimus-1", "keep": "KEEP", "cellvit": "CellViT",
    "dinobloom": "DinoBloom", "redDino": "RedDINO", "unicas": "UniCAS",
    "biomedclip": "BiomedCLIP", "medgemma": "MedGemma", "dinov2": "DINOv2",
    "siglip2": "SigLIP2",
}
STYLE = {
    "Histopathology":        dict(color="#B4442E", marker="o"),
    "Cytology / hematology": dict(color="#1F6F8B", marker="s"),
    "Biomedical generalist": dict(color="#C98A1B", marker="^"),
    "Natural image":         dict(color="#4A4A4A", marker="D"),
}
ATTR_LABEL = {
    "nucleus_shape": "Nucleus shape", "cell_shape": "Cell shape",
    "cell_size": "Cell size", "cytoplasm_colour": "Cytoplasm colour",
    "cytoplasm_vacuole": "Cytoplasm vacuole",
}
ATTR_COLOR = {
    "nucleus_shape": "#1F6F8B", "cell_shape": "#5FA8B8", "cell_size": "#7E7E7E",
    "cytoplasm_colour": "#B4442E", "cytoplasm_vacuole": "#C98A1B",
}
MAIN_ATTRS = ["nucleus_shape", "cell_shape", "cell_size", "cytoplasm_colour"]
VAC = "cytoplasm_vacuole"

plt.rcParams.update({
    "font.size": 8, "axes.labelsize": 8.5, "axes.titlesize": 9,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7,
    "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "figure.dpi": 200,
})

fig = plt.figure(figsize=(12.4, 4.8))
gs = fig.add_gridspec(1, 4, width_ratios=[1.0, 0.20, 1.05, 0.20], wspace=0.06,
                      left=0.052, right=0.985, top=0.88, bottom=0.20)

# ================================================================ Panel A
axA = fig.add_subplot(gs[0, 0])
x, y = wide["nucleus_shape"], wide["cytoplasm_colour"]

lo = min(x.min(), y.min()) - 0.022
hi = max(x.max(), y.max()) + 0.022
axA.plot([lo, hi], [lo, hi], ls=(0, (4, 3)), lw=0.7, color="#C8C8C8", zorder=0)
axA.text(hi - 0.005, hi - 0.005, "equal gain", fontsize=6.5, color="#A5A5A5",
         rotation=45, ha="right", va="bottom", rotation_mode="anchor")

for m in wide.index:
    st = STYLE[FAMILY[m]]
    axA.scatter(x[m], y[m], s=46, facecolor=st["color"], edgecolor="white",
                linewidth=0.8, marker=st["marker"], zorder=3)

OFFSET = {
    "unicas": (-6, 7), "conch": (-6, -7), "virchow": (0, 8), "keep": (0, 8),
    "uni": (7, 0), "optimus": (7, -1), "gigapath": (0, -8),
    "phikon": (-7, 0), "cellvit": (0, -8), "biomedclip": (7, 0),
    "siglip2": (7, -2), "dinov2": (0, -8), "medgemma": (0, 8),
    "dinobloom": (7, 0), "redDino": (-7, 0),
}
for m in wide.index:
    dx, dy = OFFSET[m]
    ha = "left" if dx > 0 else ("right" if dx < 0 else "center")
    va = "center" if dy == 0 else ("bottom" if dy > 0 else "top")
    axA.annotate(DISPLAY[m], (x[m], y[m]), textcoords="offset points",
                 xytext=(dx, dy), ha=ha, va=va, fontsize=6.8,
                 color="#2B2B2B", zorder=4)

axA.set_xlabel("Gain over baseline — nucleus shape  (morphology)")
axA.set_ylabel("Gain over baseline — cytoplasm colour  (stain)")
axA.set_title("A   Morphology–stain trade-off", loc="left", fontweight="bold")
axA.set_xlim(lo, hi); axA.set_ylim(lo, hi)
axA.grid(True, lw=0.4, color="#ECECEC", zorder=0); axA.set_axisbelow(True)
for s in ("top", "right"):
    axA.spines[s].set_visible(False)

handles = [Line2D([], [], ls="", marker=STYLE[f]["marker"], color=STYLE[f]["color"],
                  markersize=5.5, markeredgecolor="white", markeredgewidth=0.7, label=f)
           for f in ["Histopathology", "Cytology / hematology",
                     "Biomedical generalist", "Natural image"]]
axA.legend(handles=handles, title="Pretraining domain", loc="lower right",
           frameon=False, title_fontsize=7, handletextpad=0.4,
           borderpad=0.2, labelspacing=0.35)

# ================================================================ Panel B
axB = fig.add_subplot(gs[0, 2])
axV = fig.add_subplot(gs[0, 3], sharey=axB)

order = wide.mean(axis=1).sort_values().index.tolist()
ypos = np.arange(len(order))

for i, m in enumerate(order):
    vals = [wide.loc[m, a] for a in MAIN_ATTRS]
    axB.plot([min(vals), max(vals)], [i, i], lw=0.9, color="#E0E0E0", zorder=1)

for a in MAIN_ATTRS:
    axB.scatter(wide.loc[order, a].values, ypos, s=34,
                facecolor=ATTR_COLOR[a], edgecolor="white", linewidth=0.7,
                marker="o", zorder=3, label=ATTR_LABEL[a])

axB.set_yticks(ypos)
axB.set_yticklabels([DISPLAY[m] for m in order])
axB.set_ylim(-0.8, len(order) - 0.2)
axB.set_xlabel("Balanced-accuracy gain over class baseline")
axB.set_title("B   Attribute-level gains, all encoders", loc="left", fontweight="bold")
axB.grid(True, axis="x", lw=0.4, color="#ECECEC", zorder=0)
axB.set_axisbelow(True)
for s in ("top", "right", "left"):
    axB.spines[s].set_visible(False)
axB.tick_params(axis="y", length=0)
axB.set_xlim(0.02, 0.33)

axB.legend(loc="upper center", bbox_to_anchor=(0.5, -0.135), ncol=4,
           frameon=False, handletextpad=0.3, columnspacing=1.1)

# ---- broken-out low-power attribute
axV.scatter(wide.loc[order, VAC].values, ypos, s=34, facecolor="white",
            edgecolor=ATTR_COLOR[VAC], linewidth=1.2, marker="o", zorder=3)
axV.set_xlim(0.385, 0.462)
axV.set_xticks([0.40, 0.44])
axV.grid(True, axis="x", lw=0.4, color="#ECECEC", zorder=0)
axV.set_axisbelow(True)
for s in ("top", "right", "left"):
    axV.spines[s].set_visible(False)
axV.tick_params(axis="y", length=0, labelleft=False)
axV.set_title("Cytopl.\nvacuole *", loc="center", fontsize=7,
              color="#7A7A7A", pad=4)

fig.text(0.985, 0.012, "* separate scale; low statistical power "
                       "(majority class 92.3%)",
         ha="right", va="bottom", fontsize=6.4, color="#8A8A8A")

fig.savefig(f"{OUT}/wbc_attribute_analysis.pdf", bbox_inches="tight")
fig.savefig(f"{OUT}/wbc_attribute_analysis.png", bbox_inches="tight", dpi=300)
print("saved")