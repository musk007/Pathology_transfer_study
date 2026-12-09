# plot_attributes.py
# Attribute probing on WBC-Att and LLD (outputs of probe_attributes.py).
#   python plot_attributes.py --wbc level2_wbc_attr.csv --lld level2_lld_cell.csv --out attributes.pdf
# (a) heatmap: headroom over the handcrafted floor (encoder B-Acc - floor B-Acc),
#     encoders x attributes; * = low-power attribute (majority value > 90%)
# (b) strip:   encoder B-Acc per attribute, with the floor (black bar) and the
#     class-only upper bound (grey dashed bar)
import argparse
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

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
ATTR_LABEL = {
    "cytoplasm_colour": "Cytoplasm colour", "cell_size": "Cell size",
    "nucleus_shape": "Nucleus shape", "cell_shape": "Cell shape",
    "cytoplasm_vacuole": "Vacuoles", "cytoplasm": "Cytoplasm",
    "nuclear_shape": "Nuclear shape", "cytoplasmic_vacuoles": "Vacuoles",
}
FS = 2.4                      # text scale
MS_POINT = 140                # circle area in panel (b)
MS_LEGEND = 16                # circle size in the legend
plt.rcParams.update({"font.weight": "bold", "axes.labelweight": "bold",
                     "axes.titleweight": "bold"})

ap = argparse.ArgumentParser()
ap.add_argument("--wbc", required=True, help="probe_attributes.py output for wbc_attr")
ap.add_argument("--lld", required=True, help="probe_attributes.py output for lld_cell")
ap.add_argument("--out", default="attributes.pdf")
a = ap.parse_args()

d = pd.concat([pd.read_csv(a.wbc).assign(ds="WBC-Att"),
               pd.read_csv(a.lld).assign(ds="LLD")])
# columns: dataset, then low-power attributes last, then by mean headroom
meta = (d.groupby(["ds", "attribute"])
          .agg(h=("headroom", "mean"), lp=("low_power", "first"),
               floor=("handcrafted_ba", "first"), cls=("class_baseline_ba", "first"))
          .reset_index())
meta["ds_order"] = meta.ds.map({"WBC-Att": 0, "LLD": 1})
meta = meta.sort_values(["ds_order", "lp", "h"], ascending=[True, True, False]).reset_index(drop=True)
cols = list(zip(meta.ds, meta.attribute))
labels = [ATTR_LABEL.get(at, at) + ("*" if lp else "") for at, lp in zip(meta.attribute, meta.lp)]
models = [m for m in MODEL_DISPLAY if m in set(d.model)]

H = np.array([[d[(d.model == m) & (d.ds == ds) & (d.attribute == at)].headroom.mean()
               for ds, at in cols] for m in models])

fig, axes = plt.subplots(1, 2, figsize=(20, 9), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.28})

# (a) heatmap
ax = axes[0]
lim = np.nanmax(np.abs(H))
im = ax.imshow(H, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
for (i, j), v in np.ndenumerate(H):
    ax.text(j, i, f"{int(round(v*100)) or 0:d}", ha="center", va="center", fontsize=6.5 * FS,
            color="white" if abs(v) > 0.6 * lim else "black")
ax.set_xticks(range(len(cols)), labels, rotation=45, ha="right", fontsize=7.5 * FS)
ax.set_yticks(range(len(models)), [MODEL_DISPLAY[m] for m in models], fontsize=7.5 * FS)
for t, m in zip(ax.get_yticklabels(), models):
    t.set_color(FAM_COLOR[FAMILY[m]])
n_wbc = sum(1 for ds, _ in cols if ds == "WBC-Att")
ax.axvline(n_wbc - 0.5, color="k", lw=2)
ax.text((n_wbc - 1) / 2, -1.0, "WBC-Att", ha="center", fontsize=8.5 * FS)
ax.text(n_wbc + (len(cols) - n_wbc - 1) / 2, -1.0, "LLD", ha="center", fontsize=8.5 * FS)
cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
cb.set_label("Headroom over floor (B-Acc points $\\times$100)", fontsize=7.5 * FS)
cb.ax.tick_params(labelsize=7 * FS)
from matplotlib.ticker import FuncFormatter
cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda t, _: f"{int(round(t*100))}"))
ax.set_title("(a) Encoder B-Acc $-$ floor B-Acc", fontsize=9 * FS, loc="left", pad=48)

# (b) strip of raw B-Acc with floor and class-only bound
ax = axes[1]
rng = np.random.default_rng(0)
for j, (ds, at) in enumerate(cols):
    g = d[(d.ds == ds) & (d.attribute == at)]
    r = meta.iloc[j]
    ax.plot([j - 0.35, j + 0.35], [r.floor] * 2, color="k", lw=3)
    ax.plot([j - 0.35, j + 0.35], [r.cls] * 2, color="0.55", lw=2, ls="--")
    x = j + rng.uniform(-0.22, 0.22, len(g))
    ax.scatter(x, g.balanced_acc, s=MS_POINT, c=[FAM_COLOR[FAMILY[m]] for m in g.model],
               edgecolor="white", lw=0.8, zorder=3)
ax.axvline(n_wbc - 0.5, color="k", lw=2)
ax.set_xticks(range(len(cols)), labels, rotation=45, ha="right", fontsize=7.5 * FS)
ax.set_xlim(-0.6, len(cols) - 0.4)
ax.set_ylabel("Balanced accuracy", fontsize=8 * FS)
ax.tick_params(axis="y", labelsize=7.5 * FS)
ax.grid(axis="y", color="0.92")
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.set_title("(b) Encoders vs. floor and class-only bound", fontsize=9 * FS, loc="left", pad=48)

handles = [Line2D([], [], marker="o", ls="", ms=MS_LEGEND, color=c, label=f) for f, c in FAM_COLOR.items()]
handles += [Line2D([], [], color="k", lw=4, label="handcrafted floor"),
            Line2D([], [], color="0.55", lw=3, ls="--", label="class-only bound")]
fig.legend(handles=handles, loc="upper center", ncol=7, frameon=False, fontsize=7.5 * FS,
           bbox_to_anchor=(0.5, 1.04), handletextpad=0.3, columnspacing=1.0)
fig.savefig(a.out, bbox_inches="tight")
fig.savefig(a.out.rsplit(".", 1)[0] + ".png", dpi=200, bbox_inches="tight")
print("saved", a.out)