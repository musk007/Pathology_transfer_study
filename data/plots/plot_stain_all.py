# plot_stain_summary.py
# One figure for the stain experiments (paired FNAC, MGG vs Pap), four plot types:
#  (a) waterfall: per-patient MGG - Pap B-Acc difference (mean over encoders), pooled mean + 95% CI
#  (b) scatter:   per-encoder accuracy on MGG vs Pap, diagonal = no difference
#  (c) heatmaps:  train-stain x test-stain B-Acc (mean over encoders), original vs LEACE
#  (d) slope:     cross-stain penalty per encoder, original -> LEACE
#
#   python plot_stain_summary.py \
#       --per_patient stain_pooled_per_patient.csv \
#       --pooled      stain_pooled.csv \
#       --paired      stain_paired_holm.csv \
#       --paired_acc  stain_paired_test.csv \
#       --erasure     stain_erasure.csv \
#       --out stain_summary.pdf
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
MGG_C, PAP_C = "#e0812b", "#4d4d4d"
FS = 1.4                      # text scale; change to make all text larger/smaller
plt.rcParams.update({"font.weight": "bold", "axes.labelweight": "bold",
                     "axes.titleweight": "bold"})


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=7.5*FS)


ap = argparse.ArgumentParser()
ap.add_argument("--per_patient", required=True)
ap.add_argument("--pooled", required=True)
ap.add_argument("--paired", required=True, help="stain_paired_holm.csv")
ap.add_argument("--paired_acc", required=True, help="stain_paired_test.csv (acc_mgg, acc_pap)")
ap.add_argument("--erasure", required=True, help="stain_erasure.csv")
ap.add_argument("--out", default="stain_summary.pdf")
a = ap.parse_args()

pp = pd.read_csv(a.per_patient).sort_values("mean_delta_over_encoders").reset_index(drop=True)
pool = pd.read_csv(a.pooled).iloc[0]
holm = pd.read_csv(a.paired).set_index("model")
acc = pd.read_csv(a.paired_acc).set_index("model")
er = pd.read_csv(a.erasure)

fig = plt.figure(figsize=(15.5, 4.3))
# gs = fig.add_gridspec(1, 6, wspace=0.45, width_ratios=[2, 0.15, 2, 1, 0.25, 2])  # gs[1], gs[4] = spacers
gs = fig.add_gridspec(1, 7, wspace=0.45, width_ratios=[2, 0.15, 2, 0.3, 1, 0.25, 2])  # gs[1], gs[3], gs[5] = spacers
# (a) waterfall of per-patient differences
ax = fig.add_subplot(gs[0])
v = pp.mean_delta_over_encoders.values
ax.bar(np.arange(len(v)), v, width=0.85, color=np.where(v > 0, MGG_C, PAP_C), lw=0)
ax.axhspan(pool.ci_lo, pool.ci_hi, color="0.85", zorder=0)
ax.axhline(pool.mean_delta, color="k", lw=1)
ax.axhline(0, color="0.5", lw=0.6)
ax.set_xticks([])
ax.set_xlabel(f"Patients (n = {int(pool.n_patients)}), sorted", fontsize=8*FS)
ax.set_ylabel("Accuracy (MGG $-$ Pap)", fontsize=8*FS)
# ax.set_title("(a) Which stain is better, per patient", fontsize=9*FS, loc="left")
# ax.text(0.02, 0.97, f"mean {pool.mean_delta:+.3f} [{pool.ci_lo:.3f}, {pool.ci_hi:.3f}]\n"
#         f"Wilcoxon p = {pool.wilcoxon_p:.2f}; {int(pool.n_favour_mgg)} MGG / {int(pool.n_favour_pap)} Pap",
#         transform=ax.transAxes, va="top", fontsize=7*FS)
style(ax)

# (b) per-encoder MGG vs Pap accuracy
ax = fig.add_subplot(gs[2])
lo = 0.67
hi = 0.88
ax.plot([lo, hi], [lo, hi], color="0.6", lw=0.8, ls="--")
for m, r in acc.iterrows():
    c = FAM_COLOR[FAMILY[m]]
    sig = holm.loc[m, "p_holm"] < 0.05
    ax.plot(r.acc_pap, r.acc_mgg, "o", ms=7, mec=c, mfc=c if sig else "white", mew=1.6)
ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
ax.set_aspect("equal")
ax.set_xlabel("B-Acc on Pap", fontsize=8*FS)
ax.set_ylabel("B-Acc on MGG", fontsize=8*FS)
# ax.set_title("(b) Per encoder", fontsize=9*FS, loc="left")
ax.text(0.97, 0.03, "above diagonal: MGG better\nall n.s. after Holm",
        transform=ax.transAxes, ha="right", fontsize=6.5*FS, color="0.35")
style(ax)

# (c) train x test heatmaps, original vs LEACE
# sub = gs[3].subgridspec(2, 1, hspace=0.55)
sub = gs[4].subgridspec(2, 1, hspace=0.55)
cells = {"none": "Original", "leace": "After LEACE"}
for i, (cond, title) in enumerate(cells.items()):
    ax = fig.add_subplot(sub[i, 0])
    g = er[er.condition == cond][["within_MGG", "MGG2PAP", "PAP2MGG", "within_PAP"]].mean()
    M = np.array([[g.within_MGG, g.MGG2PAP], [g.PAP2MGG, g.within_PAP]])
    ax.imshow(M, cmap="Greys", vmin=0.5, vmax=0.9)
    for (r, c), val in np.ndenumerate(M):
        ax.text(c, r, f"{val:.2f}", ha="center", va="center", fontsize=8*FS,
                color="white" if val > 0.72 else "black")
    ax.set_xticks([0, 1], ["MGG", "Pap"], fontsize=7.5*FS)
    ax.set_yticks([0, 1], ["MGG", "Pap"], fontsize=7.5*FS)
    ax.set_ylabel("Train", fontsize=7.5*FS)
    if i == 1:
        ax.set_xlabel("Test stain", fontsize=8*FS)

    ax.set_title( title, fontsize=(8 if i else 9)*FS,
                 loc="left" if i == 0 else "center")

# (d) slope chart: cross-stain penalty, original -> LEACE
# ax = fig.add_subplot(gs[5])
ax = fig.add_subplot(gs[6])
er = er.assign(within=er[["within_MGG", "within_PAP"]].mean(axis=1),
               cross=er[["MGG2PAP", "PAP2MGG"]].mean(axis=1))
er["penalty"] = er.within - er.cross
pen = er.pivot_table(index="model", columns="condition", values="penalty")
for m, r in pen.iterrows():
    c = FAM_COLOR[FAMILY[m]]
    ax.plot([0, 1], [r.none, r.leace], color=c, lw=1, alpha=0.8, marker="o", ms=3)
pf = er.groupby(["condition", "fold"]).penalty.mean().unstack(0).mean()
ax.plot([0, 1], [pf.none, pf.leace], color="k", lw=2.2, marker="D", ms=5, zorder=5)
ax.text(1.06, pf.leace - 0.012, f"mean\n{pf.none:.3f}$\\rightarrow${pf.leace:.3f}", fontsize=6.5*FS, va="top")
ax.axhline(0, color="0.6", lw=0.6, ls="--")
ax.set_xticks([0, 1], ["Original", "LEACE"], fontsize=8*FS)
ax.set_xlim(-0.2, 1.45)
ax.set_ylabel("Cross-stain penalty (within $-$ cross)", fontsize=8*FS)
stain_o = er[er.condition == "none"].stain.mean()
stain_l = er[er.condition == "leace"].stain.mean()
ax.set_title(f"stain probe B-Acc {stain_o:.2f} $\\rightarrow$ {stain_l:.2f}", fontsize=9*FS, loc="left")
style(ax)

handles = [Line2D([], [], marker="o", ls="", color=c, label=f) for f, c in FAM_COLOR.items()]
handles += [Line2D([], [], marker="s", ls="", color=MGG_C, label="MGG better"),
            Line2D([], [], marker="s", ls="", color=PAP_C, label="Pap better")]
fig.legend(handles=handles, loc="upper center", ncol=7, frameon=False, fontsize=7.5*FS,
           bbox_to_anchor=(0.5, 1.13), handletextpad=0.2, columnspacing=0.8)
fig.savefig(a.out, bbox_inches="tight")
fig.savefig(a.out.rsplit(".", 1)[0] + ".png", dpi=200, bbox_inches="tight")
print("saved", a.out)