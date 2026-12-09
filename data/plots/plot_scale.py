# plot_scale.py
# Scale (FoV) result as a compact 2x2 figure: per dataset, change in B-Acc relative to
# 16 um for every encoder (thin, family colour), the mean over encoders (black, 95% t-CI
# over folds of the per-fold mean) and the handcrafted floor (dashed).
#
#   python plot_scale.py --results all_results_5.csv --floor <handcrafted all_results.csv> --out scale.pdf
import argparse
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.stats import t as t_dist

DATASETS = [("pannuke_fov", "PanNuke"), ("nucls_fov", "NuCLS"),
            ("riva_fov", "RIVA"), ("multicyto_fov_agnor", "MultiCyto (AgNOR)")]
FOVS = (16, 32, 48)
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
FLOOR = "handcrafted"
FS = 1.4
plt.rcParams.update({"font.weight": "bold", "axes.labelweight": "bold",
                     "axes.titleweight": "bold"})

ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True)
ap.add_argument("--floor", default=None, help="handcrafted all_results.csv (if not in --results)")
ap.add_argument("--out", default="scale.pdf")
a = ap.parse_args()

df = pd.read_csv(a.results)
fl = pd.read_csv(a.floor) if a.floor else df
fl = fl[fl.model == FLOOR]
df = df[df.model != FLOOR]

fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.0), sharex=True, sharey=True)
for ax, (key, name) in zip(axes.flat, DATASETS):
    # fold x model x fov table of B-Acc
    sub = df[df.dataset.isin([f"{key}_{f}um" for f in FOVS])].copy()
    sub["fov"] = sub.dataset.str.extract(r"_(\d+)um$")[0].astype(int)
    P = sub.pivot_table(index=["fold", "model"], columns="fov", values="balanced_acc").dropna()
    D = P.sub(P[16], axis=0)                                  # change vs 16 um, per fold

    # encoders: mean over folds
    for m, r in D.groupby(level="model").mean().iterrows():
        ax.plot(FOVS, r[list(FOVS)], color=FAM_COLOR[FAMILY[m]], lw=1, alpha=0.75)

    # mean over encoders per fold -> mean and 95% t-CI over folds
    F = D.groupby(level="fold").mean()[list(FOVS)]
    k = len(F)
    mu = F.mean()
    hw = t_dist.ppf(0.975, k - 1) * F.std(ddof=1) / np.sqrt(k)
    ax.fill_between(FOVS, mu - hw, mu + hw, color="k", alpha=0.12, lw=0)
    ax.plot(FOVS, mu, color="k", lw=2.4, marker="D", ms=5, zorder=5)

    # handcrafted floor
    f = fl[fl.dataset.isin([f"{key}_{f}um" for f in FOVS])].copy()
    if len(f):
        f["fov"] = f.dataset.str.extract(r"_(\d+)um$")[0].astype(int)
        fv = f.groupby("fov").balanced_acc.mean()
        ax.plot(FOVS, fv[list(FOVS)] - fv[16], color="k", lw=1.6, ls="--", marker="s",
                ms=4, mfc="white", zorder=4)

    enc = D.groupby(level="model").mean()[48]
    ax.axhline(0, color="0.6", lw=0.7)
    ax.set_title(name, fontsize=9 * FS, loc="left")
    ax.text(0.97, 0.04 if mu[48] > 0 else 0.96,
            f"{int((enc > 0).sum())}/{len(enc)} up at 48 $\\mu$m\nmean {mu[48]:+.3f}",
            transform=ax.transAxes, ha="right", va="bottom" if mu[48] > 0 else "top",
            fontsize=7 * FS)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=7.5 * FS)

for ax in axes[1]:
    ax.set_xticks(FOVS, [f"{f}" for f in FOVS])
    ax.set_xlabel("Field of view ($\\mu$m)", fontsize=8 * FS)
for ax in axes[:, 0]:
    ax.set_ylabel("$\\Delta$ B-Acc vs. 16 $\\mu$m", fontsize=8 * FS)

handles = [Line2D([], [], color=c, lw=2, label=f) for f, c in FAM_COLOR.items()]
handles += [Line2D([], [], color="k", lw=2.4, marker="D", ms=5, label="Mean (95% CI)"),
            Line2D([], [], color="k", lw=1.6, ls="--", marker="s", ms=4, mfc="white",
                   label="Handcrafted")]
fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=7 * FS,
           bbox_to_anchor=(0.5, 1.10), handlelength=1.6, columnspacing=0.9)
fig.tight_layout()
fig.savefig(a.out, bbox_inches="tight")
fig.savefig(a.out.rsplit(".", 1)[0] + ".png", dpi=200, bbox_inches="tight")
print("saved", a.out)