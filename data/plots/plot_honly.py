# plot_honly.py
# Forest plot of the change in balanced accuracy on hematoxylin-only images
# (H-only - original), per encoder, for BreakHis and FNAC (Pap).
# Same inputs as prep_hdelta_summary.py:
#   python plot_honly.py <encoder all_results.csv> <handcrafted all_results.csv> --out honly.pdf
import argparse
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy import stats

DATASETS = {"breakhis": "BreakHis (H&E)", "fnac_pap": "FNAC (Pap)"}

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
ORDER = list(MODEL_DISPLAY)          # family order, as in the tables
FLOOR = "handcrafted"
ALPHA = 0.05
# same sizes as plot_diagnostics.py / plot_scale.py
FS_TICK, FS_LABEL, FS_TITLE, FS_LEGEND = 20, 22, 24, 19
plt.rcParams.update({"font.weight": "bold", "axes.labelweight": "bold",
                     "axes.titleweight": "bold", "axes.linewidth": 1.4,
                     "xtick.major.width": 1.4, "ytick.major.width": 1.4})


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); out = np.empty(m); run = 0
    for i, j in enumerate(o):
        run = max(run, min(1, (m - i) * p[j])); out[j] = run
    return out


def tci(x):                          # mean and 95% t-interval over folds
    x = np.asarray(x, float); x = x[~np.isnan(x)]; n = len(x)
    h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
    return x.mean(), x.mean() - h, x.mean() + h, stats.ttest_1samp(x, 0).pvalue


def fold_deltas(d, ds):
    a = d[d.dataset == ds].pivot_table(index="fold", columns="model", values="balanced_acc")
    b = d[d.dataset == ds + "_h"].pivot_table(index="fold", columns="model", values="balanced_acc")
    return (b - a).dropna(axis=1, how="all")


ap = argparse.ArgumentParser()
ap.add_argument("results", nargs="+")
ap.add_argument("--out", default="honly.pdf")
args = ap.parse_args()
d = pd.concat([pd.read_csv(f) for f in args.results])

fig, axes = plt.subplots(1, len(DATASETS), figsize=(15, 11), sharey=True, sharex=True)

# one fixed row layout for both panels, so labels always line up
# (a row with no data in one panel is simply left empty there)
encs_all = [m for m in ORDER if any(m in fold_deltas(d, ds).columns for ds in DATASETS)]
labels = [MODEL_DISPLAY[m] for m in encs_all] + ["Handcrafted", "Mean over encoders"]
y = np.arange(len(labels))[::-1].astype(float)
y[-2:] -= 0.6                                    # small gap before floor / pooled rows
ypos = dict(zip(labels, y))

for ax, (ds, title) in zip(axes, DATASETS.items()):
    diff = fold_deltas(d, ds)
    encs = [m for m in ORDER if m in diff.columns]
    st = pd.DataFrame([tci(diff[m]) for m in encs], index=encs, columns=["mu", "lo", "hi", "p"])
    st["p_holm"] = holm(st.p.values)             # Holm over encoders, as in honly_tests.csv

    rows = [(MODEL_DISPLAY[m], *st.loc[m, ["mu", "lo", "hi", "p_holm"]], FAM_COLOR[FAMILY[m]], "o")
            for m in encs]
    if FLOOR in diff.columns:                    # floor: uncorrected p (single test)
        mu, lo, hi, p = tci(diff[FLOOR])
        rows.append(("Handcrafted", mu, lo, hi, p, "black", "s"))
    else:
        print(f"NOTE: no handcrafted rows for {ds} / {ds}_h; floor row left empty")
    mu, lo, hi, p = tci(diff[encs].mean(axis=1))  # pooled: mean over encoders per fold
    rows.append(("Mean over encoders", mu, lo, hi, p, "black", "D"))

    for lab, mu, lo, hi, p, col, mk in rows:
        yi = ypos[lab]
        ax.plot([lo, hi], [yi, yi], color=col, lw=2.2)
        sig = p < ALPHA
        ax.plot(mu, yi, mk, ms=11, mec=col, mfc=col if sig else "white", mew=2)
    ax.axvline(0, color="0.6", lw=1.2, ls="--", zorder=0)
    ax.set_title(title, fontsize=FS_TITLE)
    ax.tick_params(axis="x", labelsize=FS_TICK)
    ax.grid(axis="x", color="0.92", lw=0.6)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)

axes[0].set_yticks(y, labels, fontsize=FS_TICK)
for t, lab in zip(axes[0].get_yticklabels(), labels):
    m = next((k for k, v in MODEL_DISPLAY.items() if v == lab), None)
    t.set_color(FAM_COLOR[FAMILY[m]] if m else "black")
for ax in axes:
    for t in ax.get_xticklabels() + ax.get_yticklabels():
        t.set_fontweight("bold")

fig.supxlabel("Change in balanced accuracy (H-only $-$ original)", fontsize=FS_LABEL, fontweight="bold")
handles = [Line2D([], [], marker="o", ls="", ms=13, mec=c, mfc=c, label=f) for f, c in FAM_COLOR.items()]
handles += [Line2D([], [], marker="o", ls="", mec="k", mfc="white", ms=13, mew=2, label="not significant")]
fig.legend(handles=handles, loc="upper center", ncol=6, frameon=False, fontsize=FS_LEGEND,
           bbox_to_anchor=(0.55, 1.03), handletextpad=0.3, columnspacing=0.9)
fig.tight_layout(rect=(0, 0, 1, 0.95))
fig.savefig(args.out, bbox_inches="tight")
fig.savefig(args.out.rsplit(".", 1)[0] + ".png", dpi=200, bbox_inches="tight")
print("saved", args.out)