"""PCA view of features before/after CORAL (BreakHis vs FNAC Pap, H-only) and
before/after LEACE (paired FNAC MGG vs Pap), for one encoder and one fold.

Transforms are imported from prep_coral.py and stain_erasure.py and fitted
exactly as in the experiments (training folds only); the held-out fold is shown.

    python plot_feature_alignment.py --repo . --models uni2 keep \
        --features_dir /l/users/roba.majzoub/scale/features \
        --fnac_csv /l/users/roba.majzoub/scale/preprocessed/fnac_h.csv \
        --breakhis_key breakhis_h --fnac_key fnac_h --out feature_alignment.pdf
"""
import os
import sys
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from sklearn.decomposition import PCA

FS_TICK, FS_LABEL, FS_TITLE, FS_LEGEND, FS_ANNOT = 20, 22, 24, 19, 19
plt.rcParams.update({"font.weight": "bold", "axes.labelweight": "bold",
                     "axes.titleweight": "bold", "font.size": FS_TICK})
COLORS = {"BreakHis": "#724db2", "FNAC (Pap)": "#2c966c", "MGG": "#346fb2", "Pap": "#e08a2e"}
MODEL_NAMES = {"uni2": "UNI2-h", "keep": "KEEP", "virchow2": "Virchow2", "conch": "CONCH",
               "dinobloom": "DinoBloom", "dinov2": "DINOv2", "cytofm": "CytoFM", "unicas": "UniCAS"}   # extend as needed
MARKERS = [("o", "none"), ("^", "full")]          # first / second sorted label


def panel(ax, groups, label_names, n_plot, rng, title):
    """groups: list of (name, X, y). One PCA per panel, fitted on all points shown."""
    Z = PCA(2, random_state=0).fit_transform(np.concatenate([g[1] for g in groups]))
    off = 0
    for name, X, y in groups:
        z, off = Z[off:off + len(X)], off + len(X)
        idx = rng.choice(len(X), min(n_plot, len(X)), replace=False)
        for (mk, fill), lv in zip(MARKERS, sorted(np.unique(y))):
            sel = idx[y[idx] == lv]
            ax.scatter(z[sel, 0], z[sel, 1], s=55, marker=mk, lw=1.3, alpha=0.6,
                       edgecolors=COLORS[name],
                       facecolors="none" if fill == "none" else COLORS[name])
    if title:
        ax.set_title(title, fontsize=FS_TITLE)
    ax.set_xticks([]); ax.set_yticks([])
    h = [Line2D([], [], ls="", marker="s", ms=14, color=COLORS[g[0]], label=g[0]) for g in groups]
    h += [Line2D([], [], ls="", marker=mk, ms=13, mew=2, color="k",
                 fillstyle=fill, label=ln) for (mk, fill), ln in zip(MARKERS, label_names)]
    return h


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", default=".", help="folder with prep_coral.py and stain_analysis/")
    p.add_argument("--models", nargs="+", required=True, help="one or more encoders, one column pair each")
    p.add_argument("--features_dir", required=True)
    p.add_argument("--fnac_csv", required=True, help="csv whose image paths match the FNAC features")
    p.add_argument("--breakhis_key", default="breakhis_h")
    p.add_argument("--fnac_key", default="fnac_h")
    p.add_argument("--mgg_suffix", default="fnac_paired_mgg")
    p.add_argument("--pap_suffix", default="fnac_paired_pap")
    p.add_argument("--fold", type=int, default=0)
    p.add_argument("--shrink", type=float, default=0.1)          # as prep_coral.py
    p.add_argument("--max_per_domain", type=int, default=10000)  # as prep_coral.py
    p.add_argument("--label_names", nargs=2, default=["Benign", "Malignant"],
                   help="names for the two sorted label values (check the printout)")
    p.add_argument("--n_plot", type=int, default=600, help="points per group shown")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="feature_alignment.pdf")
    a = p.parse_args()

    sys.path[:0] = [a.repo, os.path.join(a.repo, "stain_analysis")]
    from prep_coral import load_domain, aligners
    from stain_erasure import make_erasers
    from stain_probe import load

    nm = len(a.models)
    fig, axes = plt.subplots(nm, 4, figsize=(28, 7 * nm), squeeze=False)
    for i, m in enumerate(a.models):
        hc, hl = draw(a, m, axes[i], load_domain, aligners, make_erasers, load, top=(i == 0))
        axes[i, 0].set_ylabel(MODEL_NAMES.get(m, m), fontsize=FS_TITLE + 2, labelpad=14)
    for ax in axes[-1]:
        ax.set_xlabel("PC 1", fontsize=FS_LABEL)
    fig.tight_layout(h_pad=1.0, w_pad=1.0, rect=(0, 0.045, 1, 1))
    for hs, ax_pair in ((hc, axes[-1, :2]), (hl, axes[-1, 2:])):   # legends below each column pair
        x = (ax_pair[0].get_position().x0 + ax_pair[1].get_position().x1) / 2
        fig.legend(handles=hs, ncol=4, loc="upper center", bbox_to_anchor=(x, 0.045),
                   fontsize=FS_LEGEND + 2, frameon=False, handletextpad=0.3, columnspacing=1.2)
    fig.savefig(a.out, bbox_inches="tight", dpi=300)
    print("saved", a.out)


def draw(a, model, axes, load_domain, aligners, make_erasers, load, top=True):
    """axes: 4 panels in one row: before/after CORAL, before/after LEACE."""
    fd, k = a.features_dir, a.fold
    rng = np.random.default_rng(a.seed)

    # ---- CORAL: BreakHis -> FNAC (Pap), H-only features
    fn = pd.read_csv(a.fnac_csv)
    keep = set(fn.loc[fn["stain"] == "PAP", "image"].astype(str))
    S = load_domain(os.path.join(fd, f"{model}_{a.breakhis_key}.pt"), None, a.max_per_domain, a.seed)
    T = load_domain(os.path.join(fd, f"{model}_{a.fnac_key}.pt"), keep, a.max_per_domain, a.seed)
    assert len(T["y"]), "no FNAC rows matched: --fnac_csv paths must match the FNAC features"
    print(model, "CORAL labels (sorted -> names):", sorted(np.unique(S["y"])), "->", a.label_names)
    s_tr, t_tr = S["fold"] != k, T["fold"] != k
    coral = aligners(S["X"][s_tr], S["y"][s_tr], T["X"][t_tr], T["y"][t_tr], a.shrink)["coral"]
    s_te, t_te = S["fold"] == k, T["fold"] == k
    for j, (f, t) in enumerate([(lambda X: X, "Before CORAL"), (coral, "After CORAL")]):
        h = panel(axes[j], [("BreakHis", f(S["X"][s_te]), S["y"][s_te]),
                               ("FNAC (Pap)", T["X"][t_te], T["y"][t_te])],
                  a.label_names, a.n_plot, rng, t if top else None)
    h_coral = h

    # ---- LEACE: paired FNAC, MGG vs Pap (original colour features)
    A = load(os.path.join(fd, f"{model}_{a.mgg_suffix}.pt"))
    B = load(os.path.join(fd, f"{model}_{a.pap_suffix}.pt"))
    X = np.concatenate([A["X"], B["X"]]); y = np.concatenate([A["y"], B["y"]])
    stain = np.array([0] * len(A["y"]) + [1] * len(B["y"]))
    fold = np.concatenate([A["folds"], B["folds"]])
    print(model, "LEACE labels (sorted -> names):", sorted(np.unique(y)), "->", a.label_names)
    tr, te = fold != k, fold == k                    # as stain_erasure.py
    leace = make_erasers(X[tr], stain[tr], np.random.default_rng(a.seed))["leace"]
    for j, (f, t) in enumerate([(lambda X: X, "Before LEACE"), (leace, "After LEACE")]):
        Xe = f(X[te])
        h = panel(axes[2 + j], [("MGG", Xe[stain[te] == 0], y[te][stain[te] == 0]),
                               ("Pap", Xe[stain[te] == 1], y[te][stain[te] == 1])],
                  a.label_names, a.n_plot, rng, t if top else None)
    return h_coral, h



if __name__ == "__main__":
    main()