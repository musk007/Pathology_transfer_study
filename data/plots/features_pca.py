"""
PCA scatter of extracted features, coloured by class.

    # one grid per dataset, all models side by side
    python features_pca.py --features_dir /l/users/roba.majzoub/scale/features

    # a single file
    python features_pca.py --features_dir ... --dataset nucls --models uni virchow

python features_pca.py --features_dir /l/users/roba.majzoub/scale/features
python features_pca.py --features_dir ... --dataset nucls
python features_pca.py --features_dir ... --dataset fnac_paired_mgg --models uni virchow dinobloom


Uses the same L2 normalisation as linear_probe.load(), so what you see is what
the probe sees. Prints the variance explained by PC1/PC2 -- if it is low (say
under 15%), a 2-D scatter says very little about separability and should not be
read as evidence either way.
"""

import os
import glob
import argparse

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


def load_features(path, normalize=True, max_n=5000, seed=0):
    d = torch.load(path, map_location="cpu")
    X = d.get("features", d.get("image_features")).float()
    if normalize:
        X = torch.nn.functional.normalize(X, dim=-1)
    X = X.numpy()
    y = np.array([str(l) for l in d["labels"]])

    if len(y) != X.shape[0]:                      # catches pooling bugs early
        raise ValueError(f"{os.path.basename(path)}: {X.shape[0]} features "
                         f"but {len(y)} labels")

    if max_n and len(y) > max_n:                  # subsample for legibility
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(y), max_n, replace=False)
        X, y = X[idx], y[idx]
    return X, y


def plot_one(ax, X, y, title, cmap="tab10", point_size=4):
    p = PCA(n_components=2, random_state=0)
    Z = p.fit_transform(X)
    var = p.explained_variance_ratio_

    classes = sorted(set(y))
    colours = plt.get_cmap(cmap)(np.linspace(0, 1, max(len(classes), 2)))
    for c, col in zip(classes, colours):
        m = y == c
        ax.scatter(Z[m, 0], Z[m, 1], s=point_size, color=col, label=c,
                   alpha=0.5, linewidths=0)

    ax.set_title(f"{title}\nPC1+PC2 = {var.sum():.1%} var", fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])
    return classes, var


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--features_dir", required=True)
    p.add_argument("--out_dir", default="pca_plots")
    p.add_argument("--dataset", default=None,
                   help="dataset suffix, e.g. nucls, pannuke, fnac_paired_mgg")
    p.add_argument("--models", nargs="+", default=None)
    p.add_argument("--max_n", type=int, default=5000)
    p.add_argument("--no_normalize", action="store_true")
    p.add_argument("--ncols", type=int, default=4)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    # group files by dataset: <model>_<dataset>.pt
    files = sorted(glob.glob(os.path.join(args.features_dir, "*.pt")))
    by_dataset = {}
    for f in files:
        stem = os.path.basename(f)[:-3]
        model, _, dataset = stem.partition("_")
        if args.dataset and dataset != args.dataset:
            continue
        if args.models and model not in args.models:
            continue
        by_dataset.setdefault(dataset, []).append((model, f))

    if not by_dataset:
        raise SystemExit("no matching feature files")

    for dataset, entries in by_dataset.items():
        n = len(entries)
        ncols = min(args.ncols, n)
        nrows = int(np.ceil(n / ncols))
        fig, axes = plt.subplots(nrows, ncols,
                                 figsize=(3.2 * ncols, 3.4 * nrows),
                                 squeeze=False)

        classes = []
        for ax, (model, f) in zip(axes.ravel(), sorted(entries)):
            try:
                X, y = load_features(f, not args.no_normalize, args.max_n)
                classes, var = plot_one(ax, X, y, model)
                print(f"{dataset:22s} {model:14s} "
                      f"n={len(y):6d} d={X.shape[1]:5d} "
                      f"PC1={var[0]:.1%} PC2={var[1]:.1%}")
            except Exception as e:
                ax.set_title(f"{model}\n{type(e).__name__}", fontsize=8)
                ax.set_xticks([]); ax.set_yticks([])
                print(f"{dataset:22s} {model:14s} FAILED: {e}")

        for ax in axes.ravel()[n:]:               # blank the unused panels
            ax.axis("off")

        if classes:
            handles = [plt.Line2D([], [], marker="o", ls="", markersize=5,
                                  color=c) for c in
                       plt.get_cmap("tab10")(np.linspace(0, 1, max(len(classes), 2)))]
            fig.legend(handles, classes, loc="lower center", ncol=min(len(classes), 6),
                       frameon=False, fontsize=8,
                       bbox_to_anchor=(0.5, -0.02))

        fig.suptitle(dataset, fontsize=12)
        fig.tight_layout(rect=[0, 0.03, 1, 0.97])
        out = os.path.join(args.out_dir, f"pca_{dataset}.png")
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  -> {out}\n")