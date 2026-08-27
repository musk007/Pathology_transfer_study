"""
PCA scatter of extracted features, coloured by class.

    # one figure per dataset, models as panels  (default)
    python features_pca.py --features_dir /l/users/roba.majzoub/scale/features

    # one figure per model, DATASETS as panels
    python features_pca.py --features_dir ... --group_by model

    # a single model across every dataset
    python features_pca.py --features_dir ... --group_by model --models uni

    # a single dataset across selected models
    python features_pca.py --features_dir ... --dataset nucls --models uni virchow

Uses the same L2 normalisation as linear_probe.load(), so what you see is what
the probe sees. Each panel title reports the variance captured by PC1+PC2 -- if
it is low (say under 15%), a 2-D scatter says very little about separability
and should not be read as evidence either way.

When panels are grouped by model, each dataset has its own class vocabulary, so
the legend goes inside each panel. When grouped by dataset the vocabulary is
shared, so a single legend is placed to the right of the grid.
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


def colours_for(classes, cmap=None):
    """tab10 up to 10 classes, tab20 beyond, so NuCLS stays legible."""
    n = max(len(classes), 2)
    name = cmap or ("tab10" if n <= 10 else "tab20")
    base = plt.get_cmap(name)
    return {c: base(i % base.N) for i, c in enumerate(classes)}


def plot_one(ax, X, y, title, cmap=None, point_size=4, panel_legend=False):
    Z = PCA(n_components=2, random_state=0).fit_transform(X)
    p = PCA(n_components=2, random_state=0).fit(X)
    var = p.explained_variance_ratio_

    classes = sorted(set(y))
    cmap_d = colours_for(classes, cmap)
    for c in classes:
        m = y == c
        ax.scatter(Z[m, 0], Z[m, 1], s=point_size, color=cmap_d[c], label=c,
                   alpha=0.5, linewidths=0)

    ax.set_title(f"{title}   ({var.sum():.0%} var)", fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])

    if panel_legend:                              # per-panel: vocab differs
        ax.legend(fontsize=5.5, markerscale=1.6, loc="best",
                  frameon=True, framealpha=0.7, borderpad=0.3,
                  handletextpad=0.2, labelspacing=0.25,
                  ncol=1 if len(classes) <= 6 else 2)
    return classes, cmap_d, var


def make_figure(title, entries, out_path, args, panel_legend):
    n = len(entries)
    ncols = min(args.ncols, n)
    nrows = int(np.ceil(n / ncols))

    # reserve a right-hand strip for the shared legend when there is one
    legend_w = 0.0 if panel_legend else 2.2
    fig, axes = plt.subplots(
        nrows, ncols,
        figsize=(3.1 * ncols + legend_w, 3.3 * nrows),
        squeeze=False)

    classes, cmap_d = [], {}
    for ax, (label, f) in zip(axes.ravel(), sorted(entries)):
        try:
            X, y = load_features(f, not args.no_normalize, args.max_n)
            classes, cmap_d, var = plot_one(ax, X, y, label, args.cmap,
                                            args.point_size, panel_legend)
            print(f"  {label:22s} n={len(y):6d} d={X.shape[1]:5d} "
                  f"PC1={var[0]:5.1%} PC2={var[1]:5.1%}")
        except Exception as e:
            ax.set_title(f"{label}\n{type(e).__name__}", fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])
            print(f"  {label:22s} FAILED: {e}")

    for ax in axes.ravel()[n:]:                   # blank unused panels
        ax.axis("off")

    fig.suptitle(title, fontsize=13)

    if panel_legend:
        fig.tight_layout(rect=[0, 0, 1, 0.96])
    else:
        # leave room on the right, then place one legend in that strip
        right = 1.0 - legend_w / (3.1 * ncols + legend_w)
        fig.tight_layout(rect=[0, 0, right, 0.96])
        if classes:
            handles = [plt.Line2D([], [], marker="o", ls="", markersize=6,
                                  color=cmap_d[c]) for c in classes]
            fig.legend(handles, classes, loc="center left",
                       bbox_to_anchor=(right + 0.01, 0.5),
                       frameon=False, fontsize=9, title="class")

    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {out_path}\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--features_dir", required=True)
    p.add_argument("--out_dir", default="pca_plots")
    p.add_argument("--group_by", choices=["dataset", "model"], default="dataset",
                   help="'dataset' -> one figure per dataset, models as panels; "
                        "'model' -> one figure per model, datasets as panels")
    p.add_argument("--dataset", nargs="+", default=None)
    p.add_argument("--models", nargs="+", default=None)
    p.add_argument("--max_n", type=int, default=5000)
    p.add_argument("--point_size", type=float, default=4)
    p.add_argument("--cmap", default=None, help="override, e.g. tab20")
    p.add_argument("--no_normalize", action="store_true")
    p.add_argument("--ncols", type=int, default=7)
    args = p.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)

    groups = {}
    for f in sorted(glob.glob(os.path.join(args.features_dir, "*.pt"))):
        stem = os.path.basename(f)[:-3]
        model, _, dataset = stem.partition("_")
        if args.dataset and dataset not in args.dataset:
            continue
        if args.models and model not in args.models:
            continue
        key, panel = ((dataset, model) if args.group_by == "dataset"
                      else (model, dataset))
        groups.setdefault(key, []).append((panel, f))

    if not groups:
        raise SystemExit("no matching feature files")

    # grouping by model mixes datasets with different class vocabularies,
    # so each panel needs its own legend
    panel_legend = args.group_by == "model"

    for key, entries in groups.items():
        print(f"{key}  ({len(entries)} panels)")
        out = os.path.join(args.out_dir, f"pca_{args.group_by}_{key}.png")
        make_figure(key, entries, out, args, panel_legend)