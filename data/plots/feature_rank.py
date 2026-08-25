"""
Feature-space diagnostics: effective rank and spectrum shape.

    python feature_rank.py --features_dir /l/users/roba.majzoub/scale/features

Why this matters. A linear probe can only use directions that carry variance.
If an encoder's features occupy 12 effective dimensions out of 1536, the probe
is fitting a near-degenerate space and a low score says as much about the
extraction as about the encoder. This is the diagnostic that would have caught
DinoBloom (weights never loaded) and CellViT (mispooled tokens) immediately.

Reported per model x dataset:
    dim          nominal feature dimension
    rank_99      PCs needed for 99% of variance
    eff_rank     exp(entropy of the normalised eigenvalue spectrum);
                 a scale-free "how many directions are really used"
    pc1          fraction of variance in the top component
    n_dup        exactly duplicated feature vectors
    const_dim    dimensions with zero variance

Read eff_rank relative to other models on the SAME dataset, not in absolute
terms -- it depends on n and on task structure as well as on the encoder.
"""

import os
import glob
import argparse
 
import numpy as np
import pandas as pd
import torch
 
 
def diagnose(path, normalize=True, max_n=20000, seed=0):
    d = torch.load(path, map_location="cpu")
    X = d.get("features", d.get("image_features")).float()
    if normalize:
        X = torch.nn.functional.normalize(X, dim=-1)
    X = X.numpy().astype(np.float64)
    n_labels = len(d["labels"])
 
    row = {"n": X.shape[0], "n_labels": n_labels, "dim": X.shape[1],
           "shape_ok": X.shape[0] == n_labels}
 
    if max_n and X.shape[0] > max_n:          # spectrum is stable well below n
        rng = np.random.default_rng(seed)
        X = X[rng.choice(X.shape[0], max_n, replace=False)]
 
    # record AFTER subsampling: this is what the decomposition actually saw,
    # and it is what bounds the achievable rank
    row["n_used"] = X.shape[0]
    row["rank_capped"] = row["n_used"] < row["dim"]
    cap = min(row["n_used"], row["dim"]) - 1
 
    # duplicates and dead dimensions
    row["n_dup"] = int(X.shape[0] - np.unique(X, axis=0).shape[0])
    sd = X.std(axis=0)
    row["const_dim"] = int((sd < 1e-8).sum())
 
    # eigenvalues of the covariance, via SVD of the centred matrix
    Xc = X - X.mean(axis=0, keepdims=True)
    s = np.linalg.svd(Xc, compute_uv=False)
    ev = s ** 2
    total = ev.sum()
 
    if total <= 0:                            # degenerate: no variance at all
        row.update(rank_99=0, eff_rank=0.0, pc1=np.nan, pc1_10=np.nan,
                   eff_frac=0.0, eff_frac_capped=0.0)
        return row
 
    p = ev / total
    row["pc1"] = float(p[0])
    row["pc1_10"] = float(p[:10].sum())
    row["rank_99"] = int(np.searchsorted(np.cumsum(p), 0.99) + 1)
 
    # effective rank = exp(Shannon entropy of the spectrum)  [Roy & Vetterli 2007]
    nz = p[p > 0]
    row["eff_rank"] = float(np.exp(-(nz * np.log(nz)).sum()))
 
    row["eff_frac"] = row["eff_rank"] / row["dim"]          # backwards compat
    row["eff_frac_capped"] = row["eff_rank"] / cap
    return row
 
 
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features_dir", required=True)
    ap.add_argument("--out", default="feature_rank.csv")
    ap.add_argument("--max_n", type=int, default=20000)
    ap.add_argument("--no_normalize", action="store_true")
    args = ap.parse_args()
 
    rows = []
    for f in sorted(glob.glob(os.path.join(args.features_dir, "*.pt"))):
        stem = os.path.basename(f)[:-3]
        model, _, dataset = stem.partition("_")
        try:
            r = diagnose(f, not args.no_normalize, args.max_n)
        except Exception as e:
            print(f"{stem:45s} FAILED: {type(e).__name__}: {e}")
            continue
        rows.append({"model": model, "dataset": dataset, **r})
        flag = "" if r["shape_ok"] else "  <-- SHAPE MISMATCH"
        cap_flag = " *" if r["rank_capped"] else ""
        print(f"{model:14s} {dataset:22s} dim={r['dim']:5d} "
              f"eff_rank={r['eff_rank']:7.1f} "
              f"({r['eff_frac_capped']:5.1%}{cap_flag})  "
              f"rank99={r['rank_99']:5d}  pc1={r['pc1']:5.1%}  "
              f"dup={r['n_dup']:4d}{flag}")
 
    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
 
    print(f"\n-> {args.out}")
    if len(df):
        n_capped = int(df["rank_capped"].sum())
        if n_capped:
            print(f"\n* {n_capped}/{len(df)} rows have n_used < dim; rank there "
                  "is sample-limited (accounted for in the denominator).")
 
        print("\neffective rank as a fraction of ACHIEVABLE rank "
              "(rows = model, cols = dataset):")
        piv = df.pivot_table(index="model", columns="dataset",
                             values="eff_frac_capped")
        print((piv * 100).round(1).to_string())
 
        bad = df[~df["shape_ok"]]
        if len(bad):
            print("\nSHAPE MISMATCHES (features vs labels) -- re-extract these:")
            print(bad[["model", "dataset", "n", "n_labels"]].to_string(index=False))
 
        # a model whose fraction is an order of magnitude below its peers on the
        # same dataset is far more likely broken than merely weak
        print("\nlowest eff_frac_capped per dataset:")
        print(df.loc[df.groupby("dataset")["eff_frac_capped"].idxmin(),
                     ["dataset", "model", "eff_frac_capped", "n_used", "dim"]]
              .to_string(index=False))
 