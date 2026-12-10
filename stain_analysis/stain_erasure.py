"""
Stain erasure (LEACE) on the paired FNAC cohort.

    pip install concept-erasure
    python stain_erasure.py --features_dir /l/users/roba.majzoub/scale/features

Question: how much of the cross-stain penalty is caused by stain information a
LINEAR probe can read? Per fold, LEACE is fitted on the pooled MGG+PAP TRAIN
features with stain labels (never on test), applied to all features, and the
stain / within-stain / cross-stain probes from stain_probe.py are rerun.

Conditions
    none   : original features (should reproduce stain_probe.py)
    leace  : linearly decodable stain removed (equal class means)
    random : one random direction removed (rank-matched control)

Reads
    stain        -> ~0.5 under leace confirms the erasure worked
    within_*     -> collateral damage to diagnosis
    cross_penalty under leace -> residual gap not explained by a linear stain offset
"""

import os
import glob
import argparse

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import balanced_accuracy_score
from concept_erasure import LeaceEraser

from stain_probe import load, fit_predict


def make_erasers(X_tr, s_tr, rng):
    e = LeaceEraser.fit(torch.from_numpy(X_tr).double(),
                        torch.from_numpy(s_tr).long())
    leace = lambda X: e(torch.from_numpy(X).double()).float().numpy()

    u = rng.standard_normal(X_tr.shape[1])
    u /= np.linalg.norm(u)
    rand = lambda X: X - (X @ u)[:, None] * u

    return {"none": lambda X: X, "leace": leace, "random": rand}


def score(Xe, lab, pat, tr_m, te_m, seed):
    if len(set(lab[tr_m])) < 2 or te_m.sum() == 0:
        return np.nan
    pred, _ = fit_predict(Xe[tr_m], lab[tr_m], pat[tr_m], Xe[te_m], seed)
    return balanced_accuracy_score(lab[te_m], pred)


def run_model(mgg_path, pap_path, seed=0):
    a, b = load(mgg_path), load(pap_path)
    assert (a["patients"] == b["patients"]).all(), "MGG/PAP rows misaligned"
    assert (a["folds"] == b["folds"]).all(), "fold assignments differ"

    X = np.concatenate([a["X"], b["X"]])
    y = np.concatenate([a["y"], b["y"]])
    stain = np.array([0] * len(a["y"]) + [1] * len(b["y"]))   # 0 MGG, 1 PAP
    pat = np.concatenate([a["patients"], b["patients"]])
    fold = np.concatenate([a["folds"], b["folds"]])
    rng = np.random.default_rng(seed)

    out = []
    for k in sorted({f for f in fold if f >= 0}):
        te, tr = fold == k, fold != k
        for cond, f in make_erasers(X[tr], stain[tr], rng).items():
            Xe = f(X)
            r = {"fold": int(k), "condition": cond,
                 "stain": score(Xe, stain, pat, tr, te, seed)}
            for s, n in ((0, "MGG"), (1, "PAP")):
                r[f"within_{n}"] = score(Xe, y, pat, tr & (stain == s),
                                         te & (stain == s), seed)
            for s, d, n in ((0, 1, "MGG2PAP"), (1, 0, "PAP2MGG")):
                r[n] = score(Xe, y, pat, tr & (stain == s), te & (stain == d), seed)
            out.append(r)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features_dir", required=True)
    ap.add_argument("--out", default="stain_erasure.csv")
    ap.add_argument("--mgg_suffix", default="fnac_paired_mgg")
    ap.add_argument("--pap_suffix", default="fnac_paired_pap")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows = []
    for mgg in sorted(glob.glob(os.path.join(args.features_dir,
                                             f"*_{args.mgg_suffix}.pt"))):
        model = os.path.basename(mgg)[:-len(f"_{args.mgg_suffix}.pt")]
        pap = os.path.join(args.features_dir, f"{model}_{args.pap_suffix}.pt")
        if not os.path.exists(pap):
            print(f"{model}: no PAP counterpart, skipping")
            continue
        try:
            rows += [{"model": model, **r} for r in run_model(mgg, pap, args.seed)]
            print(f"{model:14s} done")
        except Exception as e:
            print(f"{model:14s} FAILED: {type(e).__name__}: {e}")

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    print(f"\n-> {args.out}")

    if len(df):
        agg = df.groupby(["model", "condition"])[
            ["stain", "within_MGG", "within_PAP", "MGG2PAP", "PAP2MGG"]].mean()
        agg["cross_penalty"] = (agg[["within_MGG", "within_PAP"]].mean(axis=1)
                                - agg[["MGG2PAP", "PAP2MGG"]].mean(axis=1))
        print((agg * 100).round(1).to_string())