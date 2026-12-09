"""
Paired-stain test: does the nuclear stain change what the representation
supports?

    python stain_paired_test.py --features_dir /l/users/roba.majzoub/scale/features

WHY THIS DESIGN. The paired FNAC subsets contain the same patients, the same
cells, count-matched per class, under one fold assignment shared by both
stains. So the comparison is genuinely paired at the patient level: every
patient contributes an MGG accuracy and a PAP accuracy, and the difference
between them is attributable to the stain alone.

Comparing the two column means in the main table would throw that pairing away
and test the wrong thing -- it would ask whether two independent samples differ,
when in fact they are the same patients measured twice.

PROCEDURE, per encoder
  1. Leave-one-fold-out within each stain separately, so every patch is
     predicted exactly once by a probe that never saw its patient.
  2. Per patient, accuracy = fraction of that patient's patches classified
     correctly, computed separately for MGG and for PAP.
  3. delta(p) = acc_MGG(p) - acc_PAP(p).
  4. Wilcoxon signed-rank on {delta(p)} (no normality assumption, and the
     deltas are paired), plus a percentile bootstrap CI on the mean delta
     obtained by resampling patients.

ACROSS ENCODERS. The per-encoder mean deltas are themselves tested against
zero, which is the statistic that supports or refutes "stain is not the
bottleneck". A handful of encoders showing an effect in opposite directions is
evidence of noise, not of a stain effect.

Accuracy per patient rather than balanced accuracy: most FNAC patients carry a
single diagnostic class, so per-patient balanced accuracy is undefined for
them.
"""

import os
import glob
import argparse

import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

C_GRID = [1e-3, 1e-2, 1e-1, 1, 10, 100, 1e3]


def load(path, normalize=True):
    d = torch.load(path, map_location="cpu")
    X = d.get("features", d.get("image_features")).float()
    if normalize and not str(d.get("feature_type", "")).startswith("handcrafted"):
        X = torch.nn.functional.normalize(X, dim=-1)
    X = X.numpy()
    if X.shape[0] != len(d["labels"]):
        raise ValueError(f"{X.shape[0]} features vs {len(d['labels'])} labels")
    return {
        "X": X,
        "y": np.array([str(v) for v in d["labels"]]),
        "patient": np.array([str(v) for v in d.get("patients", [""] * len(X))]),
        "fold": np.asarray(d.get("folds", [-1] * len(X))),
    }


def oof_correct(d, seed=0):
    """
    Out-of-fold correctness per patch: leave-one-fold-out, so each patch is
    predicted once by a probe fitted without its patient.
    """
    correct = np.zeros(len(d["y"]), dtype=bool)
    folds = sorted({f for f in d["fold"] if f >= 0})
    if not folds:
        raise ValueError("no folds in payload")

    m = pd.DataFrame({"p": d["patient"], "f": d["fold"]}).groupby("p")["f"].nunique()
    assert (m == 1).all(), f"patients split across folds: {list(m[m>1].index)}"

    for k in folds:
        te = d["fold"] == k
        tr = ~te
        pipe = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=20000, tol=1e-3, class_weight="balanced"),
        )
        g_tr = d["patient"][tr]
        if len(set(g_tr)) > 4 and len(set(d["y"][tr])) > 1:
            cv = StratifiedGroupKFold(n_splits=4, shuffle=True, random_state=seed)
            gs = GridSearchCV(pipe, {"logisticregression__C": C_GRID}, cv=cv,
                              scoring="balanced_accuracy", n_jobs=4)
            gs.fit(d["X"][tr], d["y"][tr], groups=g_tr)
            pipe.set_params(
                logisticregression__C=gs.best_params_["logisticregression__C"])
        else:
            print(f"    note: fold {k}, no C search "
                    f"({len(set(g_tr))} patients, {len(set(d['y'][tr]))} classes)")
        pipe.fit(d["X"][tr], d["y"][tr])
        correct[te] = pipe.predict(d["X"][te]) == d["y"][te]
    return correct


def per_patient_accuracy(d, correct):
    return (pd.DataFrame({"patient": d["patient"], "correct": correct})
            .groupby("patient")["correct"].agg(["mean", "size"])
            .rename(columns={"mean": "acc", "size": "n"}))


def paired_stats(delta, n_boot=10000, seed=0):
    """Wilcoxon signed-rank against 0, plus a bootstrap CI on the mean."""
    delta = np.asarray(delta, dtype=float)
    out = {"n": len(delta), "n_zero": int((delta == 0).sum()),
        "mean_delta": float(delta.mean()),
        "median_delta": float(np.median(delta))}

    nz = delta[delta != 0]
    if len(nz) >= 5:
        stat, p = wilcoxon(delta, zero_method="wilcox", alternative="two-sided")
        out["wilcoxon_p"] = float(p)
    else:                                   # too few non-ties to test
        out["wilcoxon_p"] = np.nan

    rng = np.random.default_rng(seed)
    boots = delta[rng.integers(0, len(delta), (n_boot, len(delta)))].mean(axis=1)
    out["ci_lo"] = float(np.percentile(boots, 2.5))
    out["ci_hi"] = float(np.percentile(boots, 97.5))
    out["n_favour_mgg"] = int((delta > 0).sum())
    out["n_favour_pap"] = int((delta < 0).sum())
    return out


def run_model(mgg_path, pap_path, seed=0):
    a, b = load(mgg_path), load(pap_path)
    acc_a = per_patient_accuracy(a, oof_correct(a, seed))
    acc_b = per_patient_accuracy(b, oof_correct(b, seed))

    j = acc_a.join(acc_b, lsuffix="_mgg", rsuffix="_pap", how="inner")
    if j.empty:
        raise ValueError("no patients shared between the two stains")
    n_shared, n_a, n_b = len(j), len(acc_a), len(acc_b)
    if n_shared < min(n_a, n_b):
        print(f"  warning: {n_shared} shared patients from {n_a} MGG / {n_b} PAP")

    delta = (j["acc_mgg"] - j["acc_pap"]).values
    stats = paired_stats(delta, seed=seed)
    stats.update(acc_mgg=float(j["acc_mgg"].mean()),
                 acc_pap=float(j["acc_pap"].mean()))
    return stats, j


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--features_dir", required=True)
    ap.add_argument("--out", default="stain_paired_test.csv")
    ap.add_argument("--patient_out", default="probe_results/stain_paired_per_patient.csv")
    ap.add_argument("--mgg_suffix", default="fnac_paired_mgg")
    ap.add_argument("--pap_suffix", default="fnac_paired_pap")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rows, per_patient = [], []
    for mgg in sorted(glob.glob(os.path.join(args.features_dir,
                                             f"*_{args.mgg_suffix}.pt"))):
        model = os.path.basename(mgg)[:-len(f"_{args.mgg_suffix}.pt")]
        pap = os.path.join(args.features_dir, f"{model}_{args.pap_suffix}.pt")
        if not os.path.exists(pap):
            print(f"{model:14s} no PAP counterpart, skipping")
            continue
        try:
            st, j = run_model(mgg, pap, args.seed)
        except Exception as e:
            print(f"{model:14s} FAILED: {type(e).__name__}: {e}")
            continue

        rows.append({"model": model, **st})
        j = j.reset_index(); j["model"] = model
        per_patient.append(j)
        print(f"{model:14s} MGG {st['acc_mgg']:.3f}  PAP {st['acc_pap']:.3f}  "
              f"delta {st['mean_delta']:+.3f} "
              f"[{st['ci_lo']:+.3f}, {st['ci_hi']:+.3f}]  "
              f"p={st['wilcoxon_p']:.3f}  "
              f"({st['n_favour_mgg']}/{st['n']} patients favour MGG)")

    df = pd.DataFrame(rows)
    df.to_csv(args.out, index=False)
    if per_patient:
        pd.concat(per_patient).to_csv(args.patient_out, index=False)

    if len(df):
        print("\n" + "=" * 68)
        print("ACROSS ENCODERS: are the per-encoder deltas consistently non-zero?")
        agg = paired_stats(df["mean_delta"].values, seed=args.seed)
        print(f"  encoders                : {agg['n']}")
        print(f"  mean of per-encoder delta: {agg['mean_delta']:+.4f} "
              f"[{agg['ci_lo']:+.4f}, {agg['ci_hi']:+.4f}]")
        spans_zero = ((df["ci_lo"] < 0) & (df["ci_hi"] > 0)).sum()
        print(f"  encoders whose CI spans zero: {spans_zero}/{len(df)}")
        print(f"  direction               : {agg['n_favour_mgg']} favour MGG, "
              f"{agg['n_favour_pap']} favour PAP")
        sig = df["wilcoxon_p"] < 0.05
        print(f"  encoders individually significant at 0.05: {int(sig.sum())}/{len(df)}"
              f"   (expected ~{0.05*len(df):.1f} by chance)")
        print(f"\n-> {args.out}, {args.patient_out}")