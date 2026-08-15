"""
Percentile bootstrap confidence intervals for probe metrics.

Drop into linear_probe.py (or import from it) and call inside probe():

    ci = bootstrap_ci(y_te, pred, g_te)
    return {..., **ci}

WHAT IT MEASURES. Test-set sampling uncertainty only: how much the reported
number would move if a different sample of patients had been enrolled. It does
NOT capture variability from the training draw, the C search, or the model fit.
For datasets evaluated over folds, the across-fold standard deviation captures
those and should be reported alongside; for datasets with a single official
test split, this is the only uncertainty estimate available and is what
replaces an ad-hoc CV.

CLUSTER BOOTSTRAP. When patient identifiers exist, whole patients are resampled
rather than rows. Cells from one patient are correlated, so resampling rows
would treat 200 cells from one donor as 200 independent observations and give
an interval several times too narrow.

The metrics are recomputed from integer-coded label counts rather than by
calling sklearn per draw, which makes 1000 resamples of a 50k-row test set take
well under a second.
"""

import numpy as np


def _encode(y_true, y_pred):
    """Map string labels to a shared integer code space."""
    classes = np.unique(np.concatenate([y_true, y_pred]))
    idx = {c: i for i, c in enumerate(classes)}
    yt = np.fromiter((idx[v] for v in y_true), dtype=np.int64, count=len(y_true))
    yp = np.fromiter((idx[v] for v in y_pred), dtype=np.int64, count=len(y_pred))
    return yt, yp, len(classes)


def _metrics(yt, yp, k):
    """(balanced accuracy, macro F1) from integer-coded labels."""
    hit = yt == yp
    tp = np.bincount(yt[hit], minlength=k).astype(np.float64)
    n_true = np.bincount(yt, minlength=k).astype(np.float64)
    n_pred = np.bincount(yp, minlength=k).astype(np.float64)

    # balanced accuracy: mean recall over classes present in y_true
    present = n_true > 0
    ba = (tp[present] / n_true[present]).mean() if present.any() else np.nan

    # macro F1 over classes present in y_true or y_pred (sklearn's convention)
    used = (n_true + n_pred) > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        prec = np.where(n_pred > 0, tp / np.maximum(n_pred, 1), 0.0)
        rec = np.where(n_true > 0, tp / np.maximum(n_true, 1), 0.0)
        f1 = np.where((prec + rec) > 0, 2 * prec * rec / np.maximum(prec + rec, 1e-12), 0.0)
    mf1 = f1[used].mean() if used.any() else np.nan
    return ba, mf1


def bootstrap_ci(y_true, y_pred, groups=None, n_boot=1000, seed=0, alpha=0.05):
    """
    Returns dict with balanced-accuracy and macro-F1 percentile intervals, the
    resampling unit actually used, and how often a class vanished from a draw.

    groups : patient ids aligned with y_true. Whole patients are resampled when
             there are more than one distinct, non-empty id.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    yt, yp, k = _encode(y_true, y_pred)
    n = len(yt)
    rng = np.random.default_rng(seed)

    # decide the resampling unit
    unit = "row"
    if groups is not None:
        g = np.asarray([str(x) for x in groups])
        real = ~np.isin(g, ["", "nan", "None"])
        if real.all() and len(np.unique(g)) > 1:
            uniq, gidx = np.unique(g, return_inverse=True)
            rows_of = [np.flatnonzero(gidx == i) for i in range(len(uniq))]
            unit = "patient"

    n_class_full = len(np.unique(yt))
    bas, f1s, dropped = np.empty(n_boot), np.empty(n_boot), 0

    for b in range(n_boot):
        if unit == "patient":
            pick = rng.integers(0, len(rows_of), len(rows_of))
            idx = np.concatenate([rows_of[i] for i in pick])
        else:
            idx = rng.integers(0, n, n)

        bas[b], f1s[b] = _metrics(yt[idx], yp[idx], k)
        dropped += len(np.unique(yt[idx])) < n_class_full

    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    ba_pt, f1_pt = _metrics(yt, yp, k)
    return {
        "balanced_acc": ba_pt,
        "macro_f1": f1_pt,
        "ba_lo": float(np.nanpercentile(bas, lo)),
        "ba_hi": float(np.nanpercentile(bas, hi)),
        "ba_se": float(np.nanstd(bas)),
        "f1_lo": float(np.nanpercentile(f1s, lo)),
        "f1_hi": float(np.nanpercentile(f1s, hi)),
        "boot_unit": unit,
        "n_boot_units": len(rows_of) if unit == "patient" else n,
        "boot_class_dropout": dropped / n_boot,
    }