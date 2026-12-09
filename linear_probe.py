import os
import glob
import argparse
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import balanced_accuracy_score, f1_score
from tqdm import tqdm
import re
from bootstrap import bootstrap_ci


# use it to determine the best regularizatioon strength per encoder 
# (smaller is stronger regularization, and larger is weaker regularization)
C_GRID = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1e3, 1e4]      # same grid for every encoder


INST_RE = re.compile(r"^(.*)_inst\d+\.png$")


def _derive_groups(paths):
    """Nucleus crops are named <source_patch>_inst<id>.png -> group by patch."""
    m = [INST_RE.match(os.path.basename(p)) for p in paths]
    return np.array([x.group(1) for x in m]) if all(m) else None


def load(path, normalize=True):
    d = torch.load(path, map_location="cpu")
    X = d.get("features", d.get("image_features")).float()
    if normalize and not str(d.get("feature_type", "")).startswith("handcrafted"):
        X = torch.nn.functional.normalize(X, dim=-1)
    X = X.numpy()
    paths = np.array([str(p) for p in d.get("image_paths", [""] * len(X))])
    # Prefer explicit grouping variable (e.g. site for FNAC)
    if "groups" in d and any(str(g) not in ("", "nan") for g in d["groups"]):
        groups = np.array([str(g) for g in d["groups"]])
    else:
        groups = np.array([str(p) for p in d.get("patients", [""] * len(X))])

    # PanNuke has no patient ids, but nuclei from one patch must not split
    if not any(g not in ("", "nan") for g in groups):
        derived = _derive_groups(paths)
        if derived is not None:
            groups = derived

    return {
        "X": X,
        "y": np.array([str(l) for l in d["labels"]]),
        "groups": groups,
        "splits": np.array([str(s) for s in d.get("splits", [""] * len(X))]),
        "folds": np.array(d.get("folds", [-1] * len(X))),
    }
 
 
def inner_cv(groups, n_splits=4, seed=0):
    """Patient-wise when patient ids exist, plain stratified otherwise."""
    if len(set(groups)) >= n_splits and any(g not in ("", "nan") for g in groups):
        return StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

MIN_PER_FOLD = 20                              # fixed before any FoV probe was run
# FOV_RE = re.compile(r"_fov_.*\d+um$")          # rule applies to the scale datasets only
FOV_RE = re.compile(r"_fov_.*\d+um$|^nucls$")   # rule applies to the scale datasets only


def filter_rare_classes(d, min_per_fold=MIN_PER_FOLD, seed=0):
    """Keep classes with >= min_per_fold instances in EVERY test fold.

    The partition is fixed first (official folds, fold splits, or the same
    5-fold CV evaluate() would generate on the full data), then rare-class rows
    are removed from it, so filtering never changes which fold a row is in.
    The partition is the same at every FoV, so the kept classes are too.
    Datasets with an official test split keep it; the rule is then applied
    to the test set only.
    """
    if (d["folds"] >= 0).any():
        fold = d["folds"].copy()
    elif len(set(d["splits"])) and all(re.fullmatch(r"fold\d+", s) for s in set(d["splits"])):
        fold = np.array([int(s[4:]) for s in d["splits"]])
    elif (d["splits"] == "test").any():        # official split: apply the rule to the test set
        te = d["splits"] == "test"
        kept = sorted(str(c) for c in set(d["y"]) if ((d["y"] == c) & te).sum() >= min_per_fold)
        m = np.isin(d["y"], kept)
        out = {k: v[m] for k, v in d.items()}  # folds stay -1 -> evaluate keeps the official split
        print(f"  test-split rule (>= {min_per_fold} in test): kept {kept}; "
              f"dropped {sorted(set(d['y']) - set(kept))}; {int((~m).sum())} rows removed")
        return out, kept
    else:                                      # generated CV, materialised here
        fold = np.full(len(d["y"]), -1)
        cv = inner_cv(d["groups"], n_splits=5, seed=0)
        arg = (d["X"], d["y"], d["groups"]) if isinstance(cv, StratifiedGroupKFold) \
            else (d["X"], d["y"])
        for k, (_, te) in enumerate(cv.split(*arg)):
            fold[te] = k

    ks = sorted(set(fold[fold >= 0]))
    kept = sorted(str(c) for c in set(d["y"])
                  if min(((d["y"] == c) & (fold == k)).sum() for k in ks) >= min_per_fold)
    m = np.isin(d["y"], kept)
    out = {k: v[m] for k, v in d.items()}
    out["folds"] = fold[m]                     # evaluate() then takes the fold branch
    print(f"  per-fold rule (>= {min_per_fold} in every fold): kept {kept}; "
          f"dropped {sorted(set(d['y']) - set(kept))}; {int((~m).sum())} rows removed")
    return out, kept

def probe(X_tr, y_tr, g_tr, X_te, y_te, g_te=None, seed=0, max_search_n=53000):
    pipe = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=20000, tol=1e-3, class_weight="balanced"),
    )

    # tune C on a subsample when the training set is very large
    if max_search_n and len(y_tr) > max_search_n:
        rng = np.random.RandomState(seed)
        sub = rng.choice(len(y_tr), max_search_n, replace=False)
        Xs, ys, gs = X_tr[sub], y_tr[sub], g_tr[sub]
    else:
        Xs, ys, gs = X_tr, y_tr, g_tr

    cv = inner_cv(gs, seed=seed)
    search = GridSearchCV(pipe, {"logisticregression__C": C_GRID}, cv=cv,
                          scoring="balanced_accuracy", n_jobs=4, verbose=0)
    fit_kwargs = {"groups": gs} if isinstance(cv, StratifiedGroupKFold) else {}
    search.fit(Xs, ys, **fit_kwargs)

    # refit once on the FULL training set at the chosen C
    best_C = search.best_params_["logisticregression__C"]
    pipe.set_params(logisticregression__C=best_C)
    pipe.fit(X_tr, y_tr)

    pred = pipe.predict(X_te)
    ci = bootstrap_ci(y_te, pred, g_te, n_boot=1000, seed=seed)
    return {
        **ci,
        # "balanced_acc": balanced_accuracy_score(y_te, pred),
        # "macro_f1": f1_score(y_te, pred, average="macro"),
        "best_C": best_C,
        "n_train": len(y_tr),
        "n_search": len(ys),
        "n_test": len(y_te),
        "n_classes_test": len(set(y_te)),
        "n_classes_train": len(set(y_tr)),
        "missing_in_test": ";".join(sorted(set(y_tr) - set(y_te))),
    }


def evaluate(path, seed=0):
    """One row per fold (fold datasets) or one row total (split datasets)."""
    d = load(path)
    name = os.path.basename(path).replace(".pt", "")
    model, dataset = name.split("_", 1)
    kept = None
    if MIN_PER_FOLD and FOV_RE.search(dataset):
        d, kept = filter_rare_classes(d)
    rows = []
 
    if (d["folds"] >= 0).any():                       # breakhis, databiox, helmholtz
        for k in sorted(set(d["folds"][d["folds"] >= 0])):
            te = d["folds"] == k
            tr = ~te
            r = probe(d["X"][tr], d["y"][tr], d["groups"][tr],
                      d["X"][te], d["y"][te], d["groups"][te], seed)
            print(f"n_classes_test : {r['n_classes_test']}")
            print(f"n_classes_train : {r['n_classes_train']}")
            print(f"missing_in_test : {r['missing_in_test']}")
            rows.append({"model": model, "dataset": dataset, "fold": int(k), **r})
            print(f"  fold {k}: bal_acc {r['balanced_acc']:.3f} (C={r['best_C']})")
    
    elif len(set(d["splits"])) and all(re.fullmatch(r"fold\d+", s) for s in set(d["splits"])):   # pannuke
        for f in sorted(set(d["splits"])):
            te = d["splits"] == f
            tr = ~te
            r = probe(d["X"][tr], d["y"][tr], d["groups"][tr],
                      d["X"][te], d["y"][te], d["groups"][te], seed)
            print(f"n_classes_test : {r['n_classes_test']}")
            print(f"n_classes_train : {r['n_classes_train']}")
            print(f"missing_in_test : {r['missing_in_test']}")
            rows.append({"model": model, "dataset": dataset,
                         "fold": int(f.replace("fold", "")), **r})
            print(f"  {f}: bal_acc {r['balanced_acc']:.3f} (C={r['best_C']})")

    elif (d["splits"] == "test").any():                # acevedo, wbc_attr, lld
        tr = np.isin(d["splits"], ["train", "val"])
        te = d["splits"] == "test"
        r = probe(d["X"][tr], d["y"][tr], d["groups"][tr],
                      d["X"][te], d["y"][te], d["groups"][te], seed)
        print(f"n_classes_test : {r['n_classes_test']}")
        print(f"n_classes_train : {r['n_classes_train']}")
        print(f"missing_in_test : {r['missing_in_test']}")
        rows.append({"model": model, "dataset": dataset, "fold": -1, **r})
        print(f"  test: bal_acc {r['balanced_acc']:.3f} (C={r['best_C']})")

    
 
    else:                                              # no split -> 5-fold CV
        cv = inner_cv(d["groups"], n_splits=5, seed=0)
        arg = (d["X"], d["y"], d["groups"]) if isinstance(cv, StratifiedGroupKFold) \
            else (d["X"], d["y"])
        for k, (tr, te) in enumerate(cv.split(*arg)):
            r = probe(d["X"][tr], d["y"][tr], d["groups"][tr],
                      d["X"][te], d["y"][te], d["groups"][te], seed)
            print(f"n_classes_test : {r['n_classes_test']}")
            print(f"n_classes_train : {r['n_classes_train']}")
            print(f"missing_in_test : {r['missing_in_test']}")
            rows.append({"model": model, "dataset": dataset, "fold": k, **r})
            print(f"  fold {k}: bal_acc {r['balanced_acc']:.3f} (C={r['best_C']})")

    if kept is not None:
        for r in rows:
            r["classes_kept"] = ";".join(kept)
    return rows
 
 
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--features_dir", required=True)
    p.add_argument("--out_dir", default="probe_results")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
 
    os.makedirs(args.out_dir, exist_ok=True)
    rows = []
    for path in tqdm(sorted(glob.glob(os.path.join(args.features_dir, "*.pt")))):
        name = os.path.basename(path).replace(".pt", "")
        out_file = os.path.join(args.out_dir, f"{name}.csv")

        if os.path.isfile(out_file):
            print(f"skipping {name}, already probed")
            rows.extend(pd.read_csv(out_file).to_dict("records"))
            continue

        print(f"probing {name}")
        try:
            r = evaluate(path, args.seed)
            pd.DataFrame(r).to_csv(out_file, index=False)
            rows.extend(r)
        except Exception as e:
            print(f"  FAILED: {type(e).__name__}: {e}")

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(args.out_dir, "all_results.csv"), index=False)