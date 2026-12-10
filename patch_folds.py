"""
Write the folds from a regenerated CSV into already-extracted feature files,
so a fold fix does not require re-extracting features.

    python patch_folds.py \
        --csv /l/users/roba.majzoub/scale/preprocessed/nucls.csv \
        --pt  /l/users/roba.majzoub/scale/features/*_nucls.pt \
              /l/users/roba.majzoub/scale/handCrafted/handcrafted_nucls.pt

Rows are matched by absolute image path; if the crop folder moved since
extraction, by file name instead (only when every file name is unique).
Every match is checked against the class label stored in the feature file.
The original file is kept as <name>.pt.bak. Refuses to write if any row is
unmatched, any label disagrees, or every fold would still be -1.
"""

import os
import shutil
import argparse

import numpy as np
import pandas as pd
import torch

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)
ap.add_argument("--pt", nargs="+", required=True)
args = ap.parse_args()

csv = pd.read_csv(args.csv)
csv["image"] = csv["image"].astype(str)
csv["base"] = csv["image"].map(os.path.basename)
by_path = csv.set_index("image")[["fold", "class"]]
base_unique = not csv["base"].duplicated().any()
by_base = csv.set_index("base")[["fold", "class"]] if base_unique else None
print(f"{args.csv}: {len(csv)} rows, folds {sorted(csv['fold'].unique())}, "
      f"file names unique: {base_unique}")

for path in args.pt:
    name = os.path.basename(path)
    d = torch.load(path, map_location="cpu")
    paths = [str(p) for p in d["image_paths"]]
    labels = np.array([str(l) for l in d["labels"]])

    if all(p in by_path.index for p in paths):
        ref, keys, how = by_path, paths, "path"
    elif by_base is not None:
        keys = [os.path.basename(p) for p in paths]
        if len(set(keys)) != len(keys):
            print(f"SKIP {name}: duplicate file names in the feature file")
            continue
        missing = sum(k not in by_base.index for k in keys)
        if missing:
            print(f"SKIP {name}: {missing}/{len(keys)} file names not in csv")
            continue
        ref, how = by_base, "file name"
    else:
        print(f"SKIP {name}: paths differ and csv file names are not unique")
        continue

    m = ref.loc[keys]
    wrong = int((m["class"].astype(str).values != labels).sum())
    if wrong:
        print(f"SKIP {name}: {wrong} rows matched to a different class")
        continue
    new = m["fold"].astype(int).values
    if (new < 0).all():
        print(f"SKIP {name}: every fold is -1 in the csv")
        continue

    old = np.asarray(d.get("folds", [-1] * len(paths)))
    shutil.copy2(path, path + ".bak")
    d["folds"] = new.tolist()
    torch.save(d, path)
    print(f"{name:32s} matched by {how}; {int((old != new).sum()):6d} rows changed; "
          f"per fold {np.bincount(new[new >= 0]).tolist()}, fold -1: {int((new < 0).sum())}")