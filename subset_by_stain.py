"""Write stain-specific subsets of existing feature files (no re-extraction).

    python subset_by_stain.py --csv .../preprocessed/fnac.csv   --stain PAP --old fnac   --new fnac_pap   --pt .../features/*_fnac.pt
    python subset_by_stain.py --csv .../preprocessed/fnac_h.csv --stain PAP --old fnac_h --new fnac_pap_h --pt .../features/*_fnac_h.pt
"""
import os, argparse
import numpy as np, pandas as pd, torch

ap = argparse.ArgumentParser()
ap.add_argument("--csv", required=True)        # must match the image paths in the .pt files
ap.add_argument("--stain", default="PAP")
ap.add_argument("--old", required=True)        # dataset key in the file name, e.g. fnac
ap.add_argument("--new", required=True)        # new key, e.g. fnac_pap
ap.add_argument("--pt", nargs="+", required=True)
a = ap.parse_args()

stain_of = pd.read_csv(a.csv).set_index("image")["stain"].astype(str).to_dict()

for path in a.pt:
    name = os.path.basename(path)
    if not name.endswith(f"_{a.old}.pt"):
        continue                                # skips e.g. *_fnac_h.pt when --old fnac
    d = torch.load(path, map_location="cpu")
    paths = [str(p) for p in d["image_paths"]]
    missing = sum(p not in stain_of for p in paths)
    if missing:
        print(f"SKIP {name}: {missing}/{len(paths)} paths not in csv"); continue

    m = np.array([stain_of[p] == a.stain for p in paths])
    n, idx = len(paths), np.flatnonzero(m)
    out = {}
    for k, v in d.items():
        if torch.is_tensor(v) and v.shape[0] == n:
            out[k] = v[idx]
        elif isinstance(v, (list, tuple)) and len(v) == n:
            out[k] = [v[i] for i in idx]
        else:
            out[k] = v
    out["stain_subset"] = a.stain

    dst = os.path.join(os.path.dirname(path), name.replace(f"_{a.old}.pt", f"_{a.new}.pt"))
    torch.save(out, dst)
    y = np.array([str(l) for l in out["labels"]]); f = np.array(out["folds"])
    counts = pd.crosstab(f, y).to_dict("index")
    print(f"{name} -> {os.path.basename(dst)}: {len(idx)}/{n} rows; per fold {counts}")