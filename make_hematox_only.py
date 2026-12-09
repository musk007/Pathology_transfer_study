"""
Hematoxylin-only copies of datasets, for the preparation control.

    python make_h_only.py \
        --csv /l/users/roba.majzoub/scale/preprocessed/breakhis.csv \
              /l/users/roba.majzoub/scale/preprocessed/fnac.csv \
        --out_root /l/users/roba.majzoub/scale/h_only

For every image: colour-deconvolve (Ruifrok & Johnston H-E-DAB vectors,
skimage.rgb2hed), zero the eosin and DAB channels, and recompose to RGB, so
the encoder still receives a normal 3-channel image that shows hematoxylin
only. Writes <name>_h.csv next to each input csv, identical except for the
image paths, so folds, patients and labels are unchanged.

Caveat: the stain vectors are the standard H&E ones. PAP counterstains
(OG-6, EA) do not deconvolve as cleanly as eosin, so some counterstain
signal can leak into the H channel; state this when reporting.
"""

import os
import argparse

import numpy as np
import pandas as pd
from PIL import Image
from skimage.color import rgb2hed, hed2rgb
from tqdm import tqdm


def h_only(img):
    hed = rgb2hed(np.asarray(img.convert("RGB")))
    hed[..., 1:] = 0                                  # drop eosin and DAB
    rgb = np.clip(hed2rgb(hed), 0, 1)
    return Image.fromarray((rgb * 255).astype(np.uint8))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", required=True)
    ap.add_argument("--out_root", required=True)
    args = ap.parse_args()

    for csv in args.csv:
        df = pd.read_csv(csv)
        name = os.path.splitext(os.path.basename(csv))[0]
        new_paths = []
        for i, p in enumerate(tqdm(df["image"].astype(str), desc=name)):
            # keep the class folder in the path; index guarantees unique names
            out = os.path.join(args.out_root, name, str(df["class"].iloc[i]),
                               f"{i:07d}_{os.path.basename(p)}")
            out = os.path.splitext(out)[0] + ".png"
            if not os.path.exists(out):
                os.makedirs(os.path.dirname(out), exist_ok=True)
                h_only(Image.open(p)).save(out)
            new_paths.append(out)
        df["image"] = new_paths
        df["h_only"] = 1
        out_csv = os.path.join(os.path.dirname(csv), f"{name}_h.csv")
        df.to_csv(out_csv, index=False)
        print(f"{len(df)} images -> {out_csv}")