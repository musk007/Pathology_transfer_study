"""Original vs hematoxylin-only examples for BreakHis and FNAC (Pap).

Input CSV columns: path, dataset, label   (e.g. /x/img.png, BreakHis, benign)
Usage:
    python data/plots/display_h_only_imgs.py --csv examples.csv --n 2 --out honly_examples.pdf

IMPORTANT: `to_honly` must match the H-only transform used for the experiments.
Replace it with the pipeline's function if it differs (see grep in the reply).
"""
########################### Run this First
# import pandas as pd
# R = "/l/users/roba.majzoub/scale/preprocessed/"
# parts = []
# for name, ds in [("breakhis", "BreakHis"), ("fnac", "FNAC (Pap)")]:
#     o, h = pd.read_csv(R + f"{name}.csv"), pd.read_csv(R + f"{name}_h.csv")
#     assert len(o) == len(h) and (o["class"].values == h["class"].values).all()
#     print(ds, o["class"].unique(), o.columns.tolist())   # check label values / stain column
#     parts.append(pd.DataFrame({"path": o["image"], "h_path": h["image"],
#                                "dataset": ds, "label": o["class"].astype(str)}))
# pd.concat(parts).to_csv("/l/users/roba.majzoub/scale/preprocessed/h_only_examples.csv", index=False)


########################### Run this second
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image
from skimage.color import rgb2hed, hed2rgb

FS_TICK, FS_LABEL, FS_TITLE, FS_LEGEND, FS_ANNOT = 20, 22, 24, 19, 19
plt.rcParams.update({"font.weight": "bold", "axes.labelweight": "bold",
                     "axes.titleweight": "bold", "font.size": FS_TICK})

DATASETS = ["BreakHis", "FNAC (Pap)"]
LABELS = ["benign", "malignant"]


def to_honly(rgb):
    """Ruifrok-Johnston H&E deconvolution; keep H, zero E and DAB, back to RGB."""
    hed = rgb2hed(rgb)
    hed[..., 1:] = 0
    return np.clip(hed2rgb(hed), 0, 1)


def load(path, size):
    im = Image.open(path).convert("RGB")
    if size:
        im = im.resize((size, size), Image.BILINEAR)
    return np.asarray(im) / 255.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--csv", required=True)
    p.add_argument("--n", type=int, default=2, help="examples per label")
    p.add_argument("--size", type=int, default=224)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="honly_examples.pdf")
    a = p.parse_args()

    df = pd.read_csv(a.csv)
    df["label"] = df["label"].str.lower()
    cols = [(lab, i) for lab in LABELS for i in range(a.n)]
    fig, axes = plt.subplots(2 * len(DATASETS), len(cols),
                             figsize=(3.2 * len(cols), 3.2 * 2 * len(DATASETS)))

    for d, ds in enumerate(DATASETS):
        for c, (lab, i) in enumerate(cols):
            sub = df[(df.dataset == ds) & (df.label == lab)]
            if len(sub) <= i:
                raise SystemExit(f"Need {a.n} '{lab}' images for {ds}, found {len(sub)}")
            row = sub.sample(n=len(sub), random_state=a.seed).iloc[i]
            pair = [load(row.path, a.size), load(row.h_path, a.size)]
            for r, img in enumerate(pair):
                ax = axes[2 * d + r, c]
                ax.imshow(img)
                ax.set_xticks([]); ax.set_yticks([])
                if c == 0:
                    ax.set_ylabel(f"{ds}\n{'Original' if r == 0 else 'H-only'}",
                                  fontsize=FS_LABEL)
                if d == 0 and r == 0 and i == 0:
                    ax.set_title(lab.capitalize(), fontsize=FS_TITLE, loc="left")

    fig.tight_layout(h_pad=0.6, w_pad=0.3)
    fig.savefig(a.out, bbox_inches="tight", dpi=300)
    print("saved", a.out)


if __name__ == "__main__":
    main()