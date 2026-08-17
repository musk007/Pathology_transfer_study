"""
Low-level handcrafted baseline.

Computes a ~110-d descriptor of colour, intensity, texture, edges and coarse
foreground shape, and writes it in exactly the same payload format as the FM
extractors, so the existing probing pipeline treats it as a 15th "model" with
no changes:

    python extract_handcrafted.py --config configs/feature_extaction_config.yaml
    python linear_probe.py --features_dir <features_dir> --out_dir probe_results

Extracted features are:
    1. 48 HSV histogram features
        - 16 bins x 3 channels: Hue, Saturation, Value
        - Capture stain and color distribution

    2. 6RGB statistics
        - Mean and STD for R,G,B
        - Capture brightness and contrast

    3. 10 LBP txture features
        - Uniform Local Binary Pattern histogram woth P=8, R=1
        - CAptures local, single-scale texture

    4. 36 HOG features:
        - 2x2 spatial cells x 9 orientation bins
        - Capture coarse edge orientation and spatial layout

    5. 2 gradient-magnitude features
        - Mean and STD of Sobel gradient magnitude
        - Captures overall edge strength

    6. 8 coarse foreground-shape features
        - Derived from Otsu-threshold dark foreground:
            > Total foreground fraction
            > Number of connected components
            > Mean component size
            > Large component size
            > Eccentricity
            > Solidity
            > Extent
            > Foreground grayscale STD

    Total = 48 + 6 + 10 + 36 + 2 + 8 = 110 features

All images are resized to 64x64 on purpose to make it a weak, 
resolution-insensitive baseline that measures whether low-level color, texture, edge and coarse shape cues are sufficient


Why this matters. A frozen-probe score is uninterpretable without knowing what
colour and texture alone achieve. If a 70-d histogram descriptor reaches 0.95 on
a dataset, that dataset cannot separate encoders and the question is about the
benchmark rather than the models. This is the evidence for the saturation claim
and the answer to "DINOv2 beats pathology FMs, so are your tasks trivial?".

Descriptor (110 dims):
    48  HSV histogram, 16 bins per channel          -> stain / colour
     6  per-channel RGB mean and std                -> brightness, contrast
    10  LBP histogram, P=8 R=1 uniform              -> local single-scale texture
    36  HOG, 2x2 cells x 9 orientations             -> edge orientation layout
     2  gradient magnitude mean and std             -> edge strength
     8  Otsu foreground statistics                  -> coarse shape and density

Deliberately weak in three ways. Every image is resized to a fixed 64x64, so
the descriptor is blind to native resolution. The HOG grid is only 2x2, so it
captures gross orientation layout rather than shape detail. And the shape block
is Otsu foreground statistics, not segmentation: on isolated cell crops the
largest dark component approximates a nucleus, but on tissue patches it is
better read as "how much dark material, in how many pieces" -- which is why the
component count and total foreground fraction are included alongside the
single-component shape terms.

The aim is not a strong classical baseline. It is to establish whether a
dataset is already solvable from trivial low-level cues, which determines
whether that dataset can separate encoders at all.
"""



import os
import argparse
 
import numpy as np
import torch
import yaml
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm
 
from skimage.color import rgb2hsv, rgb2gray
from skimage.feature import local_binary_pattern, hog
from skimage.filters import threshold_otsu, sobel
from skimage.measure import label, regionprops
 
from data.data_library import PathologyDataset
import torch.multiprocessing
torch.multiprocessing.set_sharing_strategy("file_system")


SIZE = 64          # every image is described at this resolution
N_HSV = 16         # bins per HSV channel
LBP_P, LBP_R = 8, 1
N_LBP = LBP_P + 2          # 'uniform' method yields P+2 bins
HOG_CELL = (32, 32)        # 2x2 grid at SIZE=64: deliberately coarse
HOG_ORI = 9
N_HOG = (SIZE // HOG_CELL[0]) ** 2 * HOG_ORI
N_SHAPE = 8
DIM = 3 * N_HSV + 6 + N_LBP + N_HOG + 2 + N_SHAPE
 
 
class Handcrafted:
    """Callable transform: PIL image -> float32 tensor of length DIM."""
 
    def __call__(self, img):
        a = np.asarray(img.convert("RGB").resize((SIZE, SIZE), Image.BILINEAR),
                       dtype=np.float32) / 255.0
        feats = []
 
        # ---- colour: HSV histograms
        hsv = rgb2hsv(a)
        for c in range(3):
            h, _ = np.histogram(hsv[:, :, c], bins=N_HSV, range=(0, 1))
            feats.append(h / max(h.sum(), 1))
 
        # ---- brightness and contrast per channel
        flat = a.reshape(-1, 3)
        feats.append(flat.mean(0))
        feats.append(flat.std(0))
 
        # ---- texture: uniform LBP (on uint8; float input is unreliable here)
        g = rgb2gray(a)
        lbp = local_binary_pattern((g * 255).astype(np.uint8),
                                   LBP_P, LBP_R, method="uniform")
        h, _ = np.histogram(lbp, bins=N_LBP, range=(0, N_LBP))
        feats.append(h / max(h.sum(), 1))
 
        # ---- edges: coarse HOG plus gradient strength
        feats.append(hog(g, orientations=HOG_ORI, pixels_per_cell=HOG_CELL,
                         cells_per_block=(1, 1), feature_vector=True))
        mag = sobel(g)
        feats.append(np.array([mag.mean(), mag.std()], dtype=np.float32))
 
        # ---- coarse foreground shape and density
        feats.append(self._shape(g))
 
        v = np.concatenate(feats).astype(np.float32)
        v[~np.isfinite(v)] = 0.0
        return torch.from_numpy(v)
 
    @staticmethod
    def _shape(g):
        """
        Otsu foreground statistics. NOT segmentation.
 
        On an isolated cell crop the largest dark component approximates the
        nucleus, so the eccentricity / solidity / extent terms are meaningful.
        On a tissue patch that assumption fails, which is why the first three
        terms -- total foreground fraction, component count, mean component
        size -- are included: they describe how much dark material is present
        and in how many pieces, which stays interpretable in both regimes.
        """
        try:
            mask = g < threshold_otsu(g)
        except ValueError:                      # constant image
            return np.zeros(N_SHAPE, dtype=np.float32)
        if mask.sum() < 4:
            return np.zeros(N_SHAPE, dtype=np.float32)
 
        props = regionprops(label(mask))
        if not props:
            return np.zeros(N_SHAPE, dtype=np.float32)
 
        areas = np.array([p.area for p in props], dtype=np.float32)
        r = props[int(areas.argmax())]          # largest dark region
 
        return np.array([
            mask.sum() / g.size,                # total foreground fraction
            np.log1p(len(props)) / 5.0,         # component count, compressed
            areas.mean() / g.size,              # mean component size
            r.area / g.size,                    # largest component size
            r.eccentricity,
            r.solidity,
            r.extent,
            g[mask].std(),                      # contrast within foreground
        ], dtype=np.float32)
 
 
def extract(dataset, output_file, batch_size=64, num_workers=8, overwrite=False):
    if os.path.isfile(output_file) and not overwrite:
        print(f"Skipping, already extracted: {output_file}")
        return
 
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=False)
 
    feats, labels, paths, patients, splits, folds, idxs = [], [], [], [], [], [], []
    for batch in tqdm(loader, desc=f"handcrafted {os.path.basename(output_file)}"):
        feats.append(batch["image"])
        labels.extend(batch["label"])
        paths.extend(batch["image_path"])
        patients.extend([str(p) for p in batch["patient"]])
        splits.extend([str(s) for s in batch["split"]])
        folds.extend([int(f) for f in batch["fold"]])
        idxs.extend(batch["index"].tolist())
 
    payload = {
        "features": torch.cat(feats, dim=0),
        "labels": labels,
        "patients": patients,
        "splits": splits,
        "folds": folds,
        "image_paths": paths,
        "indices": idxs,
        "class_to_idx": dataset.class_to_idx,
        "dataset_key": dataset.dataset_key,
        "level": dataset.level,
        "feature_type": "handcrafted_color_texture_edges_shape",
    }
    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
    torch.save(payload, output_file)
    print(f"  {payload['features'].shape} -> {output_file}")
 
 
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True,
                    help="the feature-extraction config; datasets are read from it")
    ap.add_argument("--num_workers", type=int, default=None,
                    help="overrides extraction.num_workers in the config")
    ap.add_argument("--batch_size", type=int, default=None,
                    help="overrides extraction.batch_size in the config")
    ap.add_argument("--out_dir", default=None,
                    help="overrides output.directory in the config")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
 
    with open(args.config) as f:
        conf = yaml.safe_load(f)
 
    ex = conf.get("extraction", {}) or {}
    batch_size = args.batch_size or ex.get("batch_size", 64)
    num_workers = args.num_workers if args.num_workers is not None \
        else ex.get("num_workers", 8)
 
    data_root = conf["data"]["data_root"]
    out_dir = args.out_dir or conf.get("output", {}).get("directory")
    if not out_dir:
        raise SystemExit("no output directory: pass --out_dir or set "
                         "output.directory in the config")
    os.makedirs(out_dir, exist_ok=True)
    print(f"descriptor dimension: {DIM}   "
          f"(batch {batch_size}, workers {num_workers})")
    print(f"writing to: {out_dir}\n")
 
    for entry in conf["data"]["datasets"]:
        key, level = entry["key"], entry.get("level", "")
        name = f"{key}_{level}" if level else key
        out = os.path.join(out_dir, f"handcrafted_{name}.pt")
        try:
            ds = PathologyDataset(key, data_root, level=level,
                                  transform=Handcrafted())
            extract(ds, out, batch_size, num_workers, args.overwrite)
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"  FAILED {name}: {type(e).__name__}: {e}")
 