"""
Crop individual nuclei from PanNuke and save them as PNG files.
 
PanNuke layout:
    fold_{k}/images/fold{k}/images.npy    (N, 256, 256, 3)  float, 0-255
    fold_{k}/images/fold{k}/types.npy     (N,)              organ name
    fold_{k}/masks/fold{k}/masks.npy      (N, 256, 256, 6)  instance ids per channel
 
Mask channels 0-4 are nucleus classes, channel 5 is background.
Within each class channel, pixel values are instance ids (0 = no nucleus).
 
Output:
    {out_dir}/crops/{class}/fold{k}_img{i}_inst{j}.png
    {out_dir}/pannuke_nuclei.csv
 
PanNuke is 40x, 0.25 um/pixel, so a 64 px window covers 16 um.
"""
import os
import pandas as pd
import numpy as np
import json
from PIL import Image
from tqdm import tqdm
from sklearn.model_selection import StratifiedKFold
import re
import h5py

CROP_SIZE = 64          # pixels; 16 um at PanNuke's 0.25 um/px
MIN_AREA = 20           # skip tiny fragments
def crop_nucleus(image, cy, cx, size):
    """Fixed-size crop centred on (cy, cx), zero-padded at the borders."""
    half = size // 2
    h, w = image.shape[:2]
    out = np.zeros((size, size, 3), dtype=image.dtype)
 
    y0, y1 = max(0, cy - half), min(h, cy + half)
    x0, x1 = max(0, cx - half), min(w, cx + half)
    out[y0 - (cy - half):y1 - (cy - half), x0 - (cx - half):x1 - (cx - half)] = \
        image[y0:y1, x0:x1]
    return out

def process_pannuke(data_root, dataset_name, dataset_df, label_type,
                    output_dir=None, crop_size=64, min_area=20, **kwargs):
    image_root = os.path.join(data_root, "PanNuke")
    crop_root = os.path.join(output_dir or image_root, "nucleus_crops")
    for name in PANNUKE_CLASSES.values():
        os.makedirs(os.path.join(crop_root, name), exist_ok=True)
 
    rows = []
    for fold in ["1", "2", "3"]:
        images = np.load(os.path.join(
            image_root, f"fold_{fold}/images/fold{fold}/images.npy"))
        types = np.load(os.path.join(
            image_root, f"fold_{fold}/images/fold{fold}/types.npy"))
        masks = np.load(os.path.join(
            image_root, f"fold_{fold}/masks/fold{fold}/masks.npy"))
 
        for i in tqdm(range(len(images)), desc=f"pannuke/fold{fold}"):
            image = images[i].astype(np.uint8)      # stored as float
            organ = str(types[i])
            mask = masks[i]
 
            for channel, clss in PANNUKE_CLASSES.items():
                inst_map = mask[:, :, channel]
                inst_ids = np.unique(inst_map)
                inst_ids = inst_ids[inst_ids > 0]
 
                for inst_id in inst_ids:
                    ys, xs = np.where(inst_map == inst_id)
 
                    cy, cx = int(ys.mean()), int(xs.mean())
                    crop = crop_nucleus(image, cy, cx, crop_size)
 
                    name = f"fold{fold}_img{i:05d}_inst{int(inst_id)}.png"
                    crop_path = os.path.join(crop_root, clss, name)
                    Image.fromarray(crop).save(crop_path)
 
                    rows.append({
                        "dataset": dataset_name,
                        "image": os.path.abspath(crop_path),
                        "class": clss,
                        "class_id": channel,
                        "label_type": label_type,
                        "split": f"fold{fold}",
                        "patient_wise": 0,          # no patient ids in PanNuke
                        "patient": "",
                        "caption": f"an H&E image of a {clss} nucleus "
                                   f"in {organ.lower()} tissue",
                        "organ": organ,
                        "source_patch": f"fold{fold}_img{i:05d}",
                        "instance_id": int(inst_id),
                        "centroid_y": cy,
                        "centroid_x": cx,
                        "area": int(len(ys)),
                        "magnification": "40x",
                        "stain": "H&E",
                    })
 
    df = pd.concat([dataset_df, pd.DataFrame(rows)], ignore_index=True)
 
    print(f"\n{len(df)} nuclei from {df['source_patch'].nunique()} patches")
    print("\nnuclei per class:\n", df["class"].value_counts())
    print("\nnuclei per organ:\n", df["organ"].value_counts())
    print("\nclass per fold:\n", pd.crosstab(df["split"], df["class"]))
 
    return {"": df}