
"""Tissue-level dataset preprocessing functions."""
 
import os
import re
import h5py
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm


import glob
import warnings
 
from data.labelMaps import DATABIOX_GRADE_MAP, PANNUKE_CLASSES, NUCLS_RAW_CLASSES, BREAKHIS_TYPE_MAP

# ----------------------------   Helper functions    ----------------------------

def extract_patches(data_root, splits=("train", "valid", "test")):
    for split in splits:
        x_path = os.path.join(data_root, f"camelyonpatch_level_2_split_{split}_x.h5")
        y_path = os.path.join(data_root, f"camelyonpatch_level_2_split_{split}_y.h5")
 
        fx = h5py.File(x_path, "r")
        fy = h5py.File(y_path, "r")
        images = fx["x"]
        labels = np.array(fy["y"]).reshape(-1)      # (N,1,1,1) -> (N,)
 
        # make the output folders once
        for clss in ["normal", "tumor"]:
            os.makedirs(os.path.join(data_root, "patches", split, clss), exist_ok=True)
 
        print(f"{split}: {len(images)} patches")
        for i in tqdm(range(len(images)), desc=split):
            clss = "tumor" if labels[i] == 1 else "normal"
            out_path = os.path.join(data_root, "patches", split, clss,
                                    f"{split}_{i:06d}.png")
            if not os.path.exists(out_path):
                Image.fromarray(images[i]).save(out_path)
 
        fx.close()
        fy.close()
 
    print("done")
 
'''
PanNuke  : 0.25 um/px  ->  16 um = 64 px native      -> no resampling
NuCLS    : 0.20 um/px  ->  16 um = 80 px native      -> resized 80 -> 64
'''
PANNUKE_MPP = 0.25   # um/px, 40x
NUCLS_MPP = 0.20     # um/px
CROP_SIZE = 64          # pixels; 16 um at PanNuke's 0.25 um/px
MIN_AREA = 20           # skip tiny fragments
def crop_nucleus(image, cy, cx, size):
    """Fixed-size crop centred on (cy, cx), zero-padded at the borders."""
    half = size // 2
    h, w = image.shape[:2]
    out = np.zeros((size, size, 3), dtype=image.dtype)

    y0, y1 = min(max(0, cy - half), h), min(max(0, cy + half), h)
    x0, x1 = min(max(0, cx - half), w), min(max(0, cx + half), w)
    out[y0 - (cy - half):y1 - (cy - half), x0 - (cx - half):x1 - (cx - half)] = \
        image[y0:y1, x0:x1]
    return out


def _nucls_folds(splits_dir):
    """Official slide-wise folds: slide name -> 0-indexed test fold.
    Fails loudly: a missing splits_dir used to yield fold=-1 for every row,
    which linear_probe then silently replaced with a generated CV."""
    if not splits_dir:
        raise ValueError("NuCLS needs splits_dir (the official train_test_splits "
                         "folder); without it every nucleus gets fold=-1")
    files = sorted(glob.glob(os.path.join(splits_dir, "fold_*_test.csv")))
    if not files:
        raise FileNotFoundError(f"no fold_*_test.csv in {splits_dir}")
    fold_of = {}
    for f in files:
        for _, r in pd.read_csv(f).iterrows():
            if int(r["fold"]) != 999:            # 999 is a debug split
                s, k = str(r["slide_name"]), int(r["fold"]) - 1
                if fold_of.get(s, k) != k:
                    raise ValueError(f"slide {s} is a test slide in two folds")
                fold_of[s] = k
    print(f"NuCLS official folds: {len(fold_of)} slides in "
          f"{len(set(fold_of.values()))} folds")
    return fold_of
# ------------ nucls cropping function
NUCLS_CROP = 80         # 16 um at NuCLS's 0.2 um/px, resized to CROP_SIZE

# ------------ nucls cropping function
FOV_UM = (16, 32, 48)        # PanNuke patches are 64 um; 48 is the largest that fits
OUT_MPP = 0.25               # PanNuke native

def _fits(h, w, cy, cx, win):
    half = win // 2
    return cy - half >= 0 and cx - half >= 0 and cy - half + win <= h and cx - half + win <= w


def _fov_crop(image, cy, cx, bbox, fov_um, mpp):
    """Centred fov_um window resampled to OUT_MPP, plus the centre nucleus bbox
    in normalised crop coords (y0, x0, y1, x1) for later centre-token pooling."""
    win = int(round(fov_um / mpp))
    top, left = cy - win // 2, cx - win // 2
    crop = np.ascontiguousarray(image[top:top + win, left:left + win])
    out_px = int(round(fov_um / OUT_MPP))
    if win != out_px:
        crop = np.asarray(Image.fromarray(crop).resize((out_px, out_px), Image.BILINEAR))
    y0, x0, y1, x1 = bbox
    nb = np.clip([(y0 - top) / win, (x0 - left) / win,
                  (y1 - top) / win, (x1 - left) / win], 0, 1)
    return crop, dict(zip(["bbox_y0", "bbox_x0", "bbox_y1", "bbox_x1"],
                          np.round(nb, 4).tolist()))


def _save(crop, path):
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        Image.fromarray(crop).save(path)


def _split_by_fov(dataset_df, rows, fovs, dropped):
    df = pd.DataFrame(rows)
    n = df[df["fov_um"] == fovs[0]]
    print(f"\n{len(n)} nuclei kept at every FoV, {dropped} dropped (largest window "
          f"does not fit); {n['source_patch'].nunique()} source images")
    print("\nnuclei per class (identical at every FoV):\n", n["class"].value_counts())
    return {f"{f}um": pd.concat([dataset_df, df[df["fov_um"] == f]], ignore_index=True)
            for f in fovs}


# ------------------------   Preprocessing functions    ------------------------

# ----------------  BreakHist
BREAKHIS_NAME_RE = re.compile(r"(\d{2})-(\d+[A-Z]*)-(\d+)-(\d+)$")
def process_breakhis(data_root, dataset_name, dataset_df, label_type, **kwargs):
    rows = []
    images_root = os.path.join(data_root, "breakhist")
    for tumor_class in ["benign", "malignant"]:
        sob_root = os.path.join(images_root, tumor_class, "SOB")
 
        for tumor_type in sorted(os.listdir(sob_root)):
            type_path = os.path.join(sob_root, tumor_type)
            for dirpath, _, filenames in os.walk(type_path):
                for img in sorted(filenames):
                    stem = os.path.splitext(img)[0]
                    m = BREAKHIS_NAME_RE.search(stem)
                    year, slide_id, magnification, seq = m.groups()
                    patient = f"{year}-{slide_id}"
                    rows.append({
                        "dataset": dataset_name,
                        "image": os.path.abspath(os.path.join(dirpath, img)),
                        # "class": tumor_type,                # benign / malignant
                        # "class_id": BREAKHIS_TYPE_MAP[tumor_type],
                        # "binary_class": tumor_class,        # benign / malignant
                        "class": tumor_class,                # benign / malignant
                        "class_id": 0 if tumor_class == "benign" else 1,
                        "subtype": tumor_type,               # 8-way, kept for the appendix
                        "subtype_id": BREAKHIS_TYPE_MAP[tumor_type],
                        "tumor_type": tumor_type,            # 8-way label
                        "label_type": label_type,
                        "split": "",
                        "patient_wise": 1,
                        "patient": patient,
                        "caption": f"an H&E image patch of {tumor_class} breast tissue "
                                   f"({tumor_type.replace('_', ' ')})",
                        "magnification": f"{magnification}x",
                        "stain": "H&E",
                    })
 
    df = pd.concat([dataset_df, pd.DataFrame(rows)], ignore_index=True)
    # 5-fold splits: whole patients go into one fold, stratified by benign/malignant
    from sklearn.model_selection import StratifiedGroupKFold
    df["fold"] = -1
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    for fold, (_, test_idx) in enumerate(sgkf.split(df, df["subtype"], df["patient"])):
        df.loc[test_idx, "fold"] = fold
 
    # sanity check: no patient may appear in more than one fold
    per_patient = df.groupby("patient")["fold"].nunique()
    leaked = per_patient[per_patient > 1]
    if len(leaked):
        print(f"WARNING: {len(leaked)} patients span multiple folds")
 
    print(f"\n{len(df)} images, {df['patient'].nunique()} patients, ")
    print("\ntumor type x magnification:")
    print(pd.crosstab(df["tumor_type"], df["magnification"]))
    print("\npatients per subtype:")
    print(df.groupby("subtype")["patient"].nunique().sort_values())
    print("\nclass balance per fold:")
    print(pd.crosstab(df["fold"], df["class"]))
 
    return {"": df}
# -------------------------------------------------------------------------------
# -------------------------------------------------------------------------------

# ----------------  PatchCamelyon
def process_patchcamelyon(data_root, dataset_name, dataset_df, label_type, **kwargs):
    rows = []
    for split in ["train", "valid", "test"]:
        image_root = os.path.join(data_root, "pcam")
        meta_path = os.path.join(
            image_root, f"camelyonpatch_level_2_split_{split}_meta.csv")
        meta = pd.read_csv(meta_path)
 
        for clss in ["normal", "tumor"]:
            patch_dir = os.path.join(image_root, "patches", split, clss)
 
            for img in tqdm(sorted(os.listdir(patch_dir)), desc=f"pcam/{split}/{clss}"):
 
                # filename is {split}_{index}.png, index = row in the meta csv
                index = int(os.path.splitext(img)[0].split("_")[-1])
                r = meta.iloc[index]
                label = 1 if clss == "tumor" else 0
 
                rows.append({
                    "dataset": dataset_name,
                    "image": os.path.abspath(os.path.join(patch_dir, img)),
                    "class": clss,
                    "class_id": label,
                    "label_type": label_type,
                    "split": split,
                    "patient_wise": 1,
                    "patient": r["wsi"],           # e.g. camelyon16_test_032
                    "caption": "an H&E image patch of lymph node tissue with "
                               + ("metastatic tumor" if label else "no tumor"),
                    "coord_x": r["coord_x"],
                    "coord_y": r["coord_y"],
                    "tumor_patch": r["tumor_patch"],
                    "center_tumor_patch": r["center_tumor_patch"],
                    "magnification": "10x",        # level 2, ~1 um/px
                    "stain": "H&E",
                })
 
    df = pd.concat([dataset_df, pd.DataFrame(rows)], ignore_index=True)
 
    print(f"\n{len(df)} patches, {df['patient'].nunique()} slides")
    print("\nclass per split:\n", pd.crosstab(df["split"], df["class"]))
 
    # check whether the official splits share slides
    by_split = df.groupby("split")["patient"].apply(set)
    for a in by_split.index:
        for b in by_split.index:
            if a < b:
                shared = by_split[a] & by_split[b]
                if shared:
                    print(f"NOTE: {len(shared)} slides shared between {a} and {b}")
 
    return {"": df}
# -------------------------------------------------------------------------------
# -------------------------------------------------------------------------------


# ----------------  DataBiox
def process_databiox(data_root, dataset_name, dataset_df, label_type, **kwargs):
    """Expects grade folders at the top level, images inside (any depth)."""
    images_root = os.path.join(data_root, "databiox")
 
    rows = []
    for grade_dir in sorted(os.listdir(images_root)):
    
        grade_path = os.path.join(images_root, grade_dir)
        
 
        key = grade_dir.strip()
      
        grade_id = DATABIOX_GRADE_MAP[key]
        grade_name = ["grade_I", "grade_II", "grade_III"][grade_id]
 
 
        # images may sit directly in the grade folder or one level deeper
        for dirpath, _, filenames in os.walk(grade_path):
            for img in sorted(filenames):
                # breakpoint()
                parts = os.path.splitext(img)[0].split("_")
 
                # magnification is the token ending in 'x'
                magnification = ""
                for p in parts:
                    if p.lower().endswith("x") and p[:-1].isdigit():
                        magnification = p.lower()
 
                # patient = the pathology archive number (4th token per the paper)
                patient = parts[3] if len(parts) > 3 else parts[0]
 
                rows.append({
                    "dataset": dataset_name,
                    "image": os.path.abspath(os.path.join(dirpath, img)),
                    "class": grade_name,
                    "class_id": grade_id,
                    "label_type": label_type,
                    "split": "",
                    "patient_wise": 1,
                    "patient": patient,
                    "caption": f"an H&E image patch of {grade_name.replace('_', ' ')} "
                               f"invasive ductal carcinoma",
                    "magnification": magnification,
                    "stain": "H&E",
                })
 
    df = pd.concat([dataset_df, pd.DataFrame(rows)], ignore_index=True)
   
 
    # 5-fold patient-wise splits, stratified by grade
    from sklearn.model_selection import StratifiedGroupKFold
    df["fold"] = -1
    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=0)
    for fold, (_, test_idx) in enumerate(sgkf.split(df, df["class"], df["patient"])):
        df.loc[test_idx, "fold"] = fold
 
    print(f"\n{len(df)} images, {df['patient'].nunique()} patients")
    print("\ngrade x magnification:")
    print(pd.crosstab(df["class"], df["magnification"]))
    print("\npatients per grade:")
    print(df.groupby("class")["patient"].nunique())
 
    return {"": df}
# -------------------------------------------------------------------------------
# -------------------------------------------------------------------------------

# ----------------  PanNuke
def process_pannuke(data_root, dataset_name, dataset_df, label_type,
                    output_dir=None, crop_size=64, min_area=20,
                    write_crops=True, **kwargs):
    """write_crops=False rebuilds the CSV from the masks without touching
    images.npy or re-saving any PNG. Crop paths are still recorded."""
    image_root = os.path.join(data_root, "PanNuke")
    crop_root = os.path.join(output_dir or image_root, "nucleus_crops")
    if write_crops:
        for name in PANNUKE_CLASSES.values():
            os.makedirs(os.path.join(crop_root, name), exist_ok=True)

    rows = []
    for fold in ["1", "2", "3"]:
        base = os.path.join(image_root, f"fold_{fold}")
        types = np.load(os.path.join(base, f"images/fold{fold}/types.npy"))
        masks = np.load(os.path.join(base, f"masks/fold{fold}/masks.npy"),
                        mmap_mode="r")
        images = (np.load(os.path.join(base, f"images/fold{fold}/images.npy"),
                          mmap_mode="r") if write_crops else None)

        for i in tqdm(range(len(masks)), desc=f"pannuke/fold{fold}"):
            organ = str(types[i])
            mask = masks[i]
            image = images[i].astype(np.uint8) if write_crops else None

            for channel, clss in PANNUKE_CLASSES.items():
                inst_map = mask[:, :, channel]
                inst_ids = np.unique(inst_map)
                inst_ids = inst_ids[inst_ids > 0]

                for inst_id in inst_ids:
                    ys, xs = np.where(inst_map == inst_id)
                    cy, cx = int(ys.mean()), int(xs.mean())

                    name = f"fold{fold}_img{i:05d}_inst{int(inst_id)}.png"
                    crop_path = os.path.join(crop_root, clss, name)

                    if write_crops:
                        crop = crop_nucleus(image, cy, cx, crop_size)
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

    if not write_crops:                      # verify the crops really are there
        missing = sum(not os.path.exists(p) for p in df["image"])
        print(f"crops referenced but missing on disk: {missing}")

    print(f"\n{len(df)} nuclei from {df['source_patch'].nunique()} patches")
    print("\nnuclei per class:\n", df["class"].value_counts())
    print("\nnuclei per organ:\n", df["organ"].value_counts())
    print("\nclass per fold:\n", pd.crosstab(df["split"], df["class"]))

    return {"": df}
# -------------------------------------------------------------------------------
# -------------------------------------------------------------------------------


# ----------------  PanNuke From Crops
CROP_RE = re.compile(r"^fold(\d+)_img(\d+)_inst(\d+)\.png$")
def process_pannuke_from_crops(data_root, dataset_name, dataset_df, label_type,
                               output_dir=None, crop_dir=None,
                               with_geometry=True, **kwargs):
    image_root = os.path.join(data_root, "PanNuke")
    crop_root = crop_dir or os.path.join(image_root, "nucleus_crops")
    channel_of = {v: k for k, v in PANNUKE_CLASSES.items()}
 
    # ---- 1. read what is on disk
    records = []
    for clss in sorted(os.listdir(crop_root)):
        if clss not in channel_of:
            continue
        for path in glob.glob(os.path.join(crop_root, clss, "*.png")):
            m = CROP_RE.match(os.path.basename(path))
            if not m:
                continue
            fold, img_idx, inst_id = (int(g) for g in m.groups())
            records.append({
                "image": os.path.abspath(path),
                "class": clss,
                "class_id": channel_of[clss],
                "fold": fold,
                "img_idx": img_idx,
                "instance_id": inst_id,
            })
 
    crops = pd.DataFrame(records)
    if crops.empty:
        raise FileNotFoundError(f"no PanNuke crops found under {crop_root}")
    print(f"found {len(crops)} crops in {crop_root}")
 
    # ---- 2. organ from types.npy (small, always loaded)
    organs = {}
    for fold in sorted(crops["fold"].unique()):
        t = np.load(os.path.join(
            image_root, f"fold_{fold}/images/fold{fold}/types.npy"))
        organs[fold] = t
    crops["organ"] = [organs[f][i] for f, i in
                      zip(crops["fold"], crops["img_idx"])]
    crops["organ"] = crops["organ"].astype(str)
 
    # ---- 3. centroid + area from masks.npy (optional, memory-mapped)
    if with_geometry:
        crops["centroid_y"] = -1
        crops["centroid_x"] = -1
        crops["area"] = -1
 
        for fold in sorted(crops["fold"].unique()):
            masks = np.load(os.path.join(
                image_root, f"fold_{fold}/masks/fold{fold}/masks.npy"),
                mmap_mode="r")
            sub = crops[crops["fold"] == fold]
 
            # one mask read per patch, not per nucleus
            for img_idx, grp in tqdm(sub.groupby("img_idx"),
                                     desc=f"pannuke/fold{fold} geometry"):
                mask = np.asarray(masks[img_idx])
                for row_i, r in grp.iterrows():
                    inst_map = mask[:, :, r["class_id"]]
                    ys, xs = np.where(inst_map == r["instance_id"])
                    if len(ys) == 0:
                        continue                    # crop with no matching id
                    crops.at[row_i, "centroid_y"] = int(ys.mean())
                    crops.at[row_i, "centroid_x"] = int(xs.mean())
                    crops.at[row_i, "area"] = int(len(ys))
 
        orphans = int((crops["area"] < 0).sum())
        if orphans:
            print(f"WARNING: {orphans} crops have no matching instance in the mask")
 
    # ---- 4. assemble in the standard schema
    crops["dataset"] = dataset_name
    crops["label_type"] = label_type
    crops["split"] = "fold" + crops["fold"].astype(str)
    crops["patient_wise"] = 0
    crops["patient"] = ""
    crops["source_patch"] = ("fold" + crops["fold"].astype(str)
                             + "_img" + crops["img_idx"].map("{:05d}".format))
    crops["caption"] = ("an H&E image of a " + crops["class"]
                        + " nucleus in " + crops["organ"].str.lower() + " tissue")
    crops["magnification"] = "40x"
    crops["stain"] = "H&E"
 
    keep = ["dataset", "image", "class", "class_id", "label_type", "split",
            "patient_wise", "patient", "caption", "organ", "source_patch",
            "instance_id", "magnification", "stain"]
    if with_geometry:
        keep += ["centroid_y", "centroid_x", "area"]
 
    df = pd.concat([dataset_df, crops[keep]], ignore_index=True)
 
    print(f"\n{len(df)} nuclei from {df['source_patch'].nunique()} patches")
    print("\nnuclei per class:\n", df["class"].value_counts())
    print("\nnuclei per organ:\n", df["organ"].value_counts())
    print("\nclass per fold:\n", pd.crosstab(df["split"], df["class"]))
 
    return {"": df}
# -------------------------------------------------------------------------------
# -------------------------------------------------------------------------------


# ----------------  NuCLs
def process_nucls(data_root, dataset_name, dataset_df, label_type,
                  output_dir=None, crop_size=CROP_SIZE, min_area=MIN_AREA,
                  subsets=("",), splits_dir=None, **kwargs):
    image_root = os.path.join(data_root, "NuCLS")
    crop_root = os.path.join(output_dir or image_root, "nucleus_crops")
 
    for name in NUCLS_RAW_CLASSES.values():
        os.makedirs(os.path.join(crop_root, name), exist_ok=True)

    class_to_id = {v: k for k, v in NUCLS_RAW_CLASSES.items()}
    rows, skipped = [], {}

    # official slide-wise folds: slide -> fold index (test fold it belongs to)
    fold_of = _nucls_folds(splits_dir)
    for subset in subsets:
        img_dir = os.path.join(image_root, subset, "rgb")
        csv_dir = os.path.join(image_root, subset, "csv")

        for img_path in tqdm(sorted(glob.glob(os.path.join(img_dir, "*.png"))),
                             desc=f"nucls/{subset}"):
            stem = os.path.splitext(os.path.basename(img_path))[0]
            csv_path = os.path.join(csv_dir, stem + ".csv")
            if not os.path.exists(csv_path):
                continue

            ann = pd.read_csv(csv_path)
            image = np.asarray(Image.open(img_path).convert("RGB"), np.uint8)
            patient = re.search(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}", stem)
            slide_m = re.search(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}-DX\d", stem)
            slide = slide_m.group(0) if slide_m else ""
            fold = fold_of.get(slide, -1)

            for idx, row in ann.iterrows():
                clss = str(row["raw_classification"]).strip().replace("correction_", "")
                if clss not in class_to_id:
                    skipped[clss] = skipped.get(clss, 0) + 1
                    continue

                cy = int((row["ymin"] + row["ymax"]) / 2)
                cx = int((row["xmin"] + row["xmax"]) / 2)
                area = int((row["xmax"] - row["xmin"]) * (row["ymax"] - row["ymin"]))
                if area < min_area:
                    continue

                # 80 px at 0.2 um/px = 16 um, same tissue extent as PanNuke's 64 px
                # crop = crop_nucleus(image, cy, cx, NUCLS_CROP)
                # crop = np.asarray(Image.fromarray(crop).resize(
                #     (crop_size, crop_size), Image.BILINEAR))

                name = f"{stem}_inst{int(idx):05d}.png"
                crop_path = os.path.join(crop_root, clss, name)
                # Image.fromarray(crop).save(crop_path)

                rows.append({
                    "dataset": dataset_name,
                    "image": os.path.abspath(crop_path),
                    "class": clss,
                    "class_id": class_to_id[clss],
                    "label_type": label_type,
                    "split": "",
                    "fold": fold,
                    "slide": slide,
                    "patient_wise": 1,
                    "patient": patient.group(0) if patient else "",
                    "caption": f"an H&E image of a {clss.replace('_', ' ')} "
                               f"nucleus in breast tissue",
                    "organ": "Breast",
                    "source_patch": stem,
                    "instance_id": int(idx),
                    "centroid_y": cy,
                    "centroid_x": cx,
                    "area": area,
                    "annotation_type": str(row["type"]),
                    "magnification": "40x",
                    "stain": "H&E",
                })

    df = pd.concat([dataset_df, pd.DataFrame(rows)], ignore_index=True)

    print(f"\n{len(rows)} nuclei from {df['source_patch'].nunique()} FOVs, "
          f"{df['patient'].nunique()} patients")
    if skipped:
        print("labels not in NUCLS_RAW_CLASSES:", skipped)
    print("\nnuclei per class:\n", df["class"].value_counts())
    print("\nannotation type:\n", pd.crosstab(df["class"], df["annotation_type"]))
    print("\nnuclei per fold:\n", pd.crosstab(df["fold"], df["class"]))
    print("unmatched slides (fold -1):", (df["fold"] == -1).sum())

    return {"": df}
# -------------------------------------------------------------------------------
# -------------------------------------------------------------------------------


# ----------------  Kather-5K
KATHER_NAME_RE = re.compile(r"(CRC-[A-Za-z]+-HE-\d+)")

def process_kather5k(data_root, dataset_name, dataset_df, label_type,
                     n_folds=5, seed=0, **kwargs):
    images_root = os.path.join(data_root, "kather5k/Kather_texture_2016_image_tiles_5000")
    rows = []

    for clss_dir in sorted(os.listdir(images_root)):
        clss_path = os.path.join(images_root, clss_dir)
        if not os.path.isdir(clss_path):
            continue
        class_id = int(clss_dir.split("_")[0]) - 1        # 01_TUMOR -> 0
        clss = clss_dir.split("_", 1)[1].lower()          # -> tumor

        for img in sorted(os.listdir(clss_path)):
            m = KATHER_NAME_RE.search(img)
            rows.append({
                "dataset": dataset_name,
                "image": os.path.abspath(os.path.join(clss_path, img)),
                "class": clss,
                "class_id": class_id,
                "label_type": label_type,
                "split": "",
                "patient_wise": 1,
                "patient": m.group(1) if m else "",
                "caption": f"an H&E image patch of {clss} tissue in colorectal cancer",
                "organ": "Colorectum",
                "magnification": "20x",
                "stain": "H&E",
            })

    df = pd.concat([dataset_df, pd.DataFrame(rows)], ignore_index=True)

    # slide-wise folds: all tiles from one slide stay together
    from sklearn.model_selection import StratifiedGroupKFold
    df["fold"] = -1
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for fold, (_, test_idx) in enumerate(sgkf.split(df, df["class"], df["patient"])):
        df.loc[test_idx, "fold"] = fold

    print(f"\n{len(df)} patches, {df['patient'].nunique()} slides")
    print("\nclass per fold:\n", pd.crosstab(df["fold"], df["class"]))
    print("\nslides per fold:\n", df.groupby("fold")["patient"].nunique())
    return {"": df}
# -------------------------------------------------------------------------------
# -------------------------------------------------------------------------------

# ----------------  TCGA-TIL
def process_til(data_root, dataset_name, dataset_df, label_type,
                      images_dirname="images", min_study_tiles=0,
                      studies=None, verify=False, **kwargs):
    """
    Driven by images-tcga-tils-metadata.csv. The `pancancer` folder is symlinks
    to the per-study folders and is absent from the metadata, so it is skipped.
    Official partitions are barcode-disjoint (verified: 0 of 2141 span splits).
    """
    root = os.path.join(data_root, "til_tcga")
    meta = pd.read_csv(os.path.join(root, "images-tcga-tils-metadata.csv"))

    if studies:
        meta = meta[meta["study"].isin(studies)]
    if min_study_tiles:
        counts = meta["study"].value_counts()
        meta = meta[meta["study"].isin(counts[counts >= min_study_tiles].index)]

    # metadata paths are 'images-tcga-tils/<study>/...'; on disk it is 'images/'
    rel = meta["path"].str.replace(r"^images-tcga-tils/", f"{images_dirname}/",
                                   regex=True)

    rows = []
    for r, p in tqdm(zip(meta.itertuples(index=False), rel),
                     total=len(meta), desc="tcga_tils"):
        clss = r.label.replace("til-", "")            # positive / negative
        rows.append({
            "dataset": dataset_name,
            "image": os.path.abspath(os.path.join(root, p)),
            "class": clss,
            "class_id": 1 if clss == "positive" else 0,
            "label_type": label_type,
            "split": r.partition,                     # train / val / test
            "patient_wise": 1,
            "patient": r.barcode,
            "caption": f"an H&E image patch of tumor tissue "
                       f"{'with' if clss == 'positive' else 'without'} "
                       f"tumor-infiltrating lymphocytes",
            "organ": r.study.upper(),                 # TCGA study code
            "magnification": "20x",
            "stain": "H&E",
        })

    df = pd.concat([dataset_df, pd.DataFrame(rows)], ignore_index=True)

    if verify:                                        # slow: stats every file
        missing = sum(not os.path.exists(p) for p in df["image"])
        print(f"images referenced but missing on disk: {missing}")

    print(f"\n{len(df)} tiles, {df['patient'].nunique()} patients, "
          f"{df['organ'].nunique()} studies")
    print("\nclass per split:\n", pd.crosstab(df["split"], df["class"]))
    print("\npatients per split:\n", df.groupby("split")["patient"].nunique())
    print("patients spanning splits:",
          (df.groupby("patient")["split"].nunique() > 1).sum())
    print("\ntiles per study:\n", df["organ"].value_counts())
    return {"": df}
# -------------------------------------------------------------------------------
# -------------------------------------------------------------------------------


# ----------------  PanNuke multi-FoV
def process_pannuke_fov(data_root, dataset_name, dataset_df, label_type,
                        output_dir=None, fovs=FOV_UM, min_area=MIN_AREA, **kwargs):
    image_root = os.path.join(data_root, "PanNuke")
    crop_root = os.path.join(output_dir or image_root, "fov_crops", "pannuke")
    big = int(round(max(fovs) / PANNUKE_MPP))
    rows, dropped = [], 0

    for fold in ["1", "2", "3"]:
        base = os.path.join(image_root, f"fold_{fold}")
        types = np.load(os.path.join(base, f"images/fold{fold}/types.npy"))
        masks = np.load(os.path.join(base, f"masks/fold{fold}/masks.npy"), mmap_mode="r")
        images = np.load(os.path.join(base, f"images/fold{fold}/images.npy"), mmap_mode="r")

        for i in tqdm(range(len(masks)), desc=f"pannuke_fov/fold{fold}"):
            mask = np.asarray(masks[i])
            image = np.asarray(images[i]).astype(np.uint8)
            h, w = mask.shape[:2]
            organ, src = str(types[i]), f"fold{fold}_img{i:05d}"

            for channel, clss in PANNUKE_CLASSES.items():
                inst_map = mask[:, :, channel]
                for inst_id in np.unique(inst_map[inst_map > 0]):
                    ys, xs = np.where(inst_map == inst_id)
                    if len(ys) < min_area:
                        continue
                    cy, cx = int(ys.mean()), int(xs.mean())
                    if not _fits(h, w, cy, cx, big):
                        dropped += 1
                        continue
                    bbox = (ys.min(), xs.min(), ys.max() + 1, xs.max() + 1)
                    name = f"{src}_inst{int(inst_id)}.png"   # INST_RE -> grouped by patch

                    for fov in fovs:
                        crop, nb = _fov_crop(image, cy, cx, bbox, fov, PANNUKE_MPP)
                        path = os.path.join(crop_root, f"{fov}um", clss, name)
                        _save(crop, path)
                        rows.append({
                            "dataset": dataset_name, "image": os.path.abspath(path),
                            "class": clss, "class_id": channel,
                            "label_type": label_type, "split": f"fold{fold}",
                            "patient_wise": 0, "patient": "",
                            "caption": f"an H&E image centred on a {clss} nucleus "
                                       f"in {organ.lower()} tissue",
                            "organ": organ, "source_patch": src,
                            "instance_id": int(inst_id), "nucleus_uid": f"{src}_{int(inst_id)}",
                            "fov_um": fov, "area": int(len(ys)), **nb,
                            "magnification": "40x", "stain": "H&E",
                        })
    return _split_by_fov(dataset_df, rows, list(fovs), dropped)

# -------------------------------------------------------------------------------
# -------------------------------------------------------------------------------

# ----------------  NuCLS multi-FoV
def process_nucls_fov(data_root, dataset_name, dataset_df, label_type,
                      output_dir=None, fovs=FOV_UM, min_area=MIN_AREA,
                      subsets=("",), splits_dir=None, **kwargs):
    image_root = os.path.join(data_root, "NuCLS")
    crop_root = os.path.join(output_dir or image_root, "fov_crops", "nucls")
    big = int(round(max(fovs) / NUCLS_MPP))
    class_to_id = {v: k for k, v in NUCLS_RAW_CLASSES.items()}
    fold_of = _nucls_folds(splits_dir)
    rows, dropped = [], 0

    for subset in subsets:
        img_dir = os.path.join(image_root, subset, "rgb")
        csv_dir = os.path.join(image_root, subset, "csv")
        for img_path in tqdm(sorted(glob.glob(os.path.join(img_dir, "*.png"))),
                             desc=f"nucls_fov/{subset}"):
            stem = os.path.splitext(os.path.basename(img_path))[0]
            csv_path = os.path.join(csv_dir, stem + ".csv")
            if not os.path.exists(csv_path):
                continue
            image = np.asarray(Image.open(img_path).convert("RGB"), np.uint8)
            h, w = image.shape[:2]
            ann = pd.read_csv(csv_path)
            patient = re.search(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}", stem)
            slide_m = re.search(r"TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}-DX\d", stem)
            slide = slide_m.group(0) if slide_m else ""

            for idx, r in ann.iterrows():
                clss = str(r["raw_classification"]).strip().replace("correction_", "")
                if clss not in class_to_id:
                    continue
                y0, x0, y1, x1 = int(r["ymin"]), int(r["xmin"]), int(r["ymax"]), int(r["xmax"])
                if (y1 - y0) * (x1 - x0) < min_area:
                    continue
                cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
                if not _fits(h, w, cy, cx, big):
                    dropped += 1
                    continue
                name = f"{stem}_inst{int(idx):05d}.png"

                for fov in fovs:
                    crop, nb = _fov_crop(image, cy, cx, (y0, x0, y1, x1), fov, NUCLS_MPP)
                    path = os.path.join(crop_root, f"{fov}um", clss, name)
                    _save(crop, path)
                    rows.append({
                        "dataset": dataset_name, "image": os.path.abspath(path),
                        "class": clss, "class_id": class_to_id[clss],
                        "label_type": label_type, "split": "",
                        "fold": fold_of.get(slide, -1), "slide": slide,
                        "patient_wise": 1, "patient": patient.group(0) if patient else "",
                        "caption": f"an H&E image centred on a "
                                   f"{clss.replace('_', ' ')} nucleus in breast tissue",
                        "organ": "Breast", "source_patch": stem,
                        "instance_id": int(idx), "nucleus_uid": f"{stem}_{int(idx)}",
                        "fov_um": fov, "area": (y1 - y0) * (x1 - x0), **nb,
                        "magnification": "40x", "stain": "H&E",
                    })
    n_unmatched = sum(r["fold"] == -1 for r in rows) // len(fovs)
    print(f"nuclei on slides absent from the official folds (fold -1): {n_unmatched}")
    return _split_by_fov(dataset_df, rows, list(fovs), dropped)

# -------------------------------------------------------------------------------
# -------------------------------------------------------------------------------

TISSUE_REGISTRY = {
    "kather5k": process_kather5k,
    "databiox": process_databiox,
    "breakhis": process_breakhis,
    "patchcamelyon": process_patchcamelyon,
    "pannuke": process_pannuke,
    "pannuke_crops": process_pannuke_from_crops,
    "pannuke_fov": process_pannuke_fov,
    "nucls_fov": process_nucls_fov,
    "nucls": process_nucls,
    "tcga-til": process_til,
}