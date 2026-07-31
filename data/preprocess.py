import os
import pandas as pd
import numpy as np
import json
from PIL import Image
from tqdm import tqdm
from sklearn.model_selection import StratifiedKFold
from labelMaps import (
    WBCATT_ATTRS, WBCATT_LABEL_MAPS, WBCATT_CLASS_MAP,
    LLD_ATTRS, LLD_ATTR_NA, encode_attr, encode_class,
    HELMHOLTZ_DIFF_COLS, ACEVEDO_label_MAP, ACEVEDO_CLASS_MAP,
    MATEK_CLASS_MAP
)

label_mapper = {
    "acevedo":"cellular",
    "helmholtz":"cellular",
    "lld":"cellular",
    "matek":"cellular",
    "wbc_attr":"cellular",
    "bach":"tissue",
    "breakhist":"tissue",
    "kather5k":"tissue",
    "kather100k":"tissue",
    "patchcamelyon":"tissue",
    "databiox":"tissue",
}

BASE_COLUMNS = ["dataset", "image", "class", "label_type",
                "split", "patient_wise", "patient", "caption"]
 
 
def crop_cell(image, bbox, margin=0.0):
    """COCO bbox is [x, y, w, h] in absolute pixels. Returns a PIL crop or None."""
    x, y, w, h = bbox
    dx, dy = w * margin, h * margin
    x1 = max(0, int(round(x - dx)))
    y1 = max(0, int(round(y - dy)))
    x2 = min(image.width, int(round(x + w + dx)))
    y2 = min(image.height, int(round(y + h + dy)))
    if x2 <= x1 or y2 <= y1:
        return None
    return image.crop((x1, y1, x2, y2))
############################


##################  Cell-level datasets
def process_acevedo(data_root, dataset_name, dataset_df, label_type, output_dir, seed=0, **kwargs):
    # using the same split as the WBCAttr dataset (since both use the same images)
    rng = np.random.default_rng(seed)
 
    wbc = {}
    wbcattr_dir = os.path.join(data_root, "wbc-attr", "annotations")
    acevedo_root = os.path.join(data_root, "acevedo", "PBC_dataset_normal_DIB")

    for split in ["val", "test"]:
        df = pd.read_csv(os.path.join(wbcattr_dir, f"pbc_attr_v1_{split}.csv"))
        # 'img_name' is the bare filename; 'path' is relative to the PBC root
        wbc[split] = df
    wbc_classes = {c.strip().lower() for c in wbc["test"]["label"]}
 
    # filename -> split, for the 5 WBCAtt classes
    split_of = {}
    for split, df in wbc.items():
        for name in df["img_name"]:
            split_of[str(name)] = split
 
    # n per class for the extra classes = smallest WBCAtt per-class count
    n_per_split = {s: int(df["label"].str.lower().value_counts().min())
                   for s, df in wbc.items()}
    print(f"balanced sample size for non-WBCAtt classes: {n_per_split}")


    rows = []
    for clss_dir in tqdm(sorted(os.listdir(acevedo_root)), desc="acevedo"):
        clss_root = os.path.join(acevedo_root, clss_dir)
        clss = ACEVEDO_label_MAP.get(clss_dir.upper(), clss_dir).strip().lower()
        imgs = sorted(os.listdir(clss_root))
 
        if clss in wbc_classes:
            splits = [split_of.get(img, "train") for img in imgs]
        else:
            # no WBCAtt split for this class - draw a balanced val/test sample
            splits = ["train"] * len(imgs)
            idx = rng.permutation(len(imgs))
            cursor = 0
            for s in ["val", "test"]:
                take = min(n_per_split[s], len(imgs) - cursor)
                for j in idx[cursor:cursor + take]:
                    splits[j] = s
                cursor += take
 
        for img, split in zip(imgs, splits):
            rows.append({
                "dataset": dataset_name,
                "image": os.path.abspath(os.path.join(clss_root, img)),
                "class": clss,
                "class_id": ACEVEDO_CLASS_MAP[clss],
                "label_type": label_type,
                "split": split,
                "patient_wise": 0,
                "patient": "",
                "caption": f"a microscopy image of a {clss}",
            })
 
    df = pd.concat([dataset_df, pd.DataFrame(rows)], ignore_index=True)
    print("\n", pd.crosstab(df["class"], df["split"]))
    return {"": df}



def process_wbcattr(data_root, dataset_name, dataset_df, label_type, **kwargs):
    images_root = os.path.join(data_root, "acevedo")
    out_dir = os.path.join(data_root, "wbc-attr")
    ann_dir = os.path.join(data_root, "wbc-attr", "annotations")
    
    rows =[]
    for split in ["train", "val", "test"]:
        info_df = pd.read_csv(os.path.join(ann_dir,f"pbc_attr_v1_{split}.csv"))
        
        print(f"Processing {split} ... ")
        for _, r in tqdm(info_df.iterrows(), total=len(info_df)):
            clss = str(r["label"]).strip().lower()
            rows.append({
                    "dataset": dataset_name,
                    "image": os.path.join(images_root, r["path"]),
                    "class": clss,
                    "class_id": encode_class(clss),
                    "label_type": label_type,
                    "split": split,
                    "patient_wise": 0,
                    "patient": "",
                    "caption": f"a microscopy image of a {clss}", 
                    **{a: encode_attr(a, r[a]) for a in WBCATT_ATTRS},
                    **{f"{a}_str": r[a] for a in WBCATT_ATTRS},
                })
    df = pd.concat([dataset_df, pd.DataFrame(rows)], ignore_index=True)
    print("\n", df["class"].value_counts())
    return {"": df}




def process_MLL_Helmholtz(data_root, dataset_name, dataset_df, label_type, 
    outout_dir=None, metadata_file=None, **kwargs):

    image_root = os.path.join(data_root, "helmholtz/data")
    rows = []
    for clss in tqdm(sorted(os.listdir(image_root)), desc="helmholtz"):
        clss_root = os.path.join(image_root, clss)

        for patient in sorted(os.listdir(clss_root)):
            patient_path = os.path.join(clss_root, patient)
            for img in sorted(os.listdir(patient_path)):
                rows.append({
                    "dataset": dataset_name,
                    "image": os.path.join(patient_path, img),
                    "class": clss,
                    "label_type": label_type,
                    "split": "",
                    "patient_wise": 1,
                    "patient": patient,
                    "caption": [f"an image tile of a {clss} WBC."]
                })
    # cell-level csv
    cell_df = pd.concat([dataset_df, pd.DataFrame(rows)], ignore_index=True)

    # patient-level csv
    bags = (
        cell_df.sort_values("image")
        .groupby("patient")["image"]
        .apply(lambda s: json.dumps(list(s)))
    )

    patient_df = (
        cell_df.groupby("patient")
        .agg(dataset=("dataset", "first"), **{"class": ("class", "first")})
        .reset_index()
    )
    patient_df["label_type"] = "patient"
    patient_df["patient_wise"] = 1
    patient_df["split"] = ""
    patient_df["cell_images"] = patient_df["patient"].map(bags)
    patient_df["n_cells"] = patient_df["cell_images"].apply(
        lambda s: len(json.loads(s)))
    patient_df["image"] = ""
    patient_df["caption"] = patient_df["class"].map(
        lambda c: f"a peripheral blood smear from a patient with {c}")
 
    # merge the expert metadata sheet if present
    metadata_file = metadata_file or os.path.join(
        image_root, "AML-Cytomorphology_MLL_Helmholtz.xlsx")
    if os.path.exists(metadata_file):
        meta = pd.read_excel(metadata_file)
        meta.columns = [c.replace("\u00ac\u00b5", "u") for c in meta.columns]
        keep = (["patient_id", "sex_1f_2m", "age", "bag_label", "instance_count"]
                + [c for c in meta.columns if c.startswith("leucocytes")]
                + HELMHOLTZ_DIFF_COLS)
        meta = meta[[c for c in keep if c in meta.columns]]
        patient_df = patient_df.merge(meta, left_on="patient",
                                      right_on="patient_id", how="left")
        bad = (patient_df["class"] != patient_df["bag_label"]).sum()
        if bad:
            print(f"WARNING: {bad} patients where folder class != bag_label")
    else:
        print(f"note: metadata sheet not found at {metadata_file}")
 
    print("\ncells per class:\n", cell_df["class"].value_counts())
    print("\npatients per class:\n", patient_df["class"].value_counts())
    return {"cell": cell_df, "patient": patient_df}


def process_lld(data_root, dataset_name, dataset_df, label_type,
                output_dir=None, crop=True, margin=0.0, min_size=16):
    image_dir = os.path.join(data_root, "images")
    crop_dir = os.path.join(output_dir or data_root, "cell_crops")
    os.makedirs(crop_dir, exist_ok=True)
 
    rows = []
    tile_rows = []
    for split in ["train", "test"]:
        ann_file = os.path.join(data_root, "annotations", f"{split}.json")
        info = json.load(open(ann_file))
        images = {im["id"]: im for im in info["images"]}
 
        # group annotations by image so each tile is opened once
        by_image = {}
        for ann in info["annotations"]:
            by_image.setdefault(ann["image_id"], []).append(ann)

        for image_id, anns in tqdm(by_image.items(), desc=f"lld/{split}"):
            im = images[image_id]
            stem, ext = os.path.splitext(im["file_name"])
            patient, field, magnification, diagnosis = stem.split("_")
 
            src = os.path.join(image_dir, split, im["file_name"])
            if not os.path.exists(src):                      # fall back to flat layout
                src = os.path.join(image_dir, im["file_name"])
            image = Image.open(src).convert("RGB") if crop else None

            # one row per uncropped tile (bag instance for patient-level MIL)
            tile_rows.append({
                "dataset": dataset_name,
                "image": src,
                "class": diagnosis,
                "label_type": "tile",
                "split": split,
                "patient_wise": 1,
                "patient": patient,
                "caption": f"a peripheral blood smear field from a patient with {diagnosis}",
                "field": field,
                "magnification": magnification,
                "n_cells": len(anns),
                "width": im["width"],
                "height": im["height"],
            })
 
            for ann in anns:
                x, y, w, h = ann["bbox"]
                if w < min_size or h < min_size:
                    continue
 
                crop_name = f"{stem}_cell_{ann['cell_id']}{ext}"
                crop_path = os.path.join(crop_dir, crop_name)
                if crop:
                    patch = crop_cell(image, ann["bbox"], margin)
                    patch.save(crop_path)
 
                clss = ann["category_name"]
                rows.append({
                    "dataset": dataset_name,
                    "image": crop_path,
                    "class": clss,
                    "label_type": label_type,
                    "split": split,
                    "patient_wise": 1,
                    "patient": patient,
                    "caption": f"a microscopy image of a {clss}",
                    "source_image": src,
                    "cell_id": ann["cell_id"],
                    "bbox_xywh": json.dumps(ann["bbox"]),
                    "field": field,
                    "magnification": magnification,
                    "diagnosis": diagnosis,
                    **{a: ann.get(a) for a in LLD_ATTRS},
                })
 
    cell_df = pd.concat([dataset_df, pd.DataFrame(rows)], ignore_index=True)
    tile_df = pd.DataFrame(tile_rows)
 
    # one row per patient for the MIL / patient-level diagnosis task;
    # bag membership = cell_df or tile_df rows sharing the same `patient`
    cell_bags = cell_df.sort_values("image").groupby("patient")["image"].apply(lambda s: json.dumps(list(s)))
    tile_bags = tile_df.sort_values("image").groupby("patient")["image"].apply(lambda s: json.dumps(list(s)))

    patient_df = (
        cell_df.groupby("patient")
        .agg(dataset=("dataset", "first"),
            diagnosis=("diagnosis", "first"),
            split=("split", "first"))
        .reset_index()
        .rename(columns={"diagnosis":"class"})
    )
    patient_df["label_type"] = "patient"
    patient_df["patient_wise"] = 1
    patient_df["cell_images"] = patient_df["patient"].map(cell_bags)
    patient_df["tile_images"] = patient_df["patient"].map(tile_bags)
    patient_df["n_cells"] = patient_df["cell_images"].apply(
        lambda s: len(json.loads(s)) if isinstance(s, str) else 0)
    patient_df["n_tiles"] = patient_df["tile_images"].apply(
        lambda s: len(json.loads(s)) if isinstance(s, str) else 0)
    patient_df["image"] = ""
    patient_df["caption"] = patient_df["class"].map(
        lambda c: f"a peripheral blood smear from a patient with {c}")
 
 
    print("\ncell types:\n", cell_df["class"].value_counts())
    print("\npatients per class:\n", patient_df["class"].value_counts())
    return {"cell": cell_df, "tile": tile_df, "patient": patient_df}

def process_matek(data_root, dataset_name, dataset_df, label_type, **kwargs):
    images_root = os.path.join(data_root, "acevedo")
    out_dir = os.path.join(data_root, "wbc-attr")
    ann_dir = os.path.join(data_root, "wbc-attr", "annotations")
    
    rows =[]
    for split in ["train", "val", "test"]:
        info_df = pd.read_csv(os.path.join(ann_dir,f"pbc_attr_v1_{split}.csv"))
        
        print(f"Processing {split} ... ")
        for _, r in tqdm(info_df.iterrows(), total=len(info_df)):
            clss = str(r["label"]).strip().lower()
            rows.append({
                    "dataset": dataset_name,
                    "image": os.path.join(images_root, r["path"]),
                    "class": clss,
                    "class_id": encode_class(clss),
                    "label_type": label_type,
                    "split": split,
                    "patient_wise": 0,
                    "patient": "",
                    "caption": f"a microscopy image of a {clss}", 
                    **{a: encode_attr(a, r[a]) for a in WBCATT_ATTRS},
                    **{f"{a}_str": r[a] for a in WBCATT_ATTRS},
                })
    df = pd.concat([dataset_df, pd.DataFrame(rows)], ignore_index=True)
    print("\n", df["class"].value_counts())
    return {"": df}

def process_matek(data_root, dataset_name, dataset_df, label_type, **kwargs):
    """data_root holds annotations.dat and the class folders (BAS/, EOS/, ...)."""
    info_dir = os.path.join(data_root, "matek_lmu")
    images_dir = os.path.join(data_root, "matek_lmu/images")
    ann = pd.read_csv(os.path.join(info_dir, "annotations.dat"), sep=" ",
                      header=None, names=["path", "label", "r1", "r2"])
 
    rows = []
    for i in tqdm(range(len(ann)), desc="matek"):
        r = ann.iloc[i]
        code = r["label"]
        clss = MATEK_CLASS_MAP[code]
 
        # re-annotation agreement, for building a clean-label subset later
        reannotated = pd.notna(r["r1"])
        unanimous = reannotated and (r["r1"] == code) and (r["r2"] == code)

        rows.append({
            "dataset": dataset_name,
            "image": os.path.abspath(os.path.join(images_dir, r["path"])),
            "class": clss,
            "class_code": code,
            "label_type": label_type,
            "split": "",
            "patient_wise": 0,       # no patient ids in this dataset
            "patient": "",
            "caption": f"a microscopy image of a {clss.replace('_', ' ')}",
            "reannotated": int(reannotated),
            "reannotation_1": r["r1"],
            "reannotation_2": r["r2"],
            "unanimous": int(unanimous),
        })
 
    df = pd.concat([dataset_df, pd.DataFrame(rows)], ignore_index=True)
    print("\n", df["class"].value_counts())
    print(f"\nre-annotated: {df['reannotated'].sum()}, "
          f"unanimous: {df['unanimous'].sum()}")
    return {"": df}


##################  Tissue-level datasets
def process_kather5k(data_root, dataset_name, dataset_df, label_type, **kwargs):
    for clss in tqdm(os.listdir(data_root)):
        clss_root = os.path.join(data_root, clss)
        for patient in os.listdir(clss_root):
            patient_path = os.path.join(clss_root, patient)
            for img in os.listdir(patient_path):
                new_df = pd.DataFrame({
                    "dataset": [dataset_name],
                    "image": [os.path.join(patient_path, img)],
                    "class": [clss],
                    "label_type": [label_type],
                    "split": [""],
                    "patient_wise": [0],
                    "patient": [""],
                    "caption": [f"An H&E image patch of {clss} tissue"]
                })
                dataset_df = pd.concat([dataset_df, new_df], ignore_index=True)
    return dataset_df



DATA_REGISTRY = {
    "acevedo": process_acevedo,
    "helmholtz": process_MLL_Helmholtz,
    "kather5k": process_kather5k,
    "lld": process_lld,
    "wbc_attr": process_wbcattr,
    "matek": process_matek,
}




def prepareData(dataset_key, data_root, output_dir, dataset_name=None, **kwargs):
    print("******" * 10)
    print("Preprocessing starting ....")

    dataset_key = dataset_key.lower()
    dataset_name = dataset_name or dataset_key
    label_type = label_mapper[dataset_key]

    print(
        f"Working on:\n\t- {dataset_key} dataset [{label_type} level]\n"
    )

    try:
        constructor = DATA_REGISTRY[dataset_key]
    except KeyError:
        raise ValueError(f"Unsupported dataset: {dataset_key}")

    os.makedirs(output_dir, exist_ok=True)
    
    tables = constructor(
        data_root=data_root,
        dataset_name=dataset_name,
        dataset_df=pd.DataFrame(columns=BASE_COLUMNS),
        label_type=label_type,
        output_dir=output_dir,
        **kwargs,
    )

    print()
    for suffix, df in tables.items():
        fname = f"{dataset_name}.csv" if not suffix else f"{dataset_name}_{suffix}.csv"
        path = os.path.join(output_dir, fname)
        df.to_csv(path, index=False)
        print(f"{len(df):>7} rows -> {path}")
 
    print("******" * 10)
    return tables



# # --------- Acevedo
# data_root = "/l/users/roba.majzoub/scale/cell-level/"
# output_dir = os.path.join(data_root, "processed_files")
# prepareData("acevedo", data_root=data_root, output_dir=output_dir)
# --------- WBC-Attr
# data_root = "/l/users/roba.majzoub/scale/cell-level"
# output_dir = os.path.join(data_root, "processed_files")
# prepareData("wbc_attr", data_root=data_root, output_dir=output_dir)
# # --------- LLD
# data_root = "/l/users/roba.majzoub/LLD_organized"
# output_dir = "/l/users/roba.majzoub/scale/cell-level/processed_files"
# prepareData("lld", data_root=data_root, dataset_name="lld", output_dir=output_dir)
# # --------- Helmholtz
# data_root = "/l/users/roba.majzoub/scale/cell-level"
# output_dir = os.path.join(data_root, "processed_files")
# prepareData("helmholtz", data_root=data_root, dataset_name="helmholtz", output_dir=output_dir)
# # --------- Matek
data_root = "/l/users/roba.majzoub/scale/cell-level"
output_dir = os.path.join(data_root, "processed_files")
prepareData("matek", data_root=data_root, dataset_name="matek", output_dir=output_dir)