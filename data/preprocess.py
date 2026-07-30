import os
import pandas as pd
import numpy as np
import json
from PIL import Image
from tqdm import tqdm
from labelMaps import (
    WBCATT_ATTRS, WBCATT_LABEL_MAPS, WBCATT_CLASS_MAP,
                        LLD_ATTRS, LLD_ATTR_NA, encode_attr, encode_class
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
wbcClass_imgMapper ={
    "BA":"basophil",
    "EO":"eosinophil",
    "ERB":"erythroblast",
    "MMY":"ig",
    "MY":"ig",
    "PMY":"ig",
    "LY":"lymphocyte",
    "MO":"monocyte",
    "BNE":"neutrophil",
    "PLATELET":"platelet",
}

####### helper functions
# The 7 morphological attributes annotated per cell in the LLD json.

 
# Value used when an attribute is not applicable (co-occurs with class "none").
ATTR_NA = 4
 
 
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
def process_acevedo(data_root, dataset_name, dataset_df, label_type, **kwargs):
    for clss in tqdm(os.listdir(data_root)):
        clss_root = os.path.join(data_root, clss)
        for img in os.listdir(clss_root):
            new_df = pd.DataFrame({
                "dataset": [dataset_name],
                "image": [os.path.join(clss_root, img)],
                "class": [clss],
                "label_type": [label_type],
                "split": [""],
                "patient_wise": [0],
                "patient": [""],
                "caption": [f"a microscopy image of a {clss}"]
            })
            dataset_df = pd.concat([dataset_df, new_df], ignore_index=True)
    return dataset_df



def process_wbcattr(data_root, dataset_name, dataset_df, label_type, **kwargs):
    images_root = os.path.join(data_root, "acevedo")
    out_dir = os.path.join(data_root, "wbc-attr")
    
    rows =[]
    for split in ["train", "val", "test"]:
        info_df = pd.read_csv(os.path.join(data_root,f"wbc-attr/annotations/pbc_attr_v1_{split}.csv"))
        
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
                    "patient_wise": [0],
                    "patient": [""],
                    "caption": f"a microscopy image of a {clss}", 
                    **{a: encode_attr(a, r[a]) for a in WBCATT_ATTRS},
                    **{f"{a}_str": r[a] for a in WBCATT_ATTRS},
                })
    dataset_df = pd.concat([dataset_df, pd.DataFrame(rows)], ignore_index=True)
    dataset_df.to_csv(os.path.join(data_root,f"wbc-attr/wbc_attr.csv"), index=False)
    print(f"{len(dataset_df)} rows -> {out_dir}")
    return dataset_df




def process_MLL_Helmholtz(data_root, dataset_name, dataset_df, label_type, **kwargs):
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
                    "patient_wise": [1],
                    "patient": [patient],
                    "caption": [f"a microscopy image of a {clss}"]
                })
                dataset_df = pd.concat([dataset_df, new_df], ignore_index=True)
    return dataset_df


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
                    if patch is None:
                        continue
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
                    # provenance back to the tile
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
 
 
    paths = {}
    for key, df in [("cells", cell_df), ("tiles", tile_df), ("patients", patient_df)]:
        paths[key] = os.path.join(output_dir, f"{dataset_name}_{key}.csv")
        df.to_csv(paths[key], index=False)
        print(f"{len(df)} {key} -> {paths[key]}")
 
    print("\ncell types:\n", cell_df["class"].value_counts())
    print("\npatients per class:\n", patient_df["class"].value_counts())
    return cell_df, tile_df, patient_df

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
}




def prepareData(dataset_key, **kwargs):
    print("******" * 10)
    print("Preprocessing starting ....")

    dataset_key = dataset_key.lower()
    label_type = label_mapper[dataset_key]

    print(
        f"Working on:\n\t- {dataset_key} dataset [{label_type} level]\n"
    )

    try:
        constructor = DATA_REGISTRY[dataset_key]
    except KeyError:
        raise ValueError(f"Unsupported dataset: {dataset_key}")

    data_root = kwargs["data_root"]
    dataset_name = kwargs["dataset_name"]
    output_dir = kwargs["output_dir"]

    dataset_df = pd.DataFrame(columns=[
        "dataset",
        "image",
        "class",
        "label_type",
        "split",
        "patient_wise",
        "patient",
        "caption"
    ])

    dataset_df = constructor(
        data_root=data_root,
        dataset_name=dataset_name,
        dataset_df=dataset_df,
        label_type=label_type,
        output_dir=output_dir,
    )




data_root = "/l/users/roba.majzoub/scale/cell-level"
prepareData("wbc_attr", data_root=data_root, dataset_name="wbc_attr", output_dir=data_root)
# data_root = "/l/users/roba.majzoub/LLD_organized"
# prepareData("lld", data_root=data_root, dataset_name="lld", output_dir=data_root)