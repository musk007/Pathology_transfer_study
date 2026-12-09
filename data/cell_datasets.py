
"""Cell-level dataset preprocessing functions."""
 
import os
import json
import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
 
from data.labelMaps import (
    WBCATT_ATTRS, WBCATT_LABEL_MAPS, WBCATT_CLASS_MAP,
    LLD_ATTRS, LLD_ATTR_NA, encode_attr, encode_class,
    HELMHOLTZ_DIFF_COLS, ACEVEDO_label_MAP, ACEVEDO_CLASS_MAP,
    MATEK_CLASS_MAP, FNAC_ROMAN, FNAC_BINARY, FNAC_CLASS_ID,
    MULTICYTO_ORGAN, MULTICYTO_STAIN, MULTICYTO_CLASS_MAP
)
# -----------------------   Helper functions  -----------------------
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

import re
MULTICYTO_MPP = 0.111          # um/px, Axio Scan.Z1 (dataset description)
_MC_SLIDE_RE = re.compile(r"^(.*?)_?b?0?s0c0x")   # Pap / Feulgen scanner names
_MC_AGNOR_RE = re.compile(r"^([A-Z])_\d+_")       # CCAgT: leading letter = slide


 
def _multicyto_slide(file_name, stain):
    """Slide id from the file name; prefixed by stain so AgNOR letters never
    collide with other collections. Unnamed Feulgen tiles -> '<stain>_unknown'."""
    m = _MC_SLIDE_RE.match(file_name) if "s0c0x" in file_name else _MC_AGNOR_RE.match(file_name)
    sid = m.group(1) if m else ""
    return f"{stain}_{sid or 'unknown'}"

def _slide_folds(base, n_folds, seed):
    """Random slide->fold search: every test fold holds every class, most
    size-balanced assignment wins. Returns {slide: fold} or None."""
    slides = base["patient"].unique()
    counts = pd.crosstab(base["patient"], base["class"]).loc[slides].to_numpy()
    rng = np.random.default_rng(seed)
    best, best_cost = None, np.inf
    for _ in range(20000):
        f = rng.integers(0, n_folds, len(slides))
        per_fold = np.stack([counts[f == k].sum(0) for k in range(n_folds)])
        if (per_fold == 0).any():
            continue
        cost = np.abs(per_fold / per_fold.sum(0, keepdims=True) - 1 / n_folds).sum()
        if cost < best_cost:
            best, best_cost = f, cost
    return None if best is None else dict(zip(slides, best))

# ----------------------------------------------------------------------
# ----------------------------------------------------------------------


# -----------------------   Preprocessing functions  -----------------------
# --------------   acevedo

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
# ----------------------------------------------------------------------
# ----------------------------------------------------------------------


# --------------   WBCAttr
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
# ----------------------------------------------------------------------
# ----------------------------------------------------------------------


# --------------   MLL-Helmholtz
def process_MLL_Helmholtz(data_root, dataset_name, dataset_df, label_type,
    output_dir=None, metadata_file=None, n_folds=5, seed=0, **kwargs):
 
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
 

    #### creating the folds
    patient_df = patient_df.reset_index(drop=True)   # merge may shift the index
    patient_df["fold"] = -1
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for fold, (_, test_idx) in enumerate(skf.split(patient_df, patient_df["class"])):
        patient_df.loc[test_idx, "fold"] = fold

    # copy each patient's fold down to its cells
    cell_df["fold"] = cell_df["patient"].map(
        dict(zip(patient_df["patient"], patient_df["fold"])))


    print("\ncells per class:\n", cell_df["class"].value_counts())
    print("\npatients per class:\n", patient_df["class"].value_counts())
    print("\npatients per class per fold:")
    print(pd.crosstab(patient_df["class"], patient_df["fold"]))
    return {"cell": cell_df, "patient": patient_df}
# ----------------------------------------------------------------------
# ----------------------------------------------------------------------


# --------------   LLD

def process_lld(data_root, dataset_name, dataset_df, label_type,
                output_dir=None, crop=True, margin=0.0, min_size=16, **kwargs):
    image_dir = os.path.join(data_root, "lld/images")
    crop_dir = os.path.join(output_dir or data_root, "cell_crops")
    os.makedirs(crop_dir, exist_ok=True)
 
    rows = []
    tile_rows = []
    for split in ["train", "test"]:
        ann_file = os.path.join(data_root, "lld/annotations", f"{split}.json")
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
# ----------------------------------------------------------------------
# ----------------------------------------------------------------------


# --------------   MAtek (LMU)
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
# ----------------------------------------------------------------------
# ----------------------------------------------------------------------


# --------------   FNAC
def process_fnac(data_root, dataset_name, dataset_df, label_type,
                 binary_map=None, stains=("MGG", "PAP"),
                 n_folds=5, seed=0, **kwargs):
    root = os.path.join(data_root, "fnac")
    binary_map = binary_map or FNAC_BINARY

    meta = pd.read_csv(os.path.join(root, "metadata", "master_metadata.csv"))
    meta = meta[meta["stain_type"].isin(stains)]
    by_slide = meta.set_index("slide_number").to_dict("index")

    rows = []
    for slide_dir in tqdm(sorted(os.listdir(os.path.join(root, "patches"))),
                          desc="fnac"):
        info = by_slide.get(slide_dir)
        if info is None:
            continue
        for roman, cat in FNAC_ROMAN.items():
            clss = binary_map.get(cat)
            if clss is None:                       # excluded category
                continue
            cls_dir = os.path.join(root, "patches", slide_dir, roman)
            if not os.path.isdir(cls_dir):
                continue
            for img in sorted(os.listdir(cls_dir)):
                rows.append({
                    "dataset": dataset_name,
                    "image": os.path.abspath(os.path.join(cls_dir, img)),
                    "class": clss,
                    "class_id": FNAC_CLASS_ID[clss],
                    "label_type": label_type,
                    "split": "",
                    "patient_wise": 1,
                    "patient": info["patient_id"],
                    "caption": f"a {info['stain_type']}-stained cytology patch of "
                               f"breast FNA, {clss}",
                    "organ": "Breast",
                    "slide": slide_dir,
                    "stain": info["stain_type"],
                    "site": info["study_site"],
                    "yokohama": cat,
                    "magnification": str(info["scan_magnification"]),
                    "mpp": info["mpp"],
                })

    df = pd.DataFrame(rows)

    # ---- folds assigned ONCE, at patient level; every subset inherits them
    paired = {p for p, n in df.groupby("patient")["stain"].nunique().items() if n > 1}
    pat = (df.groupby("patient")
             .agg(label=("class", lambda s: s.value_counts().index[0]))
             .reset_index())
    pat["is_paired"] = pat["patient"].isin(paired)
    # stratify on label AND pairing, so paired patients land in every fold
    pat["strat"] = pat["label"] + "_" + pat["is_paired"].astype(str)

    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    pat["fold"] = -1
    for fold, (_, te) in enumerate(skf.split(pat, pat["strat"])):
        pat.loc[te, "fold"] = fold

    fold_of = dict(zip(pat["patient"], pat["fold"]))
    df["fold"] = df["patient"].map(fold_of)

    # ---- paired subset, count-matched within each (patient, class)
    rng = np.random.default_rng(seed)
    keep = []
    sub = df[df["patient"].isin(paired)]
    for (p, c), grp in sub.groupby(["patient", "class"]):
        counts = grp["stain"].value_counts()
        if len(counts) < 2:            # class present in only one stain -> drop
            continue
        n = int(counts.min())
        for stain, g in grp.groupby("stain"):
            idx = rng.choice(g.index.values, n, replace=False)
            keep.extend(idx.tolist())

    pair_df = df.loc[sorted(keep)].copy()
    mgg = pair_df[pair_df["stain"] == "MGG"].reset_index(drop=True)
    pap = pair_df[pair_df["stain"] == "PAP"].reset_index(drop=True)

    out = pd.concat([dataset_df, df], ignore_index=True)

    print(f"\n{len(df)} patches, {df['slide'].nunique()} WSIs, "
          f"{df['patient'].nunique()} patients, {df['site'].nunique()} sites")
    print("\nclass x stain:\n", pd.crosstab(df["class"], df["stain"]))
    print("\nclass per fold:\n", pd.crosstab(df["fold"], df["class"]))
    print(f"\npaired: {len(paired)} patients, MGG {len(mgg)} / PAP {len(pap)} patches")
    print("\npaired MGG per fold:\n", pd.crosstab(mgg["fold"], mgg["class"]))
    print("\npaired PAP per fold:\n", pd.crosstab(pap["fold"], pap["class"]))
    assert (pd.crosstab(mgg["fold"], mgg["class"]).values ==
            pd.crosstab(pap["fold"], pap["class"]).values).all(), "stain counts differ"

    # ---- patient-level table for Level 3
    pm = pd.read_csv(os.path.join(root, "metadata", "patient_metadata.csv"))
    pm = pm[pm["total_patch_count"] > 0]            # 10 patients have no crops

    bags = df.groupby("patient")["image"].apply(list)
    prow = []
    for r in pm.itertuples(index=False):
        imgs = bags.get(r.patient_id)
        if not imgs:
            continue
        prow.append({
            "dataset": dataset_name,
            "patient": r.patient_id,
            "class": "cancerous" if r.diagnosis_group == "Cancerous" else "non_cancerous",
            "class_id": 1 if r.diagnosis_group == "Cancerous" else 0,
            "label_type": label_type,
            "split": "",
            "patient_wise": 1,
            "site": r.study_site,
            "yokohama": r.yokohama_category,
            "n_patches": len(imgs),
            "stains": ("both" if r.mgg_wsi_count > 0 and r.pap_wsi_count > 0
                       else "mgg" if r.mgg_wsi_count > 0 else "pap"),
            "caption": f"a breast FNA cytology case, "
                       f"{'malignant' if r.diagnosis_group == 'Cancerous' else 'benign'}",
            "cell_images": json.dumps(imgs),
            "image": imgs[0],               # placeholder; bags use cell_images
        })

    pdf = pd.DataFrame(prow)

    # folds grouped by STUDY SITE, not patient: scanner and staining protocol
    # vary by site, so patient-grouped folds still let a model learn site
    # appearance rather than pathology
    sgkf_p = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    pdf["fold"] = -1
    for fold, (_, te) in enumerate(sgkf_p.split(pdf, pdf["class"], pdf["site"])):
        pdf.iloc[te, pdf.columns.get_loc("fold")] = fold

    print(f"\npatient level: {len(pdf)} patients, {pdf['site'].nunique()} sites")
    print(pd.crosstab(pdf["fold"], pdf["class"]))
    print("\nstain composition vs label:")
    print(pd.crosstab(pdf["stains"], pdf["class"], normalize="index").round(3))

    return {"": df, "paired_mgg": mgg, "paired_pap": pap, "patient": pdf}
    
# ----------------------------------------------------------------------
# ----------------------------------------------------------------------


# --------------   MultiCyto

def process_multicyto(data_root, dataset_name, dataset_df, label_type,
                      output_dir=None, fov_um=16.0, mpp=MULTICYTO_MPP,
                      pad=False, fold_stains=("agnor",), n_folds=5, seed=0,
                      write_crops=True, **kwargs):
    """
    One nucleus-centred crop per retained annotation, fov_um wide (16 um =
    144 px at 0.111 um/px, the same physical FoV as the PanNuke/NuCLS crops).
    One CSV per stain: multicyto_pap / _agnor / _feulgen.
 
    SPLITS. The official train/val/test splits share slides (checked on val and
    test: every slide appears in both), so they are patch-level, not
    patient-level. For stains in `fold_stains` we assign slide-grouped folds;
    linear_probe.py then uses `fold` instead of `split`. Other stains keep
    fold = -1 and fall back to the official split, which must be reported as
    slide-overlapping.
    """
    root = os.path.join(data_root, "multiCyto")
    crop_root = os.path.join(output_dir or root, "multicyto_crops")
    win = int(round(fov_um / mpp))
    half = win // 2
 
    rows, dropped, excluded = [], 0, {}
    for split in ["train", "val", "test"]:
        ann_file = os.path.join(root, "coco_format", f"{split}_unified.json")
        if not os.path.exists(ann_file):
            print(f"WARNING: {ann_file} missing, skipping {split}")
            continue
        info = json.load(open(ann_file))
        cats = {c["id"]: c["name"] for c in info["categories"]}
 
        # json names do not always match the on-disk extension (.png vs .tiff)
        img_dir = os.path.join(root, split, "images")
        on_disk = {os.path.splitext(f)[0]: os.path.join(img_dir, f)
                   for f in os.listdir(img_dir)}
 
        by_image = {}
        for a in info["annotations"]:
            by_image.setdefault(a["image_id"], []).append(a)
 
        for im in tqdm(info["images"], desc=f"multicyto/{split}"):
            anns = by_image.get(im["id"], [])
            keep = []
            for a in anns:
                m = MULTICYTO_CLASS_MAP.get(cats[a["category_id"]])
                if m is None:
                    excluded[cats[a["category_id"]]] = excluded.get(cats[a["category_id"]], 0) + 1
                else:
                    keep.append((a, *m))
            if not keep:
                continue
 
            stem = os.path.splitext(im["file_name"])[0]
            src = on_disk.get(stem)
            if src is None:
                print(f"  missing image: {im['file_name']}")
                continue
            image = np.asarray(Image.open(src).convert("RGB")) if write_crops else None
            h, w = im["height"], im["width"]
 
            for a, stain, clss in keep:
                x, y, bw, bh = a["bbox"]
                cx, cy = int(round(x + bw / 2)), int(round(y + bh / 2))
                inside = cx - half >= 0 and cy - half >= 0 and cx - half + win <= w and cy - half + win <= h
                if not inside and not pad:
                    dropped += 1
                    continue
 
                path = os.path.join(crop_root, stain, clss, f"{stem}_inst{a['id']}.png")
                if write_crops and not os.path.exists(path):
                    os.makedirs(os.path.dirname(path), exist_ok=True)
                    crop = np.zeros((win, win, 3), np.uint8)
                    y0, x0 = cy - half, cx - half
                    ys, xs = max(0, y0), max(0, x0)
                    ye, xe = min(h, y0 + win), min(w, x0 + win)
                    crop[ys - y0:ye - y0, xs - x0:xe - x0] = image[ys:ye, xs:xe]
                    Image.fromarray(crop).save(path)
 
                rows.append({
                    "dataset": dataset_name,
                    "image": os.path.abspath(path),
                    "class": clss,
                    "label_type": label_type,
                    "split": split,
                    "patient_wise": 1,
                    "patient": _multicyto_slide(im["file_name"], stain),  # slide
                    "caption": f"a {MULTICYTO_STAIN[stain]}-stained cytology image "
                               f"of a {clss.replace('_', ' ')} cell, "
                               f"{MULTICYTO_ORGAN[stain].lower()}",
                    "organ": MULTICYTO_ORGAN[stain],
                    "stain": MULTICYTO_STAIN[stain],
                    "source_image": src,
                    "annotation_id": a["id"],
                    "bbox_xywh": json.dumps(a["bbox"]),
                    "fov_um": fov_um,
                    "mpp": mpp,
                })
 
    df = pd.DataFrame(rows)
    print(f"\n{len(df)} crops kept; {dropped} dropped (window outside image)")
    print("excluded categories:", dict(sorted(excluded.items(), key=lambda kv: -kv[1])))
 
    out = {}
    for stain, g in df.groupby(df["stain"].map({v: k for k, v in MULTICYTO_STAIN.items()})):
        g = g.reset_index(drop=True)
        classes = sorted(g["class"].unique())
        g["class_id"] = g["class"].map({c: i for i, c in enumerate(classes)})
        k = n_folds.get(stain, 5) if isinstance(n_folds, dict) else n_folds
        fold_of = (_slide_folds(g, k, seed)
                   if stain in fold_stains and g["patient"].nunique() >= k else None)
        g["fold"] = g["patient"].map(fold_of) if fold_of else -1
        if fold_of:
            print(f"\n[{stain}] slide-grouped folds ({k}):\n",
                  pd.crosstab(g["fold"], g["class"]))
        elif stain in fold_stains:
            print(f"WARNING [{stain}]: no valid {k}-fold slide assignment; official split kept")
 
        # the slide-label structure decides what any split can measure
        print(f"\n[{stain}] {g['patient'].nunique()} slides; class x slide:")
        print(pd.crosstab(g["patient"], g["class"]))
        shared = set.intersection(*[set(s) for _, s in g.groupby("split")["patient"]])
        print(f"[{stain}] slides present in every official split: {len(shared)}")
        out[stain] = pd.concat([dataset_df, g], ignore_index=True)
    return out    
# ----------------------------------------------------------------------
# ----------------------------------------------------------------------

# --------------   MultiCyto multi-FoV (scale sweep)



def process_multicyto_fov(data_root, dataset_name, dataset_df, label_type,
                          output_dir=None, fovs=(16, 32, 48), out_mpp=0.25,
                          mpp=MULTICYTO_MPP, fold_stains=("agnor",),
                          n_folds=5, seed=0, **kwargs):
    """Same nuclei at every FoV: a nucleus is kept only if its LARGEST window
    fits in the tile. Crops resampled to out_mpp (0.25 = PanNuke/NuCLS sweep).
    One CSV per stain and FoV: <dataset_name>_<stain>_<fov>um."""
    root = os.path.join(data_root, "multiCyto")
    crop_root = os.path.join(output_dir or root, "multicyto_fov_crops")
    fovs = sorted(fovs)
    win_of = {f: int(round(f / mpp)) for f in fovs}
    big = win_of[fovs[-1]]

    rows, dropped = [], 0
    for split in ["train", "val", "test"]:
        ann_file = os.path.join(root, "coco_format", f"{split}_unified.json")
        if not os.path.exists(ann_file):
            print(f"WARNING: {ann_file} missing, skipping {split}")
            continue
        info = json.load(open(ann_file))
        cats = {c["id"]: c["name"] for c in info["categories"]}
        img_dir = os.path.join(root, split, "images")
        on_disk = {os.path.splitext(f)[0]: os.path.join(img_dir, f)
                   for f in os.listdir(img_dir)}
        by_image = {}
        for a in info["annotations"]:
            by_image.setdefault(a["image_id"], []).append(a)

        for im in tqdm(info["images"], desc=f"multicyto_fov/{split}"):
            keep = [(a, *MULTICYTO_CLASS_MAP[cats[a["category_id"]]])
                    for a in by_image.get(im["id"], [])
                    if MULTICYTO_CLASS_MAP.get(cats[a["category_id"]])]
            stem = os.path.splitext(im["file_name"])[0]
            src = on_disk.get(stem)
            if not keep or src is None:
                continue
            image = np.asarray(Image.open(src).convert("RGB"))
            h, w = image.shape[:2]

            for a, stain, clss in keep:
                x, y, bw, bh = a["bbox"]
                cx, cy = int(round(x + bw / 2)), int(round(y + bh / 2))
                if not (cx - big // 2 >= 0 and cy - big // 2 >= 0 and
                        cx - big // 2 + big <= w and cy - big // 2 + big <= h):
                    dropped += 1
                    continue
                for fov in fovs:
                    win = win_of[fov]
                    y0, x0 = cy - win // 2, cx - win // 2
                    path = os.path.join(crop_root, stain, f"{fov:g}um", clss,
                                        f"{stem}_inst{a['id']}.png")
                    if not os.path.exists(path):
                        os.makedirs(os.path.dirname(path), exist_ok=True)
                        crop = Image.fromarray(np.ascontiguousarray(
                            image[y0:y0 + win, x0:x0 + win]))
                        if out_mpp:
                            px = int(round(fov / out_mpp))
                            crop = crop.resize((px, px), Image.BILINEAR)
                        crop.save(path)
                    rows.append({
                        "dataset": dataset_name, "image": os.path.abspath(path),
                        "class": clss, "label_type": label_type, "split": split,
                        "patient_wise": 1,
                        "patient": _multicyto_slide(im["file_name"], stain),
                        "caption": f"a {MULTICYTO_STAIN[stain]}-stained cytology image "
                                   f"centred on a {clss.replace('_', ' ')} cell, "
                                   f"{MULTICYTO_ORGAN[stain].lower()}",
                        "organ": MULTICYTO_ORGAN[stain], "stain": MULTICYTO_STAIN[stain],
                        "nucleus_uid": f"{stem}_{a['id']}", "fov_um": fov,
                        # centre-nucleus box, normalised crop coords (for centre pooling)
                        "bbox_y0": round(max((y - y0) / win, 0), 4),
                        "bbox_x0": round(max((x - x0) / win, 0), 4),
                        "bbox_y1": round(min((y + bh - y0) / win, 1), 4),
                        "bbox_x1": round(min((x + bw - x0) / win, 1), 4),
                        "mpp": out_mpp or mpp,
                    })

    df = pd.DataFrame(rows)
    print(f"\n{df['nucleus_uid'].nunique()} nuclei kept at every FoV, {dropped} dropped")

    out = {}
    inv = {v: k for k, v in MULTICYTO_STAIN.items()}
    for stain, g in df.groupby(df["stain"].map(inv)):
        g = g.reset_index(drop=True)
        g["class_id"] = g["class"].map({c: i for i, c in enumerate(sorted(g["class"].unique()))})
        base = g[g["fov_um"] == fovs[0]]                      # one row per nucleus
        k = n_folds.get(stain, 5) if isinstance(n_folds, dict) else n_folds
        fold_of = (_slide_folds(base, k, seed)
                   if stain in fold_stains and base["patient"].nunique() >= k else None)
        g["fold"] = g["patient"].map(fold_of) if fold_of else -1   # same fold at every FoV
        print(f"\n[{stain}] nuclei per class:\n", base["class"].value_counts())
        for fov in fovs:
            out[f"{stain}_{fov:g}um"] = pd.concat(
                [dataset_df, g[g["fov_um"] == fov]], ignore_index=True)
    return out

# ----------------------------------------------------------------------
# ----------------------------------------------------------------------
# ----------------  RIVA (conventional Pap smear) multi-FoV
# Reuses the helpers from the tissue-level file; fix the module path if needed.
from data.tissue_datasets import _fits, _fov_crop, _save, _split_by_fov, FOV_UM
 
RIVA_DIR = "PAR/romanowsky/riva-cervical-cytology-challenge-track-a-isbi-final-evaluation"
RIVA_MPP = 0.25          # um/px, Grundium Ocus 40 at 40x -> same as PanNuke, no resampling
RIVA_BOX = 100           # every annotation is a fixed 100x100 px box centred on (x, y)
 
def process_riva_fov(data_root, dataset_name, dataset_df, label_type,
                     output_dir=None, fovs=FOV_UM, riva_dir=RIVA_DIR,
                     splits=("train", "val"), **kwargs):
    """x, y in the CSVs are box centres (x spans ~2..1020 with width 100).
    test/ has no labels, so only train/val are processed (official, patient-disjoint)."""
    image_root = os.path.join(data_root, riva_dir)
    crop_root = os.path.join(output_dir or image_root, "fov_crops", "riva")
    big = int(round(max(fovs) / RIVA_MPP))
    rows, dropped = [], 0
 
    for split in splits:
        ann = pd.read_csv(os.path.join(image_root, "annotations", f"{split}.csv"))
        img_dir = os.path.join(image_root, "images", split)
 
        for fname, grp in tqdm(ann.groupby("image_filename"), desc=f"riva_fov/{split}"):
            img_path = os.path.join(img_dir, fname)
            if not os.path.exists(img_path):
                continue
            image = np.asarray(Image.open(img_path).convert("RGB"), np.uint8)
            h, w = image.shape[:2]
            stem = os.path.splitext(fname)[0]
            patient = stem.rsplit("_", 1)[0]          # LSIL_45_3 -> LSIL_45, HSIL_LSIL_2_6 -> HSIL_LSIL_2
            smear_dx = patient.rsplit("_", 1)[0]      # slide-level diagnosis
 
            for idx, r in grp.iterrows():
                cy, cx = int(round(r["y"])), int(round(r["x"]))
                if not _fits(h, w, cy, cx, big):
                    dropped += 1
                    continue
                hy, hx = int(r["height"]) // 2, int(r["width"]) // 2
                bbox = (max(cy - hy, 0), max(cx - hx, 0), min(cy + hy, h), min(cx + hx, w))
                clss = str(r["class_name"])
                name = f"{stem}_inst{int(idx):05d}.png"
 
                for fov in fovs:
                    crop, nb = _fov_crop(image, cy, cx, bbox, fov, RIVA_MPP)
                    path = os.path.join(crop_root, f"{fov}um", clss, name)
                    _save(crop, path)
                    rows.append({
                        "dataset": dataset_name, "image": os.path.abspath(path),
                        "class": clss, "class_id": int(r["class"]),
                        "label_type": label_type, "split": split,
                        "patient_wise": 1, "patient": patient,
                        "smear_diagnosis": smear_dx,
                        "caption": f"a Pap-stained image centred on a {clss} cell "
                                   f"in a cervical smear",
                        "organ": "Cervix", "source_patch": stem,
                        "instance_id": int(idx), "nucleus_uid": f"{stem}_{int(idx)}",
                        "centroid_y": cy, "centroid_x": cx,
                        "fov_um": fov, **nb,
                        "magnification": "40x", "stain": "Papanicolaou",
                    })
    return _split_by_fov(dataset_df, rows, list(fovs), dropped)
# ----------------------------------------------------------------------
# ----------------------------------------------------------------------

CELL_REGISTRY = {
    "acevedo": process_acevedo,
    "helmholtz": process_MLL_Helmholtz,
    "lld": process_lld,
    "wbc_attr": process_wbcattr,
    "matek": process_matek,
    "fnac": process_fnac,
    "multicyto": process_multicyto,
    "multicyto_fov": process_multicyto_fov,
    "riva_fov": process_riva_fov,
}