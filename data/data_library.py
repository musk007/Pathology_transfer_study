
"""Torch datasets built on top of the CSVs written by preprocess.py.
These will be used for the feature extraction that will be used later for training and testing.
 
Levels (which CSV is read):
    ""        -> <data_root>/<dataset>.csv          one row = one image
    "cell"    -> <data_root>/<dataset>_cell.csv     one row = one cell crop
    "tile"    -> <data_root>/<dataset>_tile.csv     one row = one field/tile
    "patient" -> <data_root>/<dataset>_patient.csv  one row = one patient (bag)
 
    lld       -> cell / tile / patient
    helmholtz -> cell / patient
    others    -> "" (default)

"fold" is for the fold number (0-4)
"fold_mode" is for data splitting within the fold (train and test)

Use examples
train = PathologyDataset("lld", data_root, level="cell", split="train", transform=tf)
bags  = PathologyDataset("lld", data_root, level="patient", max_bag_size=200, transform=tf)
loader = DataLoader(bags, batch_size=4, collate_fn=bag_collate)
"""


import os
import json
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
 
from data.preprocess import prepareData


def _apply_transform(image, transform):
    """Handles torchvision transforms and HF image processors alike."""
    if transform is None:
        return image
 
    image = transform(image)
    if hasattr(image, "pixel_values"):
        image = image.pixel_values
    elif isinstance(image, dict) and "pixel_values" in image:
        image = image["pixel_values"]
    if isinstance(image, list):
        image = image[0]
    if not isinstance(image, torch.Tensor):
        image = torch.as_tensor(image)
    if isinstance(image, torch.Tensor) and image.ndim == 4:
        image = image.squeeze(0)
    return image


def _csv_path(data_root, dataset_key,level):
    name = f"{dataset_key}_{level}" if level else dataset_key
    return os.path.join(data_root, "preprocessed", f"{name}.csv")
 

class PathologyDataset(Dataset):
    """One row of the CSV = one sample. Use level="patient" for MIL bags."""
 
    def __init__(self, dataset_key, data_root, level="", split=None, fold=None,
                 fold_mode="test", transform=None, class_to_idx=None,
                 max_bag_size=None, bag_source=None, seed=0, **prep_kwargs):
        self.dataset_key = dataset_key
        self.level = level
        self.transform = transform
        self.max_bag_size = max_bag_size
        self.seed = seed
        # breakpoint()
        csv_file = _csv_path(data_root, dataset_key, level)
        if not os.path.isfile(csv_file):
            print(f"{csv_file} not found -> running preprocessing")
            prepareData(dataset_key, data_root=data_root,
                        dataset_name=dataset_key, output_dir=data_root,
                        **prep_kwargs)
        else:
            print(f"Using existing csv: {csv_file}")
        df = pd.read_csv(csv_file)
 
        # official split, when the dataset has one
        if split is not None:
            df = df[df["split"].astype(str) == split]
 
        # patient-wise folds (breakhis, databiox)
        if fold is not None:
            df = df[df["fold"] == fold] if fold_mode == "test" else df[df["fold"] != fold]
 
        self.data_info = df.reset_index(drop=True)
 
        # patient bags: which column holds the list of image paths
        if level == "patient":
            self.bag_source = bag_source or (
                "cell_images" if "cell_images" in self.data_info else "tile_images")
 
        classes = sorted(self.data_info["class"].astype(str).unique())
        self.class_to_idx = class_to_idx or {c: i for i, c in enumerate(classes)}
        self.classes = list(self.class_to_idx)
 
    def __len__(self):
        return len(self.data_info)
 
    def _load(self, path):
        return _apply_transform(Image.open(path).convert("RGB"), self.transform)
 
    def _bag_paths(self, row):
        paths = json.loads(row[self.bag_source])
        if self.max_bag_size and len(paths) > self.max_bag_size:
            g = torch.Generator().manual_seed(self.seed + row.name)
            idx = torch.randperm(len(paths), generator=g)[:self.max_bag_size]
            paths = [paths[i] for i in sorted(idx.tolist())]
        return paths
 
    def __getitem__(self, index):
        row = self.data_info.iloc[index]
        label = str(row["class"])
 
        sample = {
            "label": label,
            "label_id": self.class_to_idx[label],
            "caption": row["caption"],
            "patient": row.get("patient", ""),
            "split": row.get("split", ""),
            "fold": int(row["fold"]) if "fold" in row and pd.notna(row["fold"]) else -1,
            "index": index,
        }
 
        if self.level == "patient":                     # bag of images
            paths = self._bag_paths(row)
            images = [self._load(p) for p in paths]
            sample["image"] = (torch.stack(images)
                               if isinstance(images[0], torch.Tensor) else images)
            sample["image_path"] = paths
            sample["n_instances"] = len(paths)
        else:                                           # single image
            sample["image"] = self._load(row["image"])
            sample["image_path"] = row["image"]
 
        return sample

# ---------------------  For the datasets with cell attributes
class AttributeDataset(PathologyDataset):
    """Adds the morphology attribute columns (wbc_attr, lld) to each sample."""
 
    def __init__(self, *args, attributes=(), **kwargs):
        super().__init__(*args, **kwargs)
        self.attributes = [a for a in attributes if a in self.data_info.columns]
 
    def __getitem__(self, index):
        sample = super().__getitem__(index)
        row = self.data_info.iloc[index]
        sample["attributes"] = {a: row[a] for a in self.attributes}
        return sample

# ----------------------    For datasets with patient-level classes
def bag_collate(batch):
    """Collate for level="patient": bags have different lengths, so keep a list."""
    out = {k: [b[k] for b in batch] for k in batch[0]}
    out["label_id"] = torch.tensor(out["label_id"])
    return out

# --------- ACEVEDO
# acevedo_train = PathologyDataset(
#                         dataset_key='acevedo', 
#                         data_root="/l/users/roba.majzoub/scale", split="train")
# acevedo_test = PathologyDataset(
#                         dataset_key='acevedo', 
#                         data_root="/l/users/roba.majzoub/scale", split="test")
# acevedo_val = PathologyDataset(
#                         dataset_key='acevedo', 
#                         data_root="/l/users/roba.majzoub/scale", split="val")

# --------- DATABIOX
# databiox_train = PathologyDataset(
#                         dataset_key='databiox', 
#                         data_root="/l/users/roba.majzoub/scale", 
#                         level="", fold=0,
#                         fold_mode="train")
# databiox_test = PathologyDataset(
#                         dataset_key='databiox', 
#                         data_root="/l/users/roba.majzoub/scale", 
#                         level="", fold=0,
#                         fold_mode="test")

# # --------- HELMHOLTZ
# helmholtz_train = PathologyDataset(
#                         dataset_key='helmholtz', 
#                         data_root="/l/users/roba.majzoub/scale", 
#                         level="", fold=0,
#                         fold_mode="train")
# helmholtz_test = PathologyDataset(
#                         dataset_key='databiox', 
#                         data_root="/l/users/roba.majzoub/scale", 
#                         level="", fold=0,
#                         fold_mode="test")


# # acevedo_dataset = PathologyDataset(dataset_key, data_root, level="", split=None, fold=None,
# #                  fold_mode="test", transform=None, class_to_idx=None,
# #                  max_bag_size=None, bag_source=None, seed=0, **prep_kwargs)
# print(len(databiox_train))
# # print(len(acevedo_val))
# print(len(databiox_test))
# print(databiox_train.__getitem__(0).keys())
# print(databiox_train.__getitem__(0)["label"])
# print(databiox_train.__getitem__(0)["label_id"])
# print(databiox_train.__getitem__(0)["caption"])
# print(databiox_train.__getitem__(0)["patient"])
# print(databiox_train.__getitem__(0)["index"])
# print(databiox_train.__getitem__(0)["image"].size)
# print(databiox_train.__getitem__(0)["image_path"])