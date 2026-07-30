from pathlib import Path
import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from .preprocess import prepareData
import pandas as pd
import torch

SUFFIX = {
    "acevedo":"acevedo/PBC_dataset_normal_DIB",
    "helmholtz":"helmholtz/data"
}

class pathologyDataset(Dataset):
    def __init__(self, dataset_key, data_root, transform=None):
        root_suffix = SUFFIX[dataset_key]
        image_root = os.path.join(data_root, root_suffix)

        output_dir = os.path.join(data_root, dataset_key)
        output_file = os.path.join(output_dir, f"{dataset_key}.csv")
        
        if not os.path.isfile(output_file):
            prepareData(
                dataset_key,
                data_root=image_root,
                dataset_name=dataset_key,
                output_dir=output_dir,
            )
        else:
            print("Data csv file present, no need for preprocessing")

        self.data_info = pd.read_csv(output_file)

        self.transform = transform

    def __len__(self):
        return len(self.data_info)

    def __getitem__(self, index):
        image_path = self.data_info.iloc[index]["image"]
        image = Image.open(image_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

            if hasattr(image, "pixel_values"):
                image = image.pixel_values
            elif isinstance(image, dict) and "pixel_values" in image:
                image = image["pixel_values"]

            if isinstance(image, list):
                image = image[0]

            if isinstance(image, torch.Tensor):
                image = image.squeeze(0)

        return {
            "image": image,
            "label": self.data_info.iloc[index]["class"],
            "image_path": image_path,
            "caption": self.data_info.iloc[index]["caption"],
            "patient": self.data_info.iloc[index]["patient"],
            "index": index,
        }