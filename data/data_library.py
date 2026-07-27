from pathlib import Path
import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from preprocess import prepareData
import pandas as pd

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

        data_info = pd.read_csv(output_file)

        if dataset_key in ["helmholtz", "lld"]:
            self.image_paths = [
                os.path.join(
                    image_root, 
                    data_info.iloc[i]["class"], 
                    data_info.iloc[i]["patient"], 
                    data_info.iloc[i]["image"]
                    ) 
                for i in range(len(data_info))]
        else:
            pass
            
        self.labels = data_info["class"].tolist()
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, index):
        image_path = self.image_paths[index]
        image = Image.open(image_path).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)


        return {
            "image": image,
            "label": self.labels[index],
            "image_path": image_path,
        }

transform = transforms.Compose([
        transforms.Resize(size=224, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(size=(224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))
    ])



data_root = "/l/users/roba.majzoub/scale/cell-level"
# image_root = os.path.join(data_root, "acevedo/PBC_dataset_normal_DIB")
# prepareData(
#     "acevedo",
#     data_root=image_root,
#     dataset_name="acevedo",
#     output_dir=os.path.join(data_root, "acevedo"),
# )


# image_root = os.path.join(data_root, "helmholtz/data")
# prepareData(
#     "helmholtz",
#     data_root=image_root,
#     dataset_name="helmholtz",
#     output_dir=os.path.join(data_root, "helmholtz"),
# )
# csv_file_path = "/l/users/roba.majzoub/scale/cell-level/helmholtz/helmholtz.csv"
# helmholtz_data = pathologyDataset("helmholtz", data_root)
helmholtz_data = pathologyDataset("acevedo", data_root)