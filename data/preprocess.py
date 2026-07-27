import os
import pandas as pd
import numpy as np
import json
from PIL import Image
from tqdm import tqdm

label_mapper = {
    "acevedo":"cellular",
    "bach":"tissue",
    "breakhist":"tissue",
    "kather5k":"tissue",
    "kather100k":"tissue",
    "helmholtz":"cellular",
    "lld":"cellular",
    "patchcamelyon":"tissue",
    "databiox":"tissue",
    "matek":"cellular",
    "wbcatt":"cellular"
}


def process_acevedo(data_root, dataset_name, dataset_df, label_type):
    for clss in tqdm(os.listdir(data_root)):
        clss_root = os.path.join(data_root, clss)
        for img in os.listdir(clss_root):
            new_df = pd.DataFrame({
                "dataset": [dataset_name],
                "image": [img],
                "class": [clss],
                "label_type": [label_type],
                "split": [""],
                "patient_wise": [0],
                "patient": [""],
                "caption": [f"An image tile of {clss} WBC."]
            })
            dataset_df = pd.concat([dataset_df, new_df], ignore_index=True)
    return dataset_df


def process_MLL_Helmholtz(data_root, dataset_name, dataset_df, label_type):
    for clss in tqdm(os.listdir(data_root)):
        clss_root = os.path.join(data_root, clss)
        for patient in os.listdir(clss_root):
            patient_path = os.path.join(clss_root, patient)
            for img in os.listdir(patient_path):
                new_df = pd.DataFrame({
                    "dataset": [dataset_name],
                    "image": [img],
                    "class": [clss],
                    "label_type": [label_type],
                    "split": [""],
                    "patient_wise": [1],
                    "patient": [patient],
                    "caption": [f"An image tile of {clss} WBC."]
                })
                dataset_df = pd.concat([dataset_df, new_df], ignore_index=True)
    return dataset_df



def process_kather5k(data_root, dataset_name, dataset_df, label_type):
    for clss in tqdm(os.listdir(data_root)):
        clss_root = os.path.join(data_root, clss)
        for patient in os.listdir(clss_root):
            patient_path = os.path.join(clss_root, patient)
            for img in os.listdir(patient_path):
                new_df = pd.DataFrame({
                    "dataset": [dataset_name],
                    "image": [img],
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
    "kather5k": process_kather5k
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
        label_type=label_type
    )

    output_file = os.path.join(output_dir, f"{dataset_name}.csv")
    dataset_df.to_csv(output_file, index=False)

    print(
        f"\n{dataset_name} preprocessing finished, "
        f"CSV file saved at {output_file}"
    )
    print("******" * 10)

    return dataset_df
