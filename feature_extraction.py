import torch 
import pandas as pd 
from tqdm import tqdm 
import os
from models.model_library import model_constructor
from data.data_library import pathologyDataset
from torch.utils.data import DataLoader


def extract_image_features(
    model,
    dataset,
    output_file,
    batch_size=32,
    num_workers=4,
    device=None,
):
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = model.to(device)
    model.eval()

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    all_features = []
    all_labels = []
    all_paths = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Extracting image features"):
            images = batch["image"].to(device)

            # Change this line depending on the model API
            features = model(images)

            # Some models return dictionaries or tuples
            if isinstance(features, dict):
                features = features.get(
                    "pooler_output",
                    features.get("last_hidden_state")
                )

            if isinstance(features, tuple):
                features = features[0]

            # Use CLS token if token-level features are returned
            if features.ndim == 3:
                features = features[:, 0]

            features = features.detach().cpu()

            all_features.append(features)
            all_labels.extend(batch["label"])
            all_paths.extend(batch["image_path"])

    all_features = torch.cat(all_features, dim=0)

    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    torch.save(
        {
            "features": all_features,
            "labels": all_labels,
            "image_paths": all_paths,
        },
        output_file,
    )

    print(f"Features saved to: {output_file}")

    return all_features, all_labels, all_paths


def extract_vlm_features(
    model,
    tokenizer,
    dataset,
    output_file,
    batch_size=32,
    num_workers=4,
    device=None,
):
    device = device or torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    model = model.to(device)
    model.eval()

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
    )

    all_image_features = []
    all_text_features = []
    all_labels = []
    all_paths = []
    all_captions = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Extracting VLM features"):
            images = batch["image"].to(device)
            captions = batch["caption"]

            tokens = tokenizer(
                list(captions),
                padding=True,
                truncation=True,
                return_tensors="pt",
            )

            tokens = {
                key: value.to(device)
                for key, value in tokens.items()
            }

            # Adjust these calls depending on the model API
            image_features = model.encode_image(images)
            text_features = model.encode_text(**tokens)

            image_features = image_features.detach().cpu()
            text_features = text_features.detach().cpu()

            all_image_features.append(image_features)
            all_text_features.append(text_features)

            all_labels.extend(batch["label"])
            all_paths.extend(batch["image_path"])
            all_captions.extend(captions)

    all_image_features = torch.cat(all_image_features, dim=0)
    all_text_features = torch.cat(all_text_features, dim=0)

    os.makedirs(os.path.dirname(output_file), exist_ok=True)

    torch.save(
        {
            "image_features": all_image_features,
            "text_features": all_text_features,
            "labels": all_labels,
            "image_paths": all_paths,
            "captions": all_captions,
        },
        output_file,
    )

    print(f"Features saved to: {output_file}")

    return all_image_features, all_text_features


# # Example image-only usage:

# data_root = "/l/users/roba.majzoub/scale/cell-level"
# model, transform = model_constructor("dinobloom")

# dataset = PathologyDataset(
#     dataset_key="acevedo",
#     data_root=data_root,
#     transform=transform,
# )

# extract_image_features(
#     model=model,
#     dataset=dataset,
#     output_file="features/dinobloom_acevedo.pt",
# )



# Example VLM usage:


# model, tokenizer, transform = model_constructor("keep")

# dataset = PathologyDataset(
#     dataset_key="acevedo",
#     data_root=data_root,
#     transform=transform,
# )

# extract_vlm_features(
#     model=model,
#     tokenizer=tokenizer,
#     dataset=dataset,
#     output_file="features/keep_acevedo.pt",
# )

