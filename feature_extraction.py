import os
import torch
import torch.nn.functional as F

from tqdm import tqdm
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

######### function for image features
def get_image_features(model, images, model_name):
    if model_name == "phikon":
        features = model(pixel_values=images).pooler_output

    elif model_name == "conch":
        features = model.encode_image(
            images,
            proj_contrast=True,
            normalize=False,
        )

    elif model_name in {"keep", "biomedclip"}:
        features = model.encode_image(images)

    else:
        features = model(images)

    if hasattr(features, "pooler_output"):
        features = features.pooler_output

    elif hasattr(features, "last_hidden_state"):
        features = features.last_hidden_state

    elif isinstance(features, dict):
        features = features.get(
            "pooler_output",
            features.get("last_hidden_state"),
        )

    if isinstance(features, tuple):
        features = features[0]

    if features.ndim == 3:
        features = features[:, 0]

    return features

######### function for text tokenization
def prepare_text_tokens(tokenizer, captions, device):
    tokens = tokenizer(list(captions))

    if hasattr(tokens, "input_ids"):
        tokens = tokens.input_ids

    elif isinstance(tokens, dict):
        tokens = tokens["input_ids"]

    if isinstance(tokens, list):
        token_tensors = [
            torch.as_tensor(token, dtype=torch.long)
            for token in tokens
        ]

        pad_id = getattr(tokenizer, "pad_token_id", 0) or 0

        tokens = pad_sequence(
            token_tensors,
            batch_first=True,
            padding_value=pad_id,
        )

    return tokens.to(device)

######### function for text feature extraction
def get_text_features(model, tokens, model_name):
    if model_name == "conch":
        features = model.encode_text(tokens, normalize=False)
    else:
        features = model.encode_text(tokens)

    if isinstance(features, tuple):
        features = features[0]

    return features


######### function for vision only feature extraction
def extract_image_features(
    model,
    model_name,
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

    all_features = []
    all_labels = []
    all_paths = []
    all_indices = []

    with torch.no_grad():
        for batch in tqdm(
            dataloader,
            desc=f"Extracting {model_name} features",
        ):
            images = batch["image"].to(device)

            features = get_image_features(
                model,
                images,
                model_name,
            )

            all_features.append(features.detach().cpu())
            all_labels.extend(batch["label"])
            all_paths.extend(batch["image_path"])
            all_indices.extend(batch["index"].tolist())

    all_features = torch.cat(all_features, dim=0)

    output_dir = os.path.dirname(output_file)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    torch.save(
        {
            "features": all_features,
            "labels": all_labels,
            "image_paths": all_paths,
            "indices": all_indices,
        },
        output_file,
    )

    print(f"Features saved to: {output_file}")

    return all_features, all_labels, all_paths


######### function for vlm models feature extraction
def extract_vlm_features(
    model,
    model_name,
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
    all_indices = []

    with torch.no_grad():
        for batch in tqdm(
            dataloader,
            desc=f"Extracting {model_name} VLM features",
        ):
            images = batch["image"].to(device)
            captions = list(batch["caption"])

            tokens = prepare_text_tokens(
                tokenizer,
                captions,
                device,
            )

            image_features = get_image_features(
                model,
                images,
                model_name,
            )

            text_features = get_text_features(
                model,
                tokens,
                model_name,
            )

            image_features = F.normalize(image_features, dim=-1)
            text_features = F.normalize(text_features, dim=-1)

            all_image_features.append(image_features.detach().cpu())
            all_text_features.append(text_features.detach().cpu())

            all_labels.extend(batch["label"])
            all_paths.extend(batch["image_path"])
            all_captions.extend(captions)
            all_indices.extend(batch["index"].tolist())

    all_image_features = torch.cat(all_image_features, dim=0)
    all_text_features = torch.cat(all_text_features, dim=0)

    output_dir = os.path.dirname(output_file)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    torch.save(
        {
            "image_features": all_image_features,
            "text_features": all_text_features,
            "labels": all_labels,
            "image_paths": all_paths,
            "captions": all_captions,
            "indices": all_indices,
        },
        output_file,
    )

    print(f"Features saved to: {output_file}")

    return all_image_features, all_text_features