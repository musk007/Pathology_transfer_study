import os
import json
import torch
import torch.nn.functional as F
import numpy as np
 
from tqdm import tqdm
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader
 
from data.data_library import bag_collate

# ------------------------------  Image Features Function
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
 
    elif model_name == "medgemma":
        features = model(pixel_values=images).last_hidden_state.mean(dim=1)

    else:
        features = model(images)

    if getattr(features, "pooler_output", None) is not None:
        features = features.pooler_output
    elif getattr(features, "last_hidden_state", None) is not None:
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
# ------------------------------------------------------------------------
# ------------------------------------------------------------------------


# ------------------------------    Text Tokenization Function
def prepare_text_tokens(tokenizer, captions, device, model_name=None):
    if model_name == "keep":
        tokens = tokenizer(list(captions), padding="max_length",
                           truncation=True, max_length=256, return_tensors="pt")
        return {k: v.to(device) for k, v in tokens.items()}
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
# ------------------------------------------------------------------------
# ------------------------------------------------------------------------


# ------------------------------    Text Feature Extraction
def get_text_features(model, tokens, model_name):
    if model_name == "conch":
        features = model.encode_text(tokens, normalize=False)
    elif model_name == "keep":
        features = model.encode_text(tokens)      # tokens is a dict here
    else:
        features = model.encode_text(tokens)
 
    if isinstance(features, tuple):
        features = features[0]
 
    return features
# ------------------------------------------------------------------------
# ------------------------------------------------------------------------


# ------------------------------    Vision-only Feature Extraction
def extract_image_features(
    model,
    model_name,
    dataset,
    output_file,
    batch_size=32,
    num_workers=4,
    device=None,
    overwrite=False,
    bag_pool="mean",
):
    if os.path.isfile(output_file) and not overwrite:
        print(f"Skipping, already extracted: {output_file}")
        return None
 
    device = device or torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
 
    model = model.to(device)
    model.eval()
 
    dataloader, is_bag = _make_loader(dataset, batch_size, num_workers)
 
    all_features = []
    all_labels = []
    all_paths = []
    all_patients = []
    all_indices = []
    all_sizes = []
    all_splits = []
    all_folds = []
 
    with torch.no_grad():
        for batch in tqdm(
            dataloader,
            desc=f"Extracting {model_name} features",
        ):
            if is_bag:
                # one patient per step: (n_instances, C, H, W)
                images = batch["image"][0].to(device)
                features = []
                for start in range(0, len(images), batch_size):
                    features.append(
                        get_image_features(
                            model,
                            images[start:start + batch_size],
                            model_name,
                        )
                    )
                features = torch.cat(features, dim=0)
 
                if bag_pool == "mean":
                    features = features.mean(dim=0, keepdim=True)
                elif bag_pool == "max":
                    features = features.max(dim=0, keepdim=True).values
                else:                       # keep every instance
                    features = features
 
                all_sizes.append(len(images))
                all_paths.append(batch["image_path"][0])
            else:
                images = batch["image"].to(device)
                features = get_image_features(
                    model,
                    images,
                    model_name,
                )
                all_paths.extend(batch["image_path"])
 
            all_features.append(features.detach().cpu())
            all_labels.extend(batch["label"])
            all_splits.extend([str(s) for s in batch["split"]])
            all_folds.extend([int(f) for f in batch["fold"]])
            all_patients.extend([str(p) for p in batch["patient"]])
            all_indices.extend(
                batch["index"] if is_bag else batch["index"].tolist()
            )
 
    all_features = torch.cat(all_features, dim=0)
 
    payload = {
        "features": all_features,
        "labels": all_labels,
        "patients": all_patients,
        "splits": all_splits,
        "folds": all_folds,
        "image_paths": all_paths,
        "indices": all_indices,
    }
    if is_bag:
        payload["bag_sizes"] = all_sizes
        payload["bag_pool"] = bag_pool
 
    _save(output_file, payload, dataset)
    return all_features, all_labels, all_paths
# ------------------------------------------------------------------------
# ------------------------------------------------------------------------


# ------------------------------    Vlm Models Feature Extraction
def extract_vlm_features(
    model,
    model_name,
    tokenizer,
    dataset,
    output_file,
    batch_size=32,
    num_workers=4,
    device=None,
    overwrite=False,
):
    if os.path.isfile(output_file) and not overwrite:
        print(f"Skipping, already extracted: {output_file}")
        return None
 
    device = device or torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )
 
    model = model.to(device)
    model.eval()
 
    dataloader, is_bag = _make_loader(dataset, batch_size, num_workers)
    if is_bag:
        raise ValueError(
            "VLM extraction expects single images; run level='cell' or 'tile' "
            "and aggregate with aggregate_by_patient()."
        )
 
    all_image_features = []
    all_text_features = []
    all_labels = []
    all_paths = []
    all_patients = []
    all_captions = []
    all_indices = []
    all_splits = []
    all_folds = []
 
    # captions repeat per class, so encode each unique prompt once
    text_cache = {}
 
    with torch.no_grad():
        for batch in tqdm(
            dataloader,
            desc=f"Extracting {model_name} VLM features",
        ):
            images = batch["image"].to(device)
            captions = list(batch["caption"])
 
            new = [c for c in set(captions) if c not in text_cache]
            if new:
                tokens = prepare_text_tokens(tokenizer, new, device, model_name)
                feats = get_text_features(model, tokens, model_name)
                # feats = F.normalize(feats, dim=-1).detach().cpu()
                text_cache.update(dict(zip(new, feats)))
 
            text_features = torch.stack([text_cache[c] for c in captions])
 
            image_features = get_image_features(
                model,
                images,
                model_name,
            )
            # image_features = F.normalize(image_features, dim=-1)
 
            all_image_features.append(image_features.detach().cpu())
            all_text_features.append(text_features)
 
            all_labels.extend(batch["label"])
            all_paths.extend(batch["image_path"])
            all_patients.extend([str(p) for p in batch["patient"]])
            all_splits.extend([str(s) for s in batch["split"]])
            all_folds.extend([int(f) for f in batch["fold"]])
            all_captions.extend(captions)
            all_indices.extend(batch["index"].tolist())
 
    payload = {
        "image_features": torch.cat(all_image_features, dim=0),
        "text_features": torch.cat(all_text_features, dim=0),
        "labels": all_labels,
        "patients": all_patients,
        "splits": all_splits,
        "folds": all_folds,
        "image_paths": all_paths,
        "captions": all_captions,
        "indices": all_indices,
    }
 
    _save(output_file, payload, dataset)
    return payload["image_features"], payload["text_features"]
# ------------------------------------------------------------------------
# ------------------------------------------------------------------------

# ------------------------  shared helpers
def _make_loader(dataset, batch_size, num_workers):
    """level="patient" yields variable-length bags, so it needs bag_collate."""
    is_bag = getattr(dataset, "level", "") == "patient"
    return DataLoader(
        dataset,
        batch_size=1 if is_bag else batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        collate_fn=bag_collate if is_bag else None,
    ), is_bag
 
 
def _save(output_file, payload, dataset):
    payload["class_to_idx"] = dataset.class_to_idx
    payload["dataset_key"] = dataset.dataset_key
    payload["level"] = dataset.level
 
    output_dir = os.path.dirname(output_file)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
 
    torch.save(payload, output_file)
    print(f"Features saved to: {output_file}")
# ------------------------------------------------------------------------
# ------------------------------------------------------------------------


# ------------------------  Build Patient-level Features from Already Extracted Cell/Tile Features
def aggregate_by_patient(feature_file, patient_csv, output_file,
                         source_col="cell_images", pool="mean",
                         group_col=None, min_bag=1):
    """
    Pool instance features into one vector per patient. Cheaper than
    level='patient': reuses the extracted features, no image decoding, and it
    works for VLM payloads too (extract_vlm_features refuses bags).

    This code takes into consideration 3 datasets with patient-level information including:
        - Large Leukemia Dataset (LLD)
        - Helmholtz (AML-MLL)
        - FNAC-Breast 

    group_col : column holding the unit that must not split across folds. At
                patient level each row IS a patient, so grouping on patient is
                a no-op; for a multi-center cohort like FNAC the meaningful
                unit is the study site, since scanner and staining protocol
                vary by site and a model can learn site appearance instead of
                pathology. Pass group_col="site" there.
    min_bag   : drop patients with fewer than this many matched instances.
    """
    import pandas as pd

    data = torch.load(feature_file)
    features = data.get("features", data.get("image_features"))
    index_of = {p: i for i, p in enumerate(data["image_paths"])}

    df = pd.read_csv(patient_csv)
    rows, labels, patients, sizes = [], [], [], []
    folds, splits, groups = [], [], []
    n_empty, n_small, n_unmatched = 0, 0, 0

    for _, r in df.iterrows():
        want = json.loads(r[source_col])
        idx = [index_of[p] for p in want if p in index_of]
        n_unmatched += len(want) - len(idx)

        if not idx:
            n_empty += 1
            continue
        if len(idx) < min_bag:
            n_small += 1
            continue

        bag = features[idx]
        rows.append(bag.mean(0) if pool == "mean" else bag.max(0).values)
        labels.append(str(r["class"]))
        patients.append(str(r["patient"]))
        sizes.append(len(idx))
        folds.append(int(r["fold"]) if "fold" in r and pd.notna(r["fold"]) else -1)
        splits.append(str(r.get("split", "")))
        groups.append(str(r[group_col]) if group_col and group_col in r else "")

    if not rows:
        raise ValueError(
            f"no patient matched any feature in {os.path.basename(feature_file)}. "
            f"The paths in '{source_col}' must match image_paths exactly "
            f"(both absolute). Example wanted: {want[0] if want else 'n/a'}")

    payload = {
        "features": torch.stack(rows),
        "labels": labels,
        "patients": patients,
        "groups": groups,                 # site, when group_col was given
        "bag_sizes": sizes,
        "folds": folds,
        "splits": splits,
        "bag_pool": pool,
        "level": "patient",
        "dataset_key": data.get("dataset_key"),
        "class_to_idx": {c: i for i, c in enumerate(sorted(set(labels)))},
        # provenance: without these the file does not say which instances it
        # came from, and cell- vs tile-derived bags are indistinguishable
        "source_col": source_col,
        "source_file": os.path.basename(feature_file),
        "group_col": group_col or "",
    }

    os.makedirs(os.path.dirname(output_file) or ".", exist_ok=True)
    torch.save(payload, output_file)
    print(f"{len(rows)} patients -> {output_file}")
    print(f"  bag size: median {int(np.median(sizes))}, "
          f"min {min(sizes)}, max {max(sizes)}")
    if n_empty or n_small or n_unmatched:
        print(f"  dropped: {n_empty} with no matched instances, "
              f"{n_small} below min_bag={min_bag}; "
              f"{n_unmatched} instance paths unmatched")
    return payload
# ------------------------------------------------------------------------
# ------------------------------------------------------------------------