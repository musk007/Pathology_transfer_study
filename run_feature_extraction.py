import argparse
import yaml
import torch
import os
import gc

from encoders.model_library import model_constructor
from data.data_library import PathologyDataset
from feature_extraction import (
    extract_image_features,
    extract_vlm_features,
    aggregate_by_patient
)
parser = argparse.ArgumentParser()
parser.add_argument(
    "--config",
    type=str,
    required=True,
    help="Path to the YAML configuration file",
)

parser.add_argument("--overwrite", action="store_true",
                    help="Re-extract even if the .pt already exists")
args = parser.parse_args()

with open(args.config, "r") as file:
    config = yaml.safe_load(file)



data_root = config["data"]["data_root"]
datasets_cfg = config["data"]["datasets"]
output_dir = config["output"]["directory"]
 
extraction = config["extraction"]
device = torch.device(extraction["device"]
                      if torch.cuda.is_available() else "cpu")
 
 

def tag(ds_cfg):
    """Unique name per dataset view, so lld_cell and lld_tile do not collide."""
    parts = [ds_cfg["key"]]
    for field in ["level", "split"]:
        if ds_cfg.get(field):
            parts.append(str(ds_cfg[field]))
    if ds_cfg.get("fold") is not None:
        parts.append(f"fold{ds_cfg['fold']}-{ds_cfg.get('fold_mode', 'test')}")
    return "_".join(parts)

for model_config in config["models"]:
    model_name = model_config["name"]
    model_type = model_config["type"]
    checkpoint_path = model_config.get("checkpoint_path")

    model_kwargs = {}

    if checkpoint_path:
        model_kwargs["checkpoint_path"] = checkpoint_path

    tokenizer = None
    if model_type == "image":
        model, transform = model_constructor(model_name=model_name, **model_kwargs)
    elif model_type == "vlm":
        model, tokenizer, transform = model_constructor(model_name=model_name,
                                                        **model_kwargs)
    else:
        raise ValueError(f"Unsupported model type: {model_type}")
    for ds_cfg in datasets_cfg:
        output_file = os.path.join(output_dir, f"{model_name}_{tag(ds_cfg)}.pt")

        if os.path.isfile(output_file) and not args.overwrite:
            print(f"Skipping, already extracted: {output_file}")
            continue

        dataset = PathologyDataset(
            dataset_key=ds_cfg["key"],
            data_root=data_root,
            level=ds_cfg.get("level"),
            split=ds_cfg.get("split"),
            fold=ds_cfg.get("fold"),
            fold_mode=ds_cfg.get("fold_mode", "test"),
            max_bag_size=ds_cfg.get("max_bag_size"),
            transform=transform,
        )
        print(f"\n{model_name} | {tag(ds_cfg)} | {len(dataset)} samples")

        common = dict(
            model=model,
            model_name=model_name,
            dataset=dataset,
            output_file=output_file,
            batch_size=extraction["batch_size"],
            num_workers=extraction["num_workers"],
            device=device,
            overwrite=args.overwrite,
        )

        if model_type == "image":
            extract_image_features(**common,
                                bag_pool=extraction.get("bag_pool", "mean"))
        else:
            extract_vlm_features(tokenizer=tokenizer, **common)

        del dataset
        gc.collect()
    
    model.cpu()
    del model
    torch.cuda.empty_cache()
    gc.collect()

for agg in config.get("aggregate", []):
    key = agg["dataset"]
    lvl = agg.get("source_level", "") or ""
    src_tag = f"{key}_{lvl}" if lvl else key          # fnac has no level suffix
    patient_csv = os.path.join(data_root, "preprocessed", f"{key}_patient.csv")

    if not os.path.isfile(patient_csv):
        print(f"aggregate {key}: no {patient_csv}, skipping")
        continue

    for model_config in config["models"]:
        m = model_config["name"]
        src = os.path.join(output_dir, f"{m}_{src_tag}.pt")
        dst = os.path.join(output_dir, f"{m}_{key}_patient.pt")

        if not os.path.isfile(src):
            print(f"aggregate {key}: no source {os.path.basename(src)}, skipping")
            continue
        if os.path.isfile(dst):
            continue
        aggregate_by_patient(src, patient_csv, dst,
                             source_col=agg.get("source_col", "cell_images"),
                             pool=config["extraction"].get("bag_pool", "mean"),
                             group_col=agg.get("group_col"))