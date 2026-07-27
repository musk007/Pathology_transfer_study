import argparse
import yaml
import torch

from models.model_library import model_constructor
from data.data_library import pathologyDataset
from feature_extraction import (
    extract_image_features,
    extract_vlm_features,
)

parser = argparse.ArgumentParser() 
parser.add_argument( 
    "--config", type=str, 
    required=True, 
    help="Path to the YAML configuration file", 
    ) 
args = parser.parse_args()

with open(args.config, "r") as file:
    config = yaml.safe_load(file)


model_name = config["model"]["name"]
model_type = config["model"]["type"]
checkpoint_path = config["model"].get("checkpoint_path")

model_kwargs = {}

if checkpoint_path:
    model_kwargs["checkpoint_path"] = checkpoint_path


if model_type == "image":
    model, transform = model_constructor(
        model_name=model_name,
        **model_kwargs,
    )

elif model_type == "vlm":
    model, tokenizer, transform = model_constructor(
        model_name=model_name,
        **model_kwargs,
    )

else:
    raise ValueError(f"Unsupported model type: {model_type}")


dataset = pathologyDataset(
    dataset_key=config["dataset"]["key"],
    data_root=config["dataset"]["data_root"],
    transform=transform,
)


device = torch.device(config["extraction"]["device"])


if model_type == "image":
    extract_image_features(
        model=model,
        dataset=dataset,
        output_file=config["output"]["file"],
        batch_size=config["extraction"]["batch_size"],
        num_workers=config["extraction"]["num_workers"],
        device=device,
    )

else:
    extract_vlm_features(
        model=model,
        tokenizer=tokenizer,
        dataset=dataset,
        output_file=config["output"]["file"],
        batch_size=config["extraction"]["batch_size"],
        num_workers=config["extraction"]["num_workers"],
        device=device,
    )

