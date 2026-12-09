"""Entry point: preprocess every dataset listed in the preprocess_config file.

    python preprocess.py --config config.yaml
    python preprocess.py --config config.yaml --datasets lld pannuke   # subset

Expected layout:
    <data_root>/cell-level/<dataset>/...
    <data_root>/tissue-level/<dataset>/...
CSVs are written to <data_root> (or output_dir from the config).
"""

import os
import json
import argparse
import pandas as pd

import data.cell_datasets
import data.tissue_datasets

label_mapper = {
    "acevedo": "cellular",
    "helmholtz": "cellular",
    "lld": "cellular",
    "matek": "cellular",
    "wbc_attr": "cellular",
    "bach": "tissue",
    "breakhis": "tissue",
    "kather5k": "tissue",
    "kather100k": "tissue",
    "patchcamelyon": "tissue",
    "databiox": "tissue",
    "pannuke": "tissue",
    "pannuke_crops": "tissue",
    "nucls": "tissue",
    "tcga-til": "tissue",
    "fnac": "cellular",
    "pannuke_fov": "tissue",
    "nucls_fov": "tissue",
    "multicyto": "cellular",
    "multicyto_fov": "cellular",
    "riva_fov": "cellular",
}

# level -> (folder under data_root, registry of processing functions)
LEVEL_DIRS = {"cellular": "cell-level", "tissue": "tissue-level"}
LEVEL_REGISTRY = {
    "cellular": data.cell_datasets.CELL_REGISTRY,
    "tissue": data.tissue_datasets.TISSUE_REGISTRY,
}

BASE_COLUMNS = ["dataset", "image", "class", "label_type",
                "split", "patient_wise", "patient", "caption"]


def load_config(path):
    if path.endswith((".yaml", ".yml")):
        import yaml
        with open(path) as f:
            return yaml.safe_load(f)
    with open(path) as f:
        return json.load(f)


def prepareData(dataset_key, data_root, output_dir, dataset_name=None, **kwargs):
    print("******" * 10)
    print("Preprocessing starting ....")

    dataset_key = dataset_key.lower()
    dataset_name = dataset_name or dataset_key

    try:
        label_type = label_mapper[dataset_key]
    except KeyError:
        raise ValueError(f"No level mapping for dataset: {dataset_key}")

    try:
        constructor = LEVEL_REGISTRY[label_type][dataset_key]
    except KeyError:
        raise ValueError(f"Unsupported dataset: {dataset_key}")

    # each dataset lives in <data_root>/<level folder>/<dataset>/
    level_root = os.path.join(data_root, LEVEL_DIRS[label_type])

    print(f"Working on:\n\t- {dataset_key} dataset [{label_type} level]"
          f"\n\t- root: {level_root}\n")

    os.makedirs(output_dir, exist_ok=True)

    tables = constructor(
        data_root=level_root,
        dataset_name=dataset_name,
        dataset_df=pd.DataFrame(columns=BASE_COLUMNS),
        label_type=label_type,
        output_dir=output_dir,
        **kwargs,
    )

    print()
    for suffix, df in tables.items():
        fname = f"{dataset_name}.csv" if not suffix else f"{dataset_name}_{suffix}.csv"
        path = os.path.join(output_dir, fname)
        df.to_csv(path, index=False)
        print(f"{len(df):>7} rows -> {path}")

    print("******" * 10)
    return tables


def run(config, only=None):
    data_root = config["data_root"]
    output_dir = config.get("output_dir") or data_root
    options = config.get("options") or {}
    datasets = only or config["datasets"]

    done, failed = [], []
    for key in datasets:
        try:
            prepareData(key, data_root=data_root, output_dir=output_dir,
                        **options.get(key, {}))
            done.append(key)
        except Exception as e:
            print(f"FAILED {key}: {type(e).__name__}: {e}\n")
            failed.append(key)

    print(f"\nfinished: {len(done)}/{len(datasets)}  -> {output_dir}")
    if failed:
        print(f"failed: {failed}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--datasets", nargs="+", default=None,
                        help="subset of the datasets in the config")
    args = parser.parse_args()

    run(load_config(args.config), only=args.datasets)



# --------- previous manual calls, kept for reference
# # --------- Acevedo
# data_root = "/l/users/roba.majzoub/scale/cell-level/"
# output_dir = os.path.join(data_root, "processed_files")
# prepareData("acevedo", data_root=data_root, output_dir=output_dir)
# # --------- WBC-Attr
# data_root = "/l/users/roba.majzoub/scale/cell-level"
# output_dir = os.path.join(data_root, "processed_files")
# prepareData("wbc_attr", data_root=data_root, output_dir=output_dir)
# # --------- LLD
# data_root = "/l/users/roba.majzoub/LLD_organized"
# output_dir = "/l/users/roba.majzoub/scale/cell-level/processed_files"
# prepareData("lld", data_root=data_root, dataset_name="lld", output_dir=output_dir)
# # --------- Helmholtz
# data_root = "/l/users/roba.majzoub/scale/cell-level"
# output_dir = os.path.join(data_root, "processed_files")
# prepareData("helmholtz", data_root=data_root, dataset_name="helmholtz", output_dir=output_dir)
# # --------- Matek
# data_root = "/l/users/roba.majzoub/scale/cell-level"
# output_dir = os.path.join(data_root, "processed_files")
# prepareData("matek", data_root=data_root, dataset_name="matek", output_dir=output_dir)
# # --------- DataBiox
# data_root = "/l/users/roba.majzoub/scale/tissue-level"
# output_dir = os.path.join(data_root, "processed_files")
# prepareData("databiox", data_root=data_root, dataset_name="databiox", output_dir=output_dir)
# # --------- BreakHis
# data_root = "/l/users/roba.majzoub/scale/tissue-level"
# output_dir = os.path.join(data_root, "processed_files")
# prepareData("breakhis", data_root=data_root, dataset_name="breakhis", output_dir=output_dir)
# # --------- PatchCamelyon
# data_root = "/l/users/roba.majzoub/scale/tissue-level"
# patch_dir = os.path.join(data_root, "pcam")
# preprocess_tissue.extract_patches(patch_dir)
# output_dir = os.path.join(data_root, "processed_files")
# prepareData("patchcamelyon", data_root=patch_dir, dataset_name="pcam", output_dir=output_dir)
# # --------- PanNuke
# data_root = "/l/users/roba.majzoub/scale/tissue-level"
# output_dir = os.path.join(data_root, "processed_files")
# prepareData("pannuke", data_root=data_root, dataset_name="pannuke", output_dir=output_dir)
 