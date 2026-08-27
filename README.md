A cross-scale evaluation of pathology foundation models: do encoders pretrained on H&E tissue whole-slide images represent individual cells?

This repo contains the code to extract frozen features from tissue-pretrained, cell-pretrained, and general-purpose encoders under a single matched protocol, and to evaluate them across three arms — H&E tissue, H&E nuclei, and Romanowsky-stained blood cells — at task scales from morphological attributes to cell type to patient-level diagnosis.

Expect: encoder wrappers, dataset loaders with harmonized labels, a shared feature-extraction pipeline, probing and MIL evaluation, and scripts to reproduce all tables and figures.

#### Setting up the environment
please set up two different environments for a group of models (so that no conflicts in packages may appear). Follow the instructions in the requirements 

#### Preparing data
run the preprocess.py file to prepare the different datasets
##### 1. Acevedo Data splits:
Since WBCAttr and Acevedo dataset use the same images, the same splits were used for val and test, and for the other 3 classes in acevedo that are not included in WBCAttr, we used the lowest numbers of images used ina class and randomly sampled the same number of images from each of the three remaining classes. The remaining images that were not included in the train and val were used for training.

##### 2. LLM-Helmholtz:
The LLM-Helmholtz dataset does not have a predefined split, so a 5-fold split is created using sorting when creating the original dataframe and a fixed seed for the fold split to ensure reproducibility. The data were split patient-wise, to prevent leakage, and since the data of this collection is a patient-wise classification.
To get the 5 folds, run the helmholtzFolds.py after the preprocessing file, where 5 folds will be created fro 

##### 3. LLD dataset
The LLD dataset can be included in three different tasks; namely: cell classification, morphology prediction and patient-level leukemia classification, and therefore the csv files were created accordingly. The splits were already provided as 34 and 13 for train and test respectively.


##### 4. DataPatching:
In data_library.py (dataset script)
```
def _csv_path(data_root, dataset_key, level):
    name = f"{dataset_key}_{level}" if level else dataset_key
    return os.path.join(data_root, "preprocessed", f"{name}.csv")
```

In
```
 __init__, the preprocessing fallback must write where _csv_path looks:
        prepareData(dataset_key, data_root=data_root,
                    dataset_name=dataset_key,
                    output_dir=os.path.join(data_root, "preprocessed"),
                    **prep_kwargs)
```

In __getitem__, keep patient as a string so default_collate doesn't turn empty values into NaN floats:
```
"patient": str(row.get("patient", "")),
```

#### Running Data Preprocessing
```
python data/preprocess.py --config configs/preprocessing_config.py
```

#### Running feature extraction
```
python run_feature_extraction.py --config configs/feature_extaction_config.yaml
```

#### Performing Linear Probing on the extracted features
(Note that we check for logistic regression regularizer per model using the same grid across the different models)
```
python linear_probe.py --features_dir /features/ --out_dir ./probe_results
```

#### Baseline Training
We train ResNet18 baselines for each dataset for the task of classification. You can retrain the baselines using
```
python baseline_trainer.py --config configs/baseline_config.yaml --datasets kather5k
```

#### Feature Extraction
We extract 110 features from 64x64 images to create a baseline that measures whether low-level color, texture, edge and coarse shape cues are sufficient

```
python handCraft_features.py --config configs/handcrafted_config.yaml --out_dir /tmp/handCrafted_features
```
Then to aggregate the extracted features for the patient-leve:
```
python aggregate_handcraft.py
```
#### Bootstrapping
```

```

#### Stain Paired Test

```
    python stain_paired_test.py --features_dir /l/users/roba.majzoub/scale/features

```

#### Headroom analysis

```
    python analysis.py \
  --results probe_results/all_results.csv \
  --handcrafted probe_results/all_results_Handcrafted.csv \
  --out_dir results_analysis

```

#### Train a LoRA adaptor
1. Train the model
```
    python train_lora.py --config configs/lora_config.yaml

```

2. get test results
```
python trainer.py --config configs/lora_train.yaml   --eval_checkpoint /l/users/roba.majzoub/scale/lora_checkpoints/uni_pannuke_fold2.pt
```



#### Level 2 label analysis
1. Two tests are performed:
Test 1 : Can the cell-type label alone predict the attribute? If so, probing it just re-asks Level 1, so the attribute is dropped.

Test 2 : Can a 110-d colour/texture descriptor alone predict the attribute? Whatever it achieves becomes the baseline we subtract, so we report only what the encoder adds.
```
python label_analysis.py \
  --csv /l/users/roba.majzoub/scale/preprocessed/wbc_attr.csv \
  --features /l/users/roba.majzoub/scale/features \
  --dataset wbc_attr \
  --attrs cell_size cell_shape nucleus_shape nuclear_cytoplasmic_ratio \
          chromatin_density cytoplasm_vacuole cytoplasm_texture cytoplasm_colour \
          granule_type granule_colour granularity


    python label_analysis.py \
  --csv /l/users/roba.majzoub/scale/preprocessed/lld_cell.csv \
  --features /l/users/roba.majzoub/scale/features \
  --dataset lld_cell \
  --attrs cell_size nuclear_chromatio nuclear_shape nucleolus cytoplasm \
          cytoplasmic_basophilia cytoplasmic_vacuoles
```
2. Probe on the filtered attributes

```
python probe_attributes.py \
  --csv /l/users/roba.majzoub/scale/preprocessed/wbc_attr.csv \
  --features /l/users/roba.majzoub/scale/features \
  --audit /home/roba.majzoub/research/scale/new_analysis/attribute_analysis/wbc_attr_audit.csv \
  --dataset wbc_attr \
  --out new_analysis/attribute_analysis/wbc_attrib_analysis.csv

python probe_attributes.py \
  --csv /l/users/roba.majzoub/scale/preprocessed/lld_cell.csv \
  --features /l/users/roba.majzoub/scale/features \
  --audit /home/roba.majzoub/research/scale/new_analysis/attribute_analysis/lld_attr_audit.csv \
  --dataset lld_cell \
  --out new_analysis/attribute_analysis/lld_cell_analysis.csv
```

#### Nucleus crops analysis
```
python nuc_crop_analysis.py \
  --features_dir /l/users/roba.majzoub/scale/features \
  --results probe_results/all_results.csv \
  --datasets nucls --models uni dinobloom
```

#### Extra -Plotting results into figures-

```
python data/plots/plot_rank.py --csv new_analysis/feature_rank/feature_rank.csv --out_dir figure_plots/features_rank/
```