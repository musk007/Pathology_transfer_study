# Scale, Stain or Preparation? A Floor- and Noise-Aware Analysis of Cross-Domain Transfer in Pathology Foundation Models

![Overview of the study](analysis_results/plots/overview.png)

## Summary

Pathology foundation models are increasingly used beyond the H&E tissue they were pretrained on, but it is unclear which domain factor limits their transfer. This repository separates three factors:

- **Scale:** field of view, from tissue down to single cells.
- **Stain:** paired MGG vs. Pap smears of the same patients.
- **Preparation:** histology vs. cytology.

We evaluate 17 frozen encoders (tissue-pretrained, cell-pretrained and general-purpose) on 14 datasets spanning H&E tissue, H&E nuclei, cytology and Romanowsky-stained blood cells. Evaluation uses linear probes under a single matched protocol. Every result is compared against a 110-d handcrafted floor (color, texture, edge and coarse shape) and a minimal detectable difference (MDD), so only gains above both the floor and the noise level are reported.

Further analyses include stain erasure (LEACE), hematoxylin-only inputs with mean/CORAL alignment for the preparation shift, per-class recall, morphological attribute probing, and effective-rank analysis of the feature spaces.

---

## Contents
1. [Setup](#1-setup)
2. [Data preparation](#2-data-preparation)
3. [Feature extraction](#3-feature-extraction)
4. [Linear probing and baselines](#4-linear-probing-and-baselines)
5. [Analyses](#5-analyses)
6. [Figures and tables](#6-figures-and-tables)

Paths used below (edit to match your system):
```bash
DATA_ROOT=/scale/datasets
FEATURES=$DATA_ROOT/features
PROJECT=/scale
```

---

## 1. Setup

Create two separate environments, one per group of models, to avoid package conflicts. Follow the instructions in the requirements files.

---

## 2. Data preparation

### 2.1 Preprocess all datasets
```bash
python data/preprocess.py --config configs/preprocessing_config.py
```

### 2.2 Dataset-specific notes

**Acevedo.** WBCAttr and Acevedo use the same images, so we reuse the WBCAttr val/test splits. For the three Acevedo classes not in WBCAttr, we take the smallest per-class count used in val/test and randomly sample that many images from each of these classes. All remaining images are used for training.

**LLM-Helmholtz.** No predefined split exists. We create a patient-wise 5-fold split to prevent leakage, since the task is patient-level classification. The original dataframe is sorted and the fold split uses a fixed seed for reproducibility. Run after preprocessing:
```bash
python helmholtzFolds.py
```

**LLD.** Used for three tasks: cell classification, morphology (attribute) prediction and patient-level leukemia classification, with one CSV per task. We use the provided split of 34 train / 13 test patients.

**NuCLS (multi-FoV folds).** Run after feature extraction (Section 3), since it needs the `.pt` feature files:
```bash
for f in 16 32 48; do
  python patch_folds.py --csv $DATA_ROOT/preprocessed/nucls_fov_${f}um.csv \
      --pt $FEATURES/*_nucls_fov_${f}um.pt \
           $DATA_ROOT/handCrafted/handcrafted_nucls_fov_${f}um.pt
done
```

### 2.3 Data loader notes (`data_library.py`)

The preprocessing fallback in `__init__` must write to the location `_csv_path` reads from:
```python
def _csv_path(data_root, dataset_key, level):
    name = f"{dataset_key}_{level}" if level else dataset_key
    return os.path.join(data_root, "preprocessed", f"{name}.csv")

# in __init__
prepareData(dataset_key, data_root=data_root,
            dataset_name=dataset_key,
            output_dir=os.path.join(data_root, "preprocessed"),
            **prep_kwargs)
```

In `__getitem__`, keep `patient` as a string, so `default_collate` does not turn empty values into NaN floats:
```python
"patient": str(row.get("patient", "")),
```

---

## 3. Feature extraction

### 3.1 Foundation-model features
```bash
python run_feature_extraction.py --config configs/feature_extaction_config.yaml
```

### 3.2 Handcrafted floor (110-d)
We extract 110 features from 64×64 images. They measure whether low-level color, texture, edge and coarse-shape cues are enough for each task.
```bash
python handCraft_features.py \
  --config configs/handcrafted_config.yaml \
  --out_dir /tmp/handCrafted_features

# aggregate to patient level
python aggregate_handcraft.py
```

---

## 4. Linear probing and baselines

### 4.1 Linear probing
The logistic-regression regularizer is selected per model, using the same grid for all models.
```bash
python linear_probe.py --features_dir $FEATURES --out_dir ./probe_results
```

### 4.2 ResNet18 baselines
```bash
python baseline_trainer.py --config configs/baseline_config.yaml --datasets kather5k
```

### 4.3 LoRA adapter (optional)
```bash
# train
python train_lora.py --config configs/lora_config.yaml

# evaluate a checkpoint
python trainer.py --config configs/lora_train.yaml \
  --eval_checkpoint $DATA_ROOT/lora_checkpoints/uni_pannuke_fold2.pt
```

---

## 5. Analyses

### 5.1 Headroom over the handcrafted floor
```bash
python analysis.py \
  --results probe_results/all_results.csv \
  --handcrafted probe_results/all_results_Handcrafted.csv \
  --out_dir results_analysis
```

### 5.2 Stain (paired MGG vs. Pap)
```bash
# per-patient paired test
python stain_paired_test.py --features_dir $FEATURES

# pooled test
python stain_analysis/stain_pooled_test.py \
  stain_analysis/results/stain_paired_per_patient.csv \
  stain_analysis/results/stain_paired_test.csv \
  $PROJECT/stain_analysis/results/

# stain erasure (LEACE) and statistics
python stain_analysis/stain_erasure.py --features_dir $FEATURES \
  --out stain_analysis/results/stain_erasure.csv
python stain_erasure_stats.py \
  --csv stain_analysis/results/stain_erasure.csv \
  --out stain_analysis/results/stain_erasure_stats.csv
```

### 5.3 Preparation (histology vs. cytology): H-only inputs and CORAL
1. Create hematoxylin-only images:
   ```bash
   python make_hematox_only.py \
     --csv $DATA_ROOT/preprocessed/breakhis.csv $DATA_ROOT/preprocessed/fnac.csv \
     --out_root $DATA_ROOT/h_only
   ```
2. Extract their features by adding these keys to the feature-extraction config and rerunning Section 3.1:
   ```yaml
   - key: breakhis_h
   - key: fnac_h
   ```
3. Run mean/CORAL alignment:
   ```bash
   python prep_coral.py --features_dir $FEATURES \
     --breakhis_key breakhis_h --fnac_key fnac_h \
     --fnac_csv $DATA_ROOT/preprocessed/fnac_h.csv --fnac_stain PAP \
     --out prep_coral_h.csv
   ```
4. Summarize the change in headroom with H-only inputs:
   ```bash
   python prep_hdelta_summary.py \
     probe_results/results/all_results.csv \
     probe_results/handcrafted/all_results.csv
   ```

### 5.4 Cell-level analyses

**Attribute label audit.** Two tests decide which attributes are kept:
- **Test 1:** can the cell-type label alone predict the attribute? If so, the attribute only re-asks the cell-type task and is dropped.
- **Test 2:** can the 110-d handcrafted descriptor alone predict it? Its score becomes the floor we subtract, so we report only what the encoder adds.

```bash
python label_analysis.py \
  --csv $DATA_ROOT/preprocessed/wbc_attr.csv --features $FEATURES --dataset wbc_attr \
  --attrs cell_size cell_shape nucleus_shape nuclear_cytoplasmic_ratio \
          chromatin_density cytoplasm_vacuole cytoplasm_texture cytoplasm_colour \
          granule_type granule_colour granularity

python label_analysis.py \
  --csv $DATA_ROOT/preprocessed/lld_cell.csv --features $FEATURES --dataset lld_cell \
  --attrs cell_size nuclear_chromatio nuclear_shape nucleolus cytoplasm \
          cytoplasmic_basophilia cytoplasmic_vacuoles
```

**Probe the retained attributes.**
```bash
python probe_attributes.py --csv $DATA_ROOT/preprocessed/wbc_attr.csv --features $FEATURES \
  --audit $PROJECT/analysis_results/attributes/old_run/attribute_audit_wbc_attr.csv \
  --dataset wbc_attr --out $PROJECT/analysis_results/attributes

python probe_attributes.py --csv $DATA_ROOT/preprocessed/lld_cell.csv --features $FEATURES \
  --audit $PROJECT/analysis_results/attributes/old_run/attribute_audit_lld_cell.csv \
  --dataset lld_cell --out $PROJECT/analysis_results/attributes
```

**Nucleus-crop analysis.**
```bash
# all models
python nuc_crop_analysis.py --features_dir $FEATURES \
  --results probe_results/all_results.csv --datasets nucls pannuke

# without CellViT
python nuc_crop_analysis.py --features_dir $FEATURES \
  --results probe_results/results/all_results.csv --datasets nucls pannuke \
  --out_dir probe_results/nuclear \
  --models dinobloom redDino uni virchow gigapath optimus phikon conch keep
```

---

## 6. Figures and tables

```bash
# scale table
python make_tables/make_scale_table.py \
  --results probe_results/results/all_results.csv \
  --floor probe_results/handcrafted/all_results.csv \
  --out_dir $PROJECT/analysis_results/main_table/scale/

# headroom
python data/plots/headroom.py \
  --results probe_results/results/all_results.csv \
  --floor probe_results/handcrafted/all_results.csv \
  --out_dir $PROJECT/analysis_results/plots/headroom

# stain (paired)
python data/plots/plot_stain_paired.py \
  --holm stain_analysis/results/stain_paired_holm.csv \
  --pooled stain_analysis/results/stain_pooled.csv \
  --out analysis_results/plots/stain/

# H-only
python data/plots/plot_honly.py \
  probe_results/results/all_results.csv \
  probe_results/handcrafted/all_results.csv \
  --out analysis_results/plots/stain/

# effective rank of feature spaces
python data/plots/plot_rank.py \
  --csv new_analysis/feature_rank/feature_rank.csv \
  --out_dir figure_plots/features_rank/
```