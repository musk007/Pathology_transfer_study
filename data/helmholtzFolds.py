"""
Add 5-fold patient-wise splits to the Helmholtz CSVs.

Folds are assigned at the PATIENT level, then copied down to every cell of
that patient, so no patient appears in both train and test of a fold.
Stratified by diagnosis so each fold keeps the class balance.

Adds a `fold` column (0-4) to both helmholtz_patient.csv and helmholtz_cell.csv.
For fold k: test = rows with fold == k, train = the rest.
"""

import os
import pandas as pd
from sklearn.model_selection import StratifiedKFold

PROCESSED_DIR = "/l/users/roba.majzoub/scale/cell-level/processed_files"
N_FOLDS = 5
SEED = 0


def add_folds(processed_dir=PROCESSED_DIR, n_folds=N_FOLDS, seed=SEED):
    patient_path = os.path.join(processed_dir, "helmholtz_patient.csv")
    cell_path = os.path.join(processed_dir, "helmholtz_cell.csv")

    patient_df = pd.read_csv(patient_path)
    cell_df = pd.read_csv(cell_path)

    # assign a fold to each patient, stratified by diagnosis
    patient_df["fold"] = -1
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    for fold, (train_idx, test_idx) in enumerate(skf.split(patient_df, patient_df["class"])):
        patient_df.loc[test_idx, "fold"] = fold

    # copy each patient's fold down to its cells
    fold_of_patient = dict(zip(patient_df["patient"], patient_df["fold"]))
    cell_df["fold"] = cell_df["patient"].map(fold_of_patient)

    patient_df.to_csv(patient_path, index=False)
    cell_df.to_csv(cell_path, index=False)

    print(f"patients per fold:\n{patient_df['fold'].value_counts().sort_index()}\n")
    print("patients per class per fold:")
    print(pd.crosstab(patient_df["class"], patient_df["fold"]))
    print(f"\nwrote {patient_path}")
    print(f"wrote {cell_path}")

    return patient_df, cell_df


if __name__ == "__main__":
    add_folds()