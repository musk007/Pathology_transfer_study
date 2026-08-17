# aggregate_handcrafted.py
from feature_extraction import aggregate_by_patient

FEAT = "/l/users/roba.majzoub/scale/handCrafted"
PREP = "/l/users/roba.majzoub/scale/preprocessed"
OUT = "/l/users/roba.majzoub/scale/handCrafted"

for key, src_level, group_col in [
    ("helmholtz", "cell", None),
    ("lld",       "cell", None),
    ("fnac",      "",     "site"),
]:
    tag = f"{key}_{src_level}" if src_level else key
    try:
        aggregate_by_patient(
            f"{FEAT}/handcrafted_{tag}.pt",
            f"{PREP}/{key}_patient.csv",
            f"{OUT}/handcrafted_{key}_patient.pt",
            source_col="cell_images",
            group_col=group_col,
        )
    except Exception as e:
        print(f"FAILED {key}: {type(e).__name__}: {e}")