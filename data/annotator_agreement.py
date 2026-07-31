import os
import pandas as pd
from sklearn.metrics import cohen_kappa_score

annotation_file = "/l/users/roba.majzoub/scale/cell-level/matek_lmu/annotations.dat"

"""Annotator agreement on the re-annotated subset of AML-Cytomorphology_LMU."""
 
 
d = pd.read_csv(annotation_file, sep=" ", header=None, names=["path", "label", "r1", "r2"])
 
# keep only the images that were re-annotated
sub = d[d["r1"].notna()].copy()
print(f"There are {len(sub)} re-annotated images out of {len(d)}\n")
 
pairs = [("label", "r1"), ("label", "r2"), ("r1", "r2")]
for a, b in pairs:
    agree = (sub[a] == sub[b]).mean()
    kappa = cohen_kappa_score(sub[a], sub[b])
    print(f"{a} vs {b}:  agreement {agree:.3f}   kappa {kappa:.3f}")
 
# all three agree
sub["unanimous"] = (sub["label"] == sub["r1"]) & (sub["label"] == sub["r2"])
print(f"\nall three agree: {sub['unanimous'].mean():.3f}")
 
# per-class agreement between the original label and the first re-annotation
sub["match"] = sub["label"] == sub["r1"]
per_class = sub.groupby("label")["match"].agg(["size", "mean"])
per_class.columns = ["n", "agreement"]
print("\nper-class agreement (label vs r1):")
print(per_class.sort_values("agreement").round(3))
 
# which classes get confused with which
print("\nconfusion (rows = original label, cols = r1):")
print(pd.crosstab(sub["label"], sub["r1"]))