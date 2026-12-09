"""Slides, images and classes per stain and split in the unified UFSC COCO files.

    python count_slides.py train_unified.json val_unified.json test_unified.json

Slide ID is parsed from the file name:
    CCAgT (AgNOR)   A_12399_-286560_106920.jpg              -> 'A'
    OCPap / Feulgen 2019_07_10__16_23__0048_b0s0c0x...png   -> '2019_07_10__16_23__0048'
    no prefix       _b0s0c0x118400-1600y58800-1200m6493.png -> 'UNKNOWN' (slide lost)
Stain is taken from the category prefixes (pap_ / agnor_ / feulgen_) of the
image's annotations. The JSON has no patient field, so slide is the finest
grouping available here.
"""

import re
import sys
import json
import os
from collections import Counter, defaultdict

import pandas as pd

LETTER_RE = re.compile(r"^([A-Z])_\d+_-?\d+_-?\d+\.\w+$")
SCAN_RE = re.compile(r"^(\d{4}_\d{2}_\d{2}__\d{2}_\d{2}__\d+)_b\d")


def slide_of(name):
    m = LETTER_RE.match(name)
    if m:
        return m.group(1)
    m = SCAN_RE.match(name)
    if m:
        return m.group(1)
    return "UNKNOWN"


rows, cls_rows = [], []
for path in sys.argv[1:]:
    split = os.path.basename(path).split("_")[0]
    d = json.load(open(path))
    cat = {c["id"]: c["name"] for c in d["categories"]}

    stains_of = defaultdict(set)
    for a in d["annotations"]:
        name = cat[a["category_id"]]
        stains_of[a["image_id"]].add(name.split("_")[0])
        cls_rows.append({"split": split, "stain": name.split("_")[0], "class": name})

    for im in d["images"]:
        s = stains_of.get(im["id"], set())
        rows.append({
            "split": split,
            "file_name": im["file_name"],
            "slide": slide_of(im["file_name"]),
            "stain": next(iter(s)) if len(s) == 1 else ("none" if not s else "mixed"),
        })

df = pd.DataFrame(rows)
cls = pd.DataFrame(cls_rows)
pd.set_option("display.width", 200)

print("images per stain x split\n", pd.crosstab(df["stain"], df["split"], margins=True))
print("\nslides per stain x split\n",
      df.groupby(["stain", "split"])["slide"].nunique().unstack(fill_value=0))
print("\nimages with no recoverable slide ID\n",
      pd.crosstab(df["slide"].eq("UNKNOWN"), df["stain"]))

# does any slide appear in more than one split? (the split claims to be by patient)
span = df[df.slide != "UNKNOWN"].groupby("slide")["split"].nunique()
print(f"\nslides spanning >1 split: {(span > 1).sum()} of {len(span)}")
if (span > 1).any():
    print(span[span > 1].to_string())

print("\nimages per slide\n",
      df[df.slide != "UNKNOWN"].groupby(["stain", "slide"]).size().to_string())

print("\nannotations per class x split\n",
      pd.crosstab([cls["stain"], cls["class"]], cls["split"], margins=True))

cls_slide = []
for path in sys.argv[1:]:
    d = json.load(open(path))
    cat = {c["id"]: c["name"] for c in d["categories"]}
    fname = {im["id"]: im["file_name"] for im in d["images"]}
    for a in d["annotations"]:
        n = cat[a["category_id"]]
        if n in ("pap_anormal", "pap_saudavel", "agnor_Nucleus", "agnor_Leukocyte_Nucleus"):
            cls_slide.append({"class": n, "slide": slide_of(fname[a["image_id"]])})
cs = pd.DataFrame(cls_slide)
pd.set_option("display.max_columns", None)
print("\ncells per class x slide\n", pd.crosstab(cs["slide"], cs["class"]))