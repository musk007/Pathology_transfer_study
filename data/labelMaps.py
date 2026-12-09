"""
label_maps.py - explicit, fixed integer codes for all categorical labels.

Codes are declared here rather than inferred from the data, so they are
identical across splits, runs, and machines. Inferring with pd.Categorical
would silently renumber whenever a split happens to be missing a rare value.

This file is the single source of truth for the appendix table in the paper.
"""

# ----------------------------------------------------------------- MLL Helmholtz 
HELMHOLTZ_DIFF_COLS = [
    "pb_myeloblast", "pb_promyelocyte", "pb_myelocyte", "pb_metamyelocyte",
    "pb_neutrophil_band", "pb_neutrophil_segmented", "pb_eosinophil",
    "pb_basophil", "pb_monocyte", "pb_lymph_typ", "pb_lymph_atyp_react",
    "pb_lymph_atyp_neopl", "pb_other",
]
# ----------------------------------------------------------------- WBCAtt
#
# `nil` in granule_type / granule_colour means the structure is genuinely
# absent (agranulocytes have no granules) - a real observation, so it is a
# class with code 0, not a missing value. Contrast with LLD_ATTR_NA below,
# which marks not-applicable and should be EXCLUDED from probes.

WBCATT_LABEL_MAPS = {
    "cell_size":                 {"small": 0, "big": 1},
    "cell_shape":                {"round": 0, "irregular": 1},
    "nucleus_shape":             {"unsegmented-round": 0,
                                  "unsegmented-band": 1,
                                  "unsegmented-indented": 2,
                                  "segmented-bilobed": 3,
                                  "segmented-multilobed": 4,
                                  "irregular": 5},
    "nuclear_cytoplasmic_ratio": {"low": 0, "high": 1},
    "chromatin_density":         {"loosely": 0, "densely": 1},
    "cytoplasm_vacuole":         {"no": 0, "yes": 1},
    "cytoplasm_texture":         {"clear": 0, "frosted": 1},
    "cytoplasm_colour":          {"light blue": 0, "blue": 1, "purple blue": 2},
    "granule_type":              {"nil": 0, "round": 1, "small": 2, "coarse": 3},
    "granule_colour":            {"nil": 0, "pink": 1, "red": 2, "purple": 3},
    "granularity":               {"no": 0, "yes": 1},
}

WBCATT_ATTRS = list(WBCATT_LABEL_MAPS)

WBCATT_CLASS_MAP = {
    "basophil": 0, 
    "eosinophil": 1, 
    "lymphocyte": 2,
    "monocyte": 3, 
    "neutrophil": 4,
}
ACEVEDO_CLASS_MAP = {
    "basophil": 0, 
    "eosinophil": 1, 
    "lymphocyte": 2,
    "monocyte": 3, 
    "neutrophil": 4,
    "erythroblast": 5,
    "ig": 6,
    "platelet": 7
}

ACEVEDO_label_MAP = {
    "BA": "basophil", 
    "EO": "eosinophil", 
    "LY": "lymphocyte",
    "MO": "monocyte", 
    "SNE": "neutrophil",
    "BNE": "neutrophil",
    "NEUTROPHIL": "neutrophil",
    "ERB": "erythroblast",
    "MMY": "ig",
    "MY": "ig",
    "PMY": "ig",
    "PLATELET": "platelet"
}

MATEK_CLASS_MAP = {
    "BAS": "basophil",
    "EBO": "erythroblast",
    "EOS": "eosinophil",
    "KSC": "smudge_cell",
    "LYA": "lymphocyte_atypical",
    "LYT": "lymphocyte_typical",
    "MMZ": "metamyelocyte",
    "MOB": "monoblast",
    "MON": "monocyte",
    "MYB": "myelocyte",
    "MYO": "myeloblast",
    "NGB": "neutrophil_band",
    "NGS": "neutrophil_segmented",
    "PMB": "promyelocyte_bilobed",
    "PMO": "promyelocyte",
}
DATABIOX_GRADE_MAP = {"BC_IDC_Grade_1": 0, "BC_IDC_Grade_2": 1, "BC_IDC_Grade_3": 2}
PANNUKE_CLASSES = {
    0: "neoplastic",
    1: "inflammatory",
    2: "connective",
    3: "dead",
    4: "epithelial",
}
NUCLS_RAW_CLASSES = {
    0: "tumor",
    1: "mitotic_figure",
    2: "fibroblast",
    3: "vascular_endothelium",
    4: "macrophage",
    5: "lymphocyte",
    6: "plasma_cell",
    7: "myoepithelium",
    8: "apoptotic_body",
    9: "neutrophil",
    10: "ductal_epithelium",
    11: "eosinophil",
}

# Attributes whose appearance depends on the staining protocol. Useful for
# separating stain-driven from structure-driven transfer failures.
WBCATT_COLOUR_DEPENDENT = ["cytoplasm_colour", "granule_colour"]

# BreakHis 8-way subtype. Folder names under breakhist/<benign|malignant>/SOB/.
# Ordered benign 0-3 then malignant 4-7, so class_id < 4 recovers the binary label.
BREAKHIS_TYPE_MAP = {
    "adenosis":            0,
    "fibroadenoma":        1,
    "phyllodes_tumor":     2,
    "tubular_adenoma":     3,
    "ductal_carcinoma":    4,
    "lobular_carcinoma":   5,
    "mucinous_carcinoma":  6,
    "papillary_carcinoma": 7,
}


# ----------------------------------------------------------------- LLD
# Already integer-coded in the source json; listed here for completeness.

LLD_ATTRS = [
    "cell_size", "nuclear_chromatio", "nuclear_shape", "nucleolus",
    "cytoplasm", "cytoplasmic_basophilia", "cytoplasmic_vacuoles",
]

FNAC_ROMAN = {"I": "C1", "II": "C2", "III": "C3", "IV": "C4", "V": "C5"}
FNAC_BINARY = {"C2": "benign", "C5": "malignant"}
FNAC_CLASS_ID = {"benign": 0, "malignant": 1}
# Not-applicable code, co-occurring with category_name == "none".
# EXCLUDE rows carrying this value from attribute probes.
LLD_ATTR_NA = 4


# ----------------------------------------------------------------- helpers

def encode_attr(attr, value, maps=WBCATT_LABEL_MAPS):
    """String -> int for one attribute. Raises on unseen values."""
    key = str(value).strip().lower()
    try:
        return maps[attr][key]
    except KeyError:
        raise ValueError(
            f"unknown value {value!r} for attribute {attr!r}; "
            f"expected one of {sorted(maps[attr])}")


def encode_class(name, maps=WBCATT_CLASS_MAP):
    """String -> int for a cell-type label. Raises on unseen values."""
    key = str(name).strip().lower()
    try:
        return maps[key]
    except KeyError:
        raise ValueError(f"unknown class {name!r}; expected one of {sorted(maps)}")


def decode(attr, code, maps=WBCATT_LABEL_MAPS):
    """int -> string, for figures and tables."""
    return {v: k for k, v in maps[attr].items()}[code]


def label_table():
    """Markdown table of every code, for the paper appendix."""
    lines = ["| attribute | values (code: label) |", "|---|---|"]
    for a, m in WBCATT_LABEL_MAPS.items():
        vals = ", ".join(f"{v}: {k}" for k, v in sorted(m.items(), key=lambda kv: kv[1]))
        lines.append(f"| {a} | {vals} |")
    return "\n".join(lines)


MULTICYTO_CLASS_MAP = {
    # Papanicolaou, oral cavity
    "pap_anormal":                 ("pap", "abnormal"),
    "pap_saudavel":                ("pap", "normal"),
    "pap_reacional":               None,      # reactive: neither class, excluded
    "pap_fora_de_foco":            None,      # out of focus
    "pap_sanguinea":               None,      # blood cell
    "pap_em_divisao":              None,      # mitosis, too rare
    "pap_nao_definida":            None,      # undefined
    # AgNOR, cervix
    "agnor_Nucleus":               ("agnor", "epithelial_nucleus"),
    "agnor_Leukocyte_Nucleus":     ("agnor", "leukocyte_nucleus"),
    "agnor_Cluster":               None,      # sub-nuclear NOR dots, ~1 um
    "agnor_Satellite":             None,
    "agnor_Nucleus_out_of_focus":  None,
    "agnor_Overlapped_Nuclei":     None,
    "agnor_non_viable_nucleus":    None,
    # Feulgen, cervix
    "feulgen_alterada":            ("feulgen", "altered"),
    "feulgen_intermediaria":       ("feulgen", "intermediate"),
    "feulgen_velhas":              ("feulgen", "mature"),
    "feulgen_neutrofilo":          ("feulgen", "neutrophil"),
    "feulgen_sujeira":             None,      # debris
    "feulgen_sobreposicao":        None,      # overlap
    "feulgen_nao_identificado":    None,
    "feulgen_mancha":              None,      # stain spot
}
MULTICYTO_ORGAN = {"pap": "Oral cavity", "agnor": "Cervix", "feulgen": "Cervix"}
MULTICYTO_STAIN = {"pap": "PAP", "agnor": "AgNOR", "feulgen": "Feulgen"}