"""
LoRA adaptation of a frozen encoder.

    python train_lora.py --config configs/lora_config.yaml

Question it answers: how much of the deficit measured by the frozen probe
closes with a small amount of in-domain adaptation? The frozen probe says what
pretraining already gives you; this says how far that is from what the backbone
could give you. Reported as the gap closed:

    (LoRA - frozen_probe) / (supervised_reference - frozen_probe)

Only the LoRA matrices and the classifier head are trained; the backbone stays
frozen, so the comparison against the frozen probe is like-for-like. Uses the
same CSV, the same folds and the same metric as linear_probe.py.
"""

import os
import copy
import json
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import balanced_accuracy_score, f1_score
from torch.utils.data import DataLoader
from tqdm import tqdm

from data.data_library import PathologyDataset
from encoders.model_library import model_constructor


# --------------------------------------------------------------------- LoRA
class LoRALinear(nn.Module):
    """
    Wraps a frozen nn.Linear with a trainable low-rank update:
        y = W0 x + (alpha / r) * B A x,     A: r x in,  B: out x r

    B starts at zero so the wrapped layer is an exact copy of the original at
    initialisation -- training therefore starts from the frozen model's
    behaviour rather than from a perturbation of it.
    """

    def __init__(self, base: nn.Linear, r=8, alpha=16, dropout=0.0):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad = False

        self.A = nn.Parameter(torch.zeros(r, base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        nn.init.kaiming_uniform_(self.A, a=5 ** 0.5)
        self.scale = alpha / r
        self.drop = nn.Dropout(dropout) if dropout else nn.Identity()

    def forward(self, x):
        return self.base(x) + self.scale * (self.drop(x) @ self.A.T) @ self.B.T


def inject_lora(model, targets, r, alpha, dropout, last_n_blocks=None):
    """
    Replace every nn.Linear whose name contains one of `targets`.

    last_n_blocks restricts injection to the final N transformer blocks, which
    is usually enough: early blocks encode generic edge and colour structure
    that transfers already, and the domain mismatch sits in the later, more
    semantic layers.
    """
    names = [n for n, m in model.named_modules() if isinstance(m, nn.Linear)]
    hits = [n for n in names if any(t in n for t in targets)]

    if last_n_blocks:
        idx = []
        for n in hits:
            parts = [p for p in n.split(".") if p.isdigit()]
            idx.append(int(parts[0]) if parts else -1)
        if max(idx) >= 0:
            cutoff = max(idx) - last_n_blocks + 1
            hits = [n for n, i in zip(hits, idx) if i >= cutoff]

    for name in hits:
        parent = model.get_submodule(name.rsplit(".", 1)[0]) if "." in name else model
        attr = name.rsplit(".", 1)[-1]
        setattr(parent, attr, LoRALinear(getattr(parent, attr), r, alpha, dropout))
    return len(hits)


# --------------------------------------------------------------------- model
class LoRAClassifier(nn.Module):
    def __init__(self, backbone, model_name, n_classes, feat_dim):
        super().__init__()
        self.backbone = backbone
        self.model_name = model_name
        self.head = nn.Linear(feat_dim, n_classes)

    def forward(self, x):
        from feature_extraction import get_image_features
        return self.head(get_image_features(self.backbone, x, self.model_name))


@torch.no_grad()
def feature_dim(backbone, model_name, transform, device):
    from feature_extraction import get_image_features
    from PIL import Image
    x = transform(Image.new("RGB", (256, 256))).unsqueeze(0).to(device)
    return get_image_features(backbone, x, model_name).shape[-1]


# --------------------------------------------------------------------- train
@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    yt, yp = [], []
    for b in loader:
        yp.extend(model(b["image"].to(device)).argmax(1).cpu().tolist())
        yt.extend(b["label_id"].tolist())
    return balanced_accuracy_score(yt, yp), f1_score(yt, yp, average="macro")


def run_fold(cfg, key, level, fold, device):
    backbone, transform = model_constructor(
        model_name=cfg["model"]["name"], **cfg["model"].get("kwargs", {}))
    for p in backbone.parameters():
        p.requires_grad = False

    n_inj = inject_lora(backbone, cfg["lora"]["target_modules"],
                        cfg["lora"]["r"], cfg["lora"]["alpha"],
                        cfg["lora"].get("dropout", 0.0),
                        cfg["lora"].get("last_n_blocks"))
    backbone = backbone.to(device)

    ds_kw = dict(dataset_key=key, data_root=cfg["data"]["data_root"], level=level)
    full = PathologyDataset(**ds_kw, transform=transform)
    c2i = full.class_to_idx

    df = full.data_info
    fcol = pd.to_numeric(df["fold"], errors="coerce") if "fold" in df.columns \
        else pd.Series([-1] * len(df))

    if (fcol >= 0).any():                        # breakhis, databiox, fnac, ...
        te_m = (fcol == fold).values
    elif df["split"].astype(str).str.fullmatch(r"fold\d+").all():
        te_m = (df["split"].astype(str) == f"fold{fold}").values   # pannuke
    else:
        # no folds in the csv (nucls): generate them exactly as linear_probe.py
        # does, so LoRA and the frozen probe are scored on the same partition
        from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
        g = df["patient"].astype(str)
        grouped = g.nunique() > 5 and not g.isin(["", "nan"]).all()
        cv = (StratifiedGroupKFold(5, shuffle=True, random_state=0) if grouped
              else StratifiedKFold(5, shuffle=True, random_state=0))
        sp = cv.split(df, df["class"], g) if grouped else cv.split(df, df["class"])
        te_idx = list(sp)[fold][1]
        te_m = np.zeros(len(df), dtype=bool)
        te_m[te_idx] = True

    if te_m.sum() == 0 or (~te_m).sum() == 0:
        raise ValueError(f"fold {fold} gives an empty split")

    def subset(mask):
        ds = copy.copy(full)
        ds.data_info = df[mask].reset_index(drop=True)
        return ds

    tr_ds, te_ds = subset(~te_m), subset(te_m)

    model = LoRAClassifier(backbone, cfg["model"]["name"], len(c2i),
                           feature_dim(backbone, cfg["model"]["name"],
                                       transform, device)).to(device)

    trainable = [p for p in model.parameters() if p.requires_grad]
    total = sum(p.numel() for p in model.parameters())
    print(f"  {n_inj} LoRA layers | trainable {sum(p.numel() for p in trainable)/1e6:.2f}M "
          f"of {total/1e6:.1f}M ({100*sum(p.numel() for p in trainable)/total:.2f}%)")

    loader = lambda d, s: DataLoader(d, batch_size=cfg["train"]["batch_size"],
                                     shuffle=s, num_workers=cfg["train"]["num_workers"],
                                     pin_memory=True)
    tr, te = loader(tr_ds, True), loader(te_ds, False)

    counts = tr_ds.data_info["class"].value_counts()
    w = torch.tensor([len(tr_ds) / (len(counts) * counts.get(c, 1))
                      for c in tr_ds.classes], dtype=torch.float32, device=device)
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(trainable, lr=cfg["train"]["lr"],
                            weight_decay=cfg["train"]["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg["train"]["lr"], epochs=cfg["train"]["epochs"],
        steps_per_epoch=len(tr), pct_start=0.1)

    for ep in range(cfg["train"]["epochs"]):
        model.train()
        run = 0.0
        for b in tqdm(tr, desc=f"  epoch {ep+1}/{cfg['train']['epochs']}", leave=False):
            opt.zero_grad()
            loss = crit(model(b["image"].to(device)), b["label_id"].to(device))
            loss.backward()
            opt.step()
            sched.step()
            run += loss.item()
        ba, _ = evaluate(model, te, device)
        print(f"  epoch {ep+1}: loss {run/len(tr):.4f}  test bal_acc {ba:.3f}")

    ba, f1 = evaluate(model, te, device)
    return {"balanced_acc": ba, "macro_f1": f1,
            "n_train": len(tr_ds), "n_test": len(te_ds),
            "trainable_params": sum(p.numel() for p in trainable)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    device = torch.device("cuda")
    assert torch.cuda.is_available(), "CUDA unavailable"

    rows = []
    for entry in cfg["data"]["datasets"]:
        key, level = entry["key"], entry.get("level", "")
        name = f"{key}_{level}" if level else key
        folds = entry.get("folds", [0])
        for fold in folds:
            print(f"\n=== {cfg['model']['name']} | {name} | fold {fold}")
            try:
                r = run_fold(cfg, key, level, fold, device)
            except Exception as e:
                import traceback; traceback.print_exc()
                print(f"  FAILED: {e}")
                continue
            print(f"  TEST bal_acc {r['balanced_acc']:.3f}  macro_f1 {r['macro_f1']:.3f}")
            rows.append({"model": cfg["model"]["name"], "dataset": name,
                         "fold": fold, "method": "lora", **r})

    out = args.out or cfg["output"]["file"]
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\n-> {out}")