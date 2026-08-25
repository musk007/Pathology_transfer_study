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
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from sklearn.metrics import balanced_accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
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


def load_lora(checkpoint_path, device="cuda"):
    """
    Rebuild a trained LoRA encoder from a checkpoint.

    Returns (backbone, transform, head, meta). The backbone carries the trained
    adapters and is ready for feature extraction; `head` is the trained
    classifier, which extraction does not need.

    The backbone is reconstructed from the public weights and re-injected using
    the lora_cfg stored at training time -- that config is what makes the
    architecture match, so the saved A/B tensors land in the right places.
    """
    ck = torch.load(checkpoint_path, map_location="cpu")

    backbone, transform = model_constructor(
        model_name=ck["backbone"], **ck.get("model_kwargs", {}))
    inject_lora(backbone,
                ck["lora_cfg"]["target_modules"],
                ck["lora_cfg"]["r"],
                ck["lora_cfg"]["alpha"],
                ck["lora_cfg"].get("dropout", 0.0),
                ck["lora_cfg"].get("last_n_blocks"))

    # state was saved from LoRAClassifier, so keys carry a 'backbone.' prefix
    lora_only = {k[len("backbone."):]: v for k, v in ck["lora_state"].items()
                 if k.startswith("backbone.")}
    missing, unexpected = backbone.load_state_dict(lora_only, strict=False)

    print(f"loaded {len(lora_only) - len(unexpected)}/{len(lora_only)} LoRA "
          f"tensors from {os.path.basename(checkpoint_path)}")
    if unexpected:
        # silently loading zero adapters would return frozen features while
        # appearing to succeed, so this is fatal rather than a warning
        raise ValueError(f"{len(unexpected)} tensors did not match the model; "
                         f"lora_cfg probably differs from training. "
                         f"First: {unexpected[:3]}")

    hw = ck["lora_state"]["head.weight"]
    head = nn.Linear(hw.shape[1], hw.shape[0])
    head.load_state_dict({k[len("head."):]: v for k, v in ck["lora_state"].items()
                          if k.startswith("head.")})

    return backbone.to(device).eval(), transform, head.to(device).eval(), ck




@torch.no_grad()
def eval_checkpoint(ckpt_path, data_root, device="cuda", batch_size=32,
                    num_workers=8):
    """
    Reload a trained adapter and re-score it on its own test fold.

    The checkpoint stores the dataset, level, fold and class_to_idx, so the
    exact partition is reconstructed rather than guessed. The reported score
    should match the stored one; a mismatch means the adapters did not reload.
    """
    backbone, transform, head, meta = load_lora(ckpt_path, device)

    model = LoRAClassifier(backbone, meta["backbone"],
                           len(meta["class_to_idx"]), head.in_features).to(device)
    model.head = head
    model.eval()

    full = PathologyDataset(dataset_key=meta["dataset"], data_root=data_root,
                            level=meta.get("level", ""), transform=transform,
                            class_to_idx=meta["class_to_idx"])
    df = full.data_info
    te_m = test_mask(df, meta["fold"], meta.get("train_cfg", {}).get("cv_seed", 0))

    te_ds = copy.copy(full)
    te_ds.data_info = df[te_m].reset_index(drop=True)
    loader = DataLoader(te_ds, batch_size=batch_size, shuffle=False,
                        num_workers=num_workers, pin_memory=True)

    ba, f1 = evaluate(model, loader, device)
    stored = meta.get("balanced_acc", float("nan"))
    print(f"\n{os.path.basename(ckpt_path)}")
    print(f"  {meta['dataset']} fold {meta['fold']}, {len(te_ds)} test images")
    print(f"  balanced_acc {ba:.4f}  macro_f1 {f1:.4f}")
    print(f"  stored at training time: {stored:.4f}  "
          f"(delta {abs(ba - stored):.4f})")
    if abs(ba - stored) > 0.01:
        print("  WARNING: does not match the stored score; check that the "
              "adapters loaded and the fold reconstructed identically")
    return {"balanced_acc": ba, "macro_f1": f1, "stored": stored, **meta}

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


# --------------------------------------------------------------------- splits
def test_mask(df, fold, seed=0):
    """
    Test mask for one fold. Mirrors linear_probe.py so the LoRA and frozen
    numbers are scored on the same partition.
    """
    fcol = (pd.to_numeric(df["fold"], errors="coerce")
            if "fold" in df.columns else pd.Series([-1] * len(df)))

    if (fcol >= 0).any():                                    # breakhis, fnac, ...
        return (fcol == fold).values

    sp = df["split"].astype(str)
    if sp.str.fullmatch(r"fold\d+").all():                   # pannuke
        return (sp == f"fold{fold}").values

    g = df["patient"].astype(str)                            # nucls: generate
    grouped = g.nunique() > 5 and not g.isin(["", "nan"]).all()
    cv = (StratifiedGroupKFold(5, shuffle=True, random_state=seed) if grouped
          else StratifiedKFold(5, shuffle=True, random_state=seed))
    args_ = (df, df["class"], g) if grouped else (df, df["class"])
    m = np.zeros(len(df), dtype=bool)
    m[list(cv.split(*args_))[fold][1]] = True
    return m


def carve_val(df, frac=0.1, seed=0):
    """Inner val mask, keeping whole patients together where ids exist."""
    rng = np.random.default_rng(seed)
    g = df["patient"].astype(str)
    if g.nunique() > 5 and not g.isin(["", "nan"]).all():
        uniq = g.unique()
        pick = set(rng.choice(uniq, max(1, int(round(frac * len(uniq)))),
                              replace=False))
        return g.isin(pick).values
    m = np.zeros(len(df), dtype=bool)
    m[rng.choice(len(df), max(1, int(frac * len(df))), replace=False)] = True
    return m


# --------------------------------------------------------------------- train
@torch.no_grad()
def evaluate(model, loader, device):
    if len(loader.dataset) == 0:
        return float("nan"), float("nan")
    model.eval()
    yt, yp = [], []
    for b in loader:
        yp.extend(model(b["image"].to(device)).argmax(1).cpu().tolist())
        yt.extend(b["label_id"].tolist())
    return balanced_accuracy_score(yt, yp), f1_score(yt, yp, average="macro")


def _lora_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            if ".A" in k or ".B" in k or k.startswith("head.")}


def run_fold(cfg, key, level, fold, device, ckpt_dir=None):
    backbone, transform = model_constructor(
        model_name=cfg["model"]["name"], **cfg["model"].get("kwargs", {}))
    for p in backbone.parameters():
        p.requires_grad = False

    n_inj = inject_lora(backbone, cfg["lora"]["target_modules"],
                        cfg["lora"]["r"], cfg["lora"]["alpha"],
                        cfg["lora"].get("dropout", 0.0),
                        cfg["lora"].get("last_n_blocks"))
    if n_inj == 0:
        raise ValueError(
            f"no nn.Linear matched {cfg['lora']['target_modules']}. timm ViTs "
            f"use ['qkv','proj']; HF models use ['query','value'].")
    backbone = backbone.to(device)

    ds_kw = dict(dataset_key=key, data_root=cfg["data"]["data_root"], level=level)
    full = PathologyDataset(**ds_kw, transform=transform)
    df, c2i = full.data_info, full.class_to_idx

    te_m = test_mask(df, fold, cfg["train"].get("cv_seed", 0))
    if te_m.sum() == 0 or (~te_m).sum() == 0:
        raise ValueError(f"fold {fold} gives an empty split")

    # inner val carved from train, used for checkpoint selection only
    inner = carve_val(df[~te_m], cfg["train"].get("val_frac", 0.1), fold)
    va_m = np.zeros(len(df), dtype=bool)
    va_m[np.where(~te_m)[0][inner]] = True
    tr_m = ~te_m & ~va_m

    def subset(mask):
        ds = copy.copy(full)
        ds.data_info = df[mask].reset_index(drop=True)
        return ds

    tr_ds, va_ds, te_ds = subset(tr_m), subset(va_m), subset(te_m)

    model = LoRAClassifier(backbone, cfg["model"]["name"], len(c2i),
                           feature_dim(backbone, cfg["model"]["name"],
                                       transform, device)).to(device)

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_train_p = sum(p.numel() for p in trainable)
    total = sum(p.numel() for p in model.parameters())
    print(f"  {n_inj} LoRA layers | trainable {n_train_p/1e6:.2f}M of "
          f"{total/1e6:.1f}M ({100*n_train_p/total:.2f}%) | "
          f"train {len(tr_ds)} val {len(va_ds)} test {len(te_ds)}")

    loader = lambda d, s: DataLoader(d, batch_size=cfg["train"]["batch_size"],
                                     shuffle=s, num_workers=cfg["train"]["num_workers"],
                                     pin_memory=True)
    tr, va, te = loader(tr_ds, True), loader(va_ds, False), loader(te_ds, False)

    counts = tr_ds.data_info["class"].value_counts()
    present = (counts > 0).sum()
    w = torch.tensor([len(tr_ds) / (present * counts[c]) if counts.get(c, 0) else 0.0
                      for c in tr_ds.classes], dtype=torch.float32, device=device)
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(trainable, lr=cfg["train"]["lr"],
                            weight_decay=cfg["train"]["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg["train"]["lr"], epochs=cfg["train"]["epochs"],
        steps_per_epoch=len(tr), pct_start=0.1)

    best_val, best_state = -1.0, None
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

        val_ba, _ = evaluate(model, va, device)
        # selection on val only; selecting on test would report a number the
        # model could not have reached without seeing the test set
        if np.isfinite(val_ba) and val_ba > best_val:
            best_val, best_state = val_ba, _lora_state(model)
        print(f"  epoch {ep+1}: loss {run/len(tr):.4f}  val bal_acc {val_ba:.3f}")

    if best_state is not None:
        model.load_state_dict(best_state, strict=False)
    else:
        print("  WARNING: no checkpoint selected (empty val?); using final weights")

    ba, f1 = evaluate(model, te, device)

    if ckpt_dir:
        os.makedirs(ckpt_dir, exist_ok=True)
        # only the trainable tensors: the backbone is unchanged, so storing it
        # would be gigabytes identical to the public checkpoint
        state = best_state if best_state is not None else _lora_state(model)
        path = os.path.join(
            ckpt_dir,
            f"{cfg['model']['name']}_{key}{'_' + level if level else ''}"
            f"_fold{fold}.pt")
        torch.save({
            "lora_state": state,
            "backbone": cfg["model"]["name"],
            "model_kwargs": cfg["model"].get("kwargs", {}),
            "lora_cfg": cfg["lora"],
            "train_cfg": cfg["train"],
            "dataset": key, "level": level, "fold": fold,
            "class_to_idx": c2i,
            "val_balanced_acc": best_val,
            "balanced_acc": ba, "macro_f1": f1,
        }, path)
        print(f"    checkpoint -> {path} "
              f"({sum(v.numel() for v in state.values())/1e6:.2f}M params)")

    return {"balanced_acc": ba, "macro_f1": f1, "val_balanced_acc": best_val,
            "n_train": len(tr_ds), "n_val": len(va_ds), "n_test": len(te_ds),
            "n_lora_layers": n_inj, "trainable_params": n_train_p}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", default=None)
    ap.add_argument("--ckpt_dir", default=None,
                    help="overrides output.checkpoint_dir in the config")
    ap.add_argument("--eval_checkpoint", default=None,
                    help="path to a saved .pt; evaluates and exits")
    args = ap.parse_args()

    if args.eval_checkpoint:
        cfg = yaml.safe_load(open(args.config))
        eval_checkpoint(args.eval_checkpoint, cfg["data"]["data_root"],
                        "cuda" if torch.cuda.is_available() else "cpu",
                        cfg["train"]["batch_size"], cfg["train"]["num_workers"])
        raise SystemExit

    cfg = yaml.safe_load(open(args.config))
    assert torch.cuda.is_available(), "CUDA unavailable - refusing to train on CPU"
    device = torch.device("cuda")
    ckpt_dir = args.ckpt_dir or cfg.get("output", {}).get("checkpoint_dir")

    rows = []
    for entry in cfg["data"]["datasets"]:
        key, level = entry["key"], entry.get("level", "")
        name = f"{key}_{level}" if level else key
        for fold in entry.get("folds", [0]):
            print(f"\n=== {cfg['model']['name']} | {name} | fold {fold}")
            try:
                r = run_fold(cfg, key, level, fold, device, ckpt_dir)
            except Exception as e:
                import traceback; traceback.print_exc()
                print(f"  FAILED: {type(e).__name__}: {e}")
                continue
            print(f"  TEST bal_acc {r['balanced_acc']:.3f}  "
                  f"macro_f1 {r['macro_f1']:.3f}")
            rows.append({"model": cfg["model"]["name"], "dataset": name,
                         "fold": fold, "method": "lora", **r})

    out = args.out or cfg["output"]["file"]
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"\n-> {out}")


# Reloading a trained adapter for feature extraction:
#
#   from train_lora import load_lora
#   backbone, transform, _, meta = load_lora(".../uni_nucls_fold0.pt")
#   feats = get_image_features(backbone, batch, meta["backbone"])