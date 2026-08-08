"""
Supervised reference baseline: ResNet-18, ImageNet-init, one fixed recipe for
every dataset. Reuses PathologyDataset and the same splits/folds as the linear
probes, so the numbers are directly comparable.

    python train_baseline.py --config configs/baseline_config.yaml

Output layout:

    <out_dir>/baseline_results.csv         all datasets, one row per run
    <out_dir>/<dataset>/results.csv        that dataset only
    <out_dir>/<dataset>/fold{k}_seed{s}.pt best-val weights + metadata

Each checkpoint stores class_to_idx, the fold/seed, the test scores and the
training config, so it is self-describing without the CSV.

The recipe is deliberately NOT tuned per dataset. Tuning it would turn the
reference point into "effort spent" and break comparability across datasets.
"""

import os
import re
import copy
import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
import wandb
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights
from sklearn.metrics import balanced_accuracy_score, f1_score
from tqdm import tqdm

from data.data_library import PathologyDataset


# ----------------------------------------------------------------- transforms
# Resize to 224 with ImageNet normalisation -- the same input the frozen
# encoders see. Flips/rotations only: colour jitter would train away stain
# sensitivity, which is the thing being measured.
NORM = transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))

TRAIN_TF = transforms.Compose([
    transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomApply([transforms.RandomRotation((90, 90))], p=0.5),
    transforms.ToTensor(),
    NORM,
])

EVAL_TF = transforms.Compose([
    transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.ToTensor(),
    NORM,
])


# ----------------------------------------------------------------- helpers
def make_model(n_classes, device):
    model = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    model.fc = nn.Linear(model.fc.in_features, n_classes)
    return model.to(device)


def class_weights(dataset, device):
    """
    Mirrors class_weight='balanced' in the linear probe.

    `dataset.classes` is the full vocabulary while this subset may not contain
    every class (rare NuCLS classes can be missing from a fold), so absent
    classes get weight 0 rather than raising.
    """
    y = dataset.data_info["class"].astype(str)
    counts = y.value_counts()
    present = (counts > 0).sum()
    w = [len(y) / (present * counts[c]) if counts.get(c, 0) > 0 else 0.0
         for c in dataset.classes]
    missing = [c for c in dataset.classes if counts.get(c, 0) == 0]
    if missing:
        print(f"  WARNING: classes absent from train split: {missing}")
    return torch.tensor(w, dtype=torch.float32, device=device)


def subset(dataset, mask, transform):
    """Copy of `dataset` restricted to `mask`, with its own transform."""
    ds = copy.copy(dataset)
    ds.data_info = dataset.data_info[mask].reset_index(drop=True)
    ds.transform = transform
    return ds


def carve_val(df, frac=0.1, seed=0):
    """Boolean mask marking an inner val set, keeping whole patients together."""
    rng = np.random.default_rng(seed)
    patients = df["patient"].astype(str)
    if patients.nunique() > 5 and not patients.isin(["", "nan"]).all():
        uniq = patients.unique()
        n_val = max(1, int(round(frac * len(uniq))))
        val_pat = set(rng.choice(uniq, n_val, replace=False))
        return patients.isin(val_pat).values
    is_val = np.zeros(len(df), dtype=bool)          # no patient ids -> random rows
    is_val[rng.choice(len(df), max(1, int(frac * len(df))), replace=False)] = True
    return is_val


@torch.no_grad()
def evaluate(model, loader, device):
    if len(loader.dataset) == 0:
        return float("nan"), float("nan")
    model.eval()
    y_true, y_pred = [], []
    for batch in loader:
        logits = model(batch["image"].to(device))
        y_pred.extend(logits.argmax(1).cpu().tolist())
        y_true.extend(batch["label_id"].tolist())
    return (balanced_accuracy_score(y_true, y_pred),
            f1_score(y_true, y_pred, average="macro"))


def train_one(train_ds, val_ds, test_ds, cfg, device, seed,
              tag="", dataset="", fold=None, run_dir=None):
    torch.manual_seed(seed)
    np.random.seed(seed)

    run = None
    if cfg.get("wandb", {}).get("enabled"):
        wb = cfg["wandb"]
        run = wandb.init(
            project=wb.get("project", "cross-scale-baselines"),
            entity=wb.get("entity"),
            group=dataset,                    # one group per dataset
            job_type="resnet18",
            name=tag,
            reinit=True,
            config={**{k: v for k, v in cfg.items() if k != "wandb"},
                    "dataset": dataset, "fold": fold, "seed": seed,
                    "n_classes": len(train_ds.classes),
                    "n_train": len(train_ds), "n_test": len(test_ds)},
        )
        # per-epoch metrics plot against `epoch`; batch loss against `step`
        run.define_metric("step")
        run.define_metric("epoch")
        run.define_metric("train/loss", step_metric="step")
        run.define_metric("train/lr", step_metric="step")
        for m in ("train/epoch_loss", "val/balanced_acc", "val/macro_f1",
                  "val/best_balanced_acc", "train/balanced_acc"):
            run.define_metric(m, step_metric="epoch")
        print(f"  wandb -> {run.url}")
    else:
        print(f"  wandb DISABLED (config: {cfg.get('wandb', {})})")

    loader = lambda ds, shuf: DataLoader(
        ds, batch_size=cfg["batch_size"], shuffle=shuf,
        num_workers=cfg["num_workers"], pin_memory=True)

    tr, va, te = loader(train_ds, True), loader(val_ds, False), loader(test_ds, False)

    model = make_model(len(train_ds.classes), device)
    crit = nn.CrossEntropyLoss(weight=class_weights(train_ds, device))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"],
                            weight_decay=cfg["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=cfg["lr"], epochs=cfg["epochs"], steps_per_epoch=len(tr),
        pct_start=cfg["warmup_frac"])

    best_val, best_state, step = -1.0, None, 0
    for epoch in range(cfg["epochs"]):
        model.train()
        running = 0.0
        for batch in tqdm(tr, desc=f"epoch {epoch+1}/{cfg['epochs']}", leave=False):
            opt.zero_grad()
            loss = crit(model(batch["image"].to(device)),
                        batch["label_id"].to(device))
            loss.backward()
            opt.step()
            sched.step()

            running += loss.item()
            step += 1
            if run and step % cfg.get("log_every", 20) == 0:
                run.log({"step": step,
                         "train/loss": loss.item(),
                         "train/lr": sched.get_last_lr()[0]})

        train_loss = running / max(len(tr), 1)
        train_ba, _ = evaluate(model, tr, device)      # same data, eval mode
        val_ba, val_f1 = evaluate(model, va, device)
        if val_ba > best_val:                       # model selection on val only
            best_val = val_ba
            best_state = copy.deepcopy(model.state_dict())
        print(f"  epoch {epoch+1}: loss {train_loss:.4f}  "
              f"train_ba {train_ba:.3f}  val_ba {val_ba:.3f}  "
              f"val_f1 {val_f1:.3f}")

        if run:
            run.log({"epoch": epoch + 1,
                     "step": step,
                     "train/epoch_loss": train_loss,
                     "train/balanced_acc": train_ba,
                     "val/balanced_acc": val_ba,
                     "val/macro_f1": val_f1,
                     "val/best_balanced_acc": best_val})

    if best_state is not None:
        model.load_state_dict(best_state)
    else:
        print("  WARNING: no checkpoint selected (empty val?); using final weights")
    test_ba, test_f1 = evaluate(model, te, device)

    if run_dir:
        os.makedirs(run_dir, exist_ok=True)
        stem = f"fold{fold}_seed{seed}"
        ckpt = os.path.join(run_dir, f"{stem}.pt")
        torch.save({
            "state_dict": model.state_dict(),       # best-val weights
            "arch": "resnet18",
            "dataset": dataset,
            "fold": fold,
            "seed": seed,
            "class_to_idx": train_ds.class_to_idx,
            "classes": train_ds.classes,
            "val_balanced_acc": best_val,
            "test_balanced_acc": test_ba,
            "test_macro_f1": test_f1,
            "config": {k: v for k, v in cfg.items() if k != "wandb"},
        }, ckpt)
        print(f"    checkpoint -> {ckpt}")

    if run:
        run.log({"test/balanced_acc": test_ba,
                 "test/macro_f1": test_f1,
                 "test/chance": 1.0 / len(train_ds.classes)})
        run.summary.update({"test_balanced_acc": test_ba,
                            "test_macro_f1": test_f1,
                            "val_balanced_acc": best_val})
        run.finish()

    return test_ba, test_f1, best_val


# ----------------------------------------------------------------- per dataset
FOLD_SPLIT_RE = re.compile(r"^fold\d+$")


def resolve_folds(df, n_folds=5):
    """
    Returns (kind, folds).
      'splits'      -> official train/val/test in the `split` column
                       (acevedo, wbc_attr, lld)
      'fold_col'    -> numeric `fold` column
                       (breakhis, databiox, kather5k, helmholtz, nucls, fnac)
      'fold_split'  -> `split` holds fold1/fold2/fold3            (pannuke)
      'cv5'         -> neither; folds generated here              (matek)

    The 'cv5' case MUST match linear_probe.inner_cv, or the baseline and the
    probes are scored on different partitions and the headroom is meaningless.
    """
    splits = df["split"].astype(str).fillna("")
    if (splits == "test").any():
        return "splits", [None]

    if "fold" in df.columns:
        folds = pd.to_numeric(df["fold"], errors="coerce")
        if (folds >= 0).any():
            return "fold_col", sorted(int(f) for f in folds.dropna().unique() if f >= 0)

    uniq = {u for u in splits.unique() if u not in ("", "nan")}
    if uniq and all(FOLD_SPLIT_RE.match(u) for u in uniq):
        return "fold_split", sorted(uniq)

    return "cv5", list(range(n_folds))


def cv5_test_mask(df, fold, n_folds=5, seed=0):
    """
    Test mask for one fold of the generated 5-fold CV. Mirrors
    linear_probe.inner_cv: patient-grouped when patient ids exist, plain
    stratified otherwise.
    """
    from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

    groups = df["patient"].astype(str)
    grouped = groups.nunique() > n_folds and not groups.isin(["", "nan"]).all()
    if grouped:
        cv = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        splits = cv.split(df, df["class"].astype(str), groups)
    else:
        cv = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
        splits = cv.split(df, df["class"].astype(str))

    _, te_idx = list(splits)[fold]
    mask = np.zeros(len(df), dtype=bool)
    mask[te_idx] = True
    return mask


def run_dataset(entry, cfg, device, out_dir):
    key, level = entry["key"], entry.get("level", "")
    name = f"{key}_{level}" if level else key
    run_dir = os.path.join(out_dir, name)          # one folder per dataset
    os.makedirs(run_dir, exist_ok=True)

    full = PathologyDataset(key, cfg["data_root"], level=level, transform=EVAL_TF)
    df = full.data_info
    c2i = full.class_to_idx
    kind, folds = resolve_folds(df, cfg.get("n_folds", 5))
    print(f"\n### {name}: {kind}, {len(folds)} run(s), {len(c2i)} classes")

    rows = []
    for fold in folds:
        for seed in cfg["seeds"]:
            if kind == "splits":
                tr_m = (df["split"].astype(str) == "train").values
                va_m = (df["split"].astype(str) == "val").values
                te_m = (df["split"].astype(str) == "test").values
                if not va_m.any():                       # no official val
                    va_m = carve_val(df[tr_m], cfg["val_frac"], seed)
                    idx = np.where(tr_m)[0]
                    va_full = np.zeros(len(df), dtype=bool)
                    va_full[idx[va_m]] = True
                    tr_m, va_m = tr_m & ~va_full, va_full
            else:
                if kind == "cv5":
                    te_m = cv5_test_mask(df, fold, cfg.get("n_folds", 5),
                                         cfg.get("cv_seed", 0))
                else:
                    col = (df["fold"] if kind == "fold_col"
                           else df["split"].astype(str))
                    te_m = (col == fold).values
                tr_m = ~te_m
                inner = carve_val(df[tr_m], cfg["val_frac"], seed)
                idx = np.where(tr_m)[0]
                va_m = np.zeros(len(df), dtype=bool)
                va_m[idx[inner]] = True
                tr_m = tr_m & ~va_m

            train_ds = subset(full, tr_m, TRAIN_TF)
            val_ds = subset(full, va_m, EVAL_TF)
            test_ds = subset(full, te_m, EVAL_TF)

            tag = f"{name}|fold{fold}|seed{seed}"
            print(f"\n=== {tag}  train {len(train_ds)}  val {len(val_ds)}  "
                  f"test {len(test_ds)}")

            ba, f1, val_ba = train_one(train_ds, val_ds, test_ds, cfg, device,
                                       seed, tag, name, fold, run_dir)
            print(f"    TEST bal_acc {ba:.3f}  macro_f1 {f1:.3f}")

            rows.append({
                "model": "resnet18",
                "dataset": name,
                "fold": -1 if fold is None else fold,
                "seed": seed,
                "balanced_acc": ba,
                "macro_f1": f1,
                "val_balanced_acc": val_ba,
                "n_train": len(train_ds),
                "n_test": len(test_ds),
                "n_classes": len(c2i),
                "chance": 1.0 / len(c2i),
                "checkpoint": os.path.join(run_dir, f"fold{fold}_seed{seed}.pt"),
            })

    # per-dataset results next to that dataset's checkpoints
    res = pd.DataFrame(rows)
    res.to_csv(os.path.join(run_dir, "results.csv"), index=False)
    print(f"\n{name}: test bal_acc {res['balanced_acc'].mean():.3f} "
          f"+/- {res['balanced_acc'].std():.3f}  (chance {res['chance'].iloc[0]:.3f})")
    print(f"  -> {run_dir}")
    return rows


# ----------------------------------------------------------------- main
if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--datasets", nargs="+", default=None, help="subset by key")
    args = p.parse_args()

    with open(args.config) as f:
        conf = yaml.safe_load(f)

    cfg = {**conf["training"],
           "data_root": conf["data"]["data_root"],
           "wandb": conf.get("wandb", {})}
    device = torch.device(cfg.get("device", "cuda")
                          if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA unavailable - refusing to train on CPU"

    out_dir = conf["output"]["directory"]
    os.makedirs(out_dir, exist_ok=True)
    out_file = os.path.join(out_dir, "baseline_results.csv")

    entries = conf["data"]["datasets"]
    if args.datasets:
        entries = [e for e in entries if e["key"] in args.datasets]

    all_rows = []
    if os.path.isfile(out_file):                     # resume
        all_rows = pd.read_csv(out_file).to_dict("records")
        done = {(r["dataset"], r["fold"], r["seed"]) for r in all_rows}
    else:
        done = set()

    for entry in entries:
        name = f"{entry['key']}_{entry['level']}" if entry.get("level") else entry["key"]
        if any(d == name for d, _, _ in done):
            print(f"skipping {name}, already trained")
            continue
        try:
            all_rows.extend(run_dataset(entry, cfg, device, out_dir))
            pd.DataFrame(all_rows).to_csv(out_file, index=False)
        except Exception as e:
            import traceback; traceback.print_exc()
            print(f"  FAILED {name}: {type(e).__name__}: {e}")

    df = pd.DataFrame(all_rows)
    print("\n=== reference baseline (mean over folds and seeds) ===")
    print(df.groupby("dataset")[["balanced_acc", "macro_f1", "chance"]]
            .agg(["mean", "std"]).round(3).to_string())