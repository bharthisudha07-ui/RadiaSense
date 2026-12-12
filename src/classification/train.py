"""Training loop for binary and multi-label classification.

Usage:
  python -m src.classification.train --task binary     --csv data/splits/train.csv --val-csv data/splits/val.csv
  python -m src.classification.train --task multilabel --csv data/splits/train.csv --val-csv data/splits/val.csv
CSV columns: path, patient_id, findings  (e.g. 'Effusion|Mass' or 'No Finding')
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.config import CFG, CHEST_LABELS, MODELS_DIR
from src.preprocessing.dataset import XRayDataset
from src.preprocessing.labels import encode_multilabel, to_binary
from src.classification.models import get_model, unfreeze
from src.classification.evaluate import binary_metrics, multilabel_metrics


def make_labels(df: pd.DataFrame, task: str) -> np.ndarray:
    vecs = np.stack([encode_multilabel(f, CHEST_LABELS) for f in df["findings"]])
    if task == "binary":
        return np.array([[to_binary(v)] for v in vecs], dtype=np.float32)
    return vecs


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    ys, ps = [], []
    for x, y in loader:
        ps.append(torch.sigmoid(model(x.to(device))).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(ps)


def run(args):
    torch.manual_seed(CFG.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tr, va = pd.read_csv(args.csv), pd.read_csv(args.val_csv)
    ytr, yva = make_labels(tr, args.task), make_labels(va, args.task)
    n_out = ytr.shape[1]

    tl = DataLoader(XRayDataset(tr, ytr, CFG.image_size, train=True), CFG.batch_size,
                    shuffle=True, num_workers=CFG.num_workers)
    vl = DataLoader(XRayDataset(va, yva, CFG.image_size), CFG.batch_size,
                    num_workers=CFG.num_workers)

    model = get_model(args.arch, n_out).to(device)
    # Class imbalance: weight positives by neg/pos ratio
    pos = ytr.sum(0).clip(min=1)
    pos_weight = torch.tensor((len(ytr) - pos) / pos, dtype=torch.float32, device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    epochs = args.epochs or (CFG.epochs_binary if args.task == "binary" else CFG.epochs_multilabel)
    best, out = -1.0, MODELS_DIR / f"{args.arch}_{args.task}.pt"
    opt = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=CFG.lr)

    for ep in range(epochs):
        if ep == epochs // 2:  # stage 2: fine-tune all layers at lower LR
            unfreeze(model)
            opt = torch.optim.AdamW(model.parameters(), lr=CFG.lr / 10)
        model.train()
        for x, y in tqdm(tl, desc=f"epoch {ep + 1}/{epochs}"):
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = crit(model(x), y)
            loss.backward()
            opt.step()

        y_true, y_prob = predict(model, vl, device)
        if args.task == "binary":
            m = binary_metrics(y_true.ravel(), y_prob.ravel())
            score = m["accuracy"]
        else:
            m = multilabel_metrics(y_true, y_prob, CHEST_LABELS)
            score = m["macro_auc"]
        print(f"val: {m}")
        if score > best:
            best = score
            MODELS_DIR.mkdir(exist_ok=True)
            torch.save({"state_dict": model.state_dict(), "arch": args.arch,
                        "task": args.task, "labels": CHEST_LABELS}, out)
            print(f"saved best -> {out} (score={score:.4f})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["binary", "multilabel"], required=True)
    ap.add_argument("--arch", default="resnet50", choices=["resnet50", "vgg16", "vit"])
    ap.add_argument("--csv", required=True)
    ap.add_argument("--val-csv", required=True)
    ap.add_argument("--epochs", type=int, default=0)
    run(ap.parse_args())
