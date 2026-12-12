"""Train Mask R-CNN on (image, binary mask) pairs and report mean Dice.

Expected layout:  <root>/images/xxx.png   <root>/masks/xxx.png (non-zero = abnormal region)
Boxes are derived from the connected components of each mask.
Usage: python -m src.segmentation.train_maskrcnn --root data/processed/seg --epochs 10
NOTE: written for reproducibility; not run on real data in this repository's CI.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.config import MODELS_DIR
from src.segmentation.mask_rcnn import build_maskrcnn, segment
from src.segmentation.metrics import mean_dice


class SegDataset(Dataset):
    def __init__(self, root: str):
        self.imgs = sorted(Path(root, "images").glob("*.png"))
        self.root = Path(root)

    def __len__(self):
        return len(self.imgs)

    def __getitem__(self, i):
        p = self.imgs[i]
        img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(str(self.root / "masks" / p.name), cv2.IMREAD_GRAYSCALE) > 0
        n, lab = cv2.connectedComponents(mask.astype(np.uint8))
        boxes, masks = [], []
        for k in range(1, n):
            ys, xs = np.where(lab == k)
            if len(xs) < 10:
                continue
            boxes.append([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1])
            masks.append(lab == k)
        x = torch.from_numpy(img).float().div(255).unsqueeze(0).repeat(3, 1, 1)
        t = {"boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
             "labels": torch.ones(len(boxes), dtype=torch.int64),
             "masks": torch.from_numpy(np.array(masks, dtype=np.uint8)).reshape(len(boxes), *img.shape)}
        return x, t, mask


def collate(b):
    return tuple(zip(*b))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ds = SegDataset(a.root)
    n_val = max(1, int(0.15 * len(ds)))
    tr, va = torch.utils.data.random_split(ds, [len(ds) - n_val, n_val], torch.Generator().manual_seed(42))
    dl = DataLoader(tr, batch_size=2, shuffle=True, collate_fn=collate)
    model = build_maskrcnn(num_classes=2).to(dev)
    opt = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=5e-3, momentum=0.9, weight_decay=5e-4)
    for ep in range(a.epochs):
        model.train()
        for xs, ts, _ in dl:
            xs = [x.to(dev) for x in xs]
            ts = [{k: v.to(dev) for k, v in t.items()} for t in ts]
            loss = sum(model(xs, ts).values())
            opt.zero_grad(); loss.backward(); opt.step()
        preds, gts = [], []
        for i in va.indices:
            img = cv2.imread(str(ds.imgs[i]), cv2.IMREAD_GRAYSCALE)
            preds.append(segment(model, img, device=dev)["mask"]); gts.append(ds[i][2])
            model.to(dev)
        print(f"epoch {ep + 1}: val mean Dice = {mean_dice(preds, gts):.4f}")
    MODELS_DIR.mkdir(exist_ok=True)
    torch.save(model.state_dict(), MODELS_DIR / "maskrcnn.pt")


if __name__ == "__main__":
    main()
