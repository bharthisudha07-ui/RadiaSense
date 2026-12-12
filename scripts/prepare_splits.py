"""Build train/val/test CSVs (patient-level split) from NIH ChestX-ray14 metadata.

Usage:
  python scripts/prepare_splits.py --csv data/raw/nih/Data_Entry_2017.csv --images data/raw/nih/images
Writes data/splits/{train,val,test}.csv with columns: path, patient_id, findings
"""
import argparse
from pathlib import Path

import pandas as pd

from src.config import CFG, DATA_DIR
from src.preprocessing.labels import clean_dataframe, patient_level_split


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--images", required=True)
    a = ap.parse_args()

    meta = pd.read_csv(a.csv)
    img_dir = Path(a.images)
    df = pd.DataFrame({
        "path": [str(img_dir / n) for n in meta["Image Index"]],
        "patient_id": meta["Patient ID"],
        "findings": meta["Finding Labels"],
    })
    df = df[[Path(p).exists() for p in df["path"]]]          # drop rows whose file is missing
    df = clean_dataframe(df)
    tr, va, te = patient_level_split(df, "patient_id", CFG.val_fraction, CFG.test_fraction, CFG.seed)
    out = DATA_DIR / "splits"
    out.mkdir(parents=True, exist_ok=True)
    for name, part in (("train", tr), ("val", va), ("test", te)):
        part.to_csv(out / f"{name}.csv", index=False)
        print(name, len(part))


if __name__ == "__main__":
    main()
