"""Train the encoder-decoder report generator and evaluate BLEU-4.

CSV columns: path, report  (e.g. built from the Open-i / Indiana University XML reports).
Usage: python -m src.report_generation.train_report --csv data/splits/openi_train.csv \
        --val-csv data/splits/openi_val.csv --biowordvec data/raw/BioWordVec_PubMed_MIMICIII_d200.vec.bin
NOTE: written for reproducibility; not run on real data in this repository's CI.
"""
from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from src.config import CFG, MODELS_DIR
from src.preprocessing.dicom_io import load_image
from src.preprocessing.transforms import preprocess
from src.report_generation.bleu import corpus_bleu4
from src.report_generation.biowordvec import build_embedding_matrix
from src.report_generation.model import ReportGenerator
from src.report_generation.vocab import Vocab, tokenize


class PairDS(Dataset):
    def __init__(self, df, vocab):
        self.df, self.v = df.reset_index(drop=True), vocab

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        x, _ = preprocess(load_image(self.df.path[i]), CFG.image_size)
        return torch.from_numpy(x), torch.tensor(self.v.encode(self.df.report[i]))


def collate(b):
    xs, ys = zip(*b)
    return torch.stack(xs), pad_sequence(ys, batch_first=True, padding_value=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--val-csv", required=True)
    ap.add_argument("--biowordvec", default=None)
    ap.add_argument("--epochs", type=int, default=10)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tr, va = pd.read_csv(a.csv), pd.read_csv(a.val_csv)
    vocab = Vocab(min_freq=3).build(tr.report)
    emb, hit = build_embedding_matrix(vocab, a.biowordvec)
    print(f"vocab={len(vocab)}  BioWordVec coverage={hit:.1%}")
    model = ReportGenerator(emb).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    crit = nn.CrossEntropyLoss(ignore_index=0)
    tl = DataLoader(PairDS(tr, vocab), 16, shuffle=True, collate_fn=collate)
    vl = DataLoader(PairDS(va, vocab), 16, collate_fn=collate)
    sos, eos = vocab.stoi["<sos>"], vocab.stoi["<eos>"]
    for ep in range(a.epochs):
        model.train()
        for x, y in tl:
            x, y = x.to(dev), y.to(dev)
            logits = model(x, y[:, :-1])
            loss = crit(logits.reshape(-1, logits.size(-1)), y[:, 1:].reshape(-1))
            opt.zero_grad(); loss.backward(); opt.step()
        model.eval()
        refs, hyps = [], []
        for x, y in vl:
            gen = model.decoder.greedy(model.encoder(x.to(dev)), sos, eos)
            for g, r in zip(gen.cpu().tolist(), y.tolist()):
                hyps.append(tokenize(vocab.decode(g)))
                refs.append(tokenize(vocab.decode(r[1:])))
        print(f"epoch {ep + 1}: val BLEU-4 = {corpus_bleu4(refs, hyps):.4f} (target > {CFG.target_bleu4}, not guaranteed)")
    MODELS_DIR.mkdir(exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "vocab": vocab.itos}, MODELS_DIR / "report_generator.pt")


if __name__ == "__main__":
    main()
