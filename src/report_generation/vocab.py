"""Tokenizer / vocabulary for radiology reports."""
from __future__ import annotations

import re
from collections import Counter
from typing import Dict, Iterable, List

PAD, SOS, EOS, UNK = "<pad>", "<sos>", "<eos>", "<unk>"


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+|[.,;:%/-]", text.lower())


class Vocab:
    def __init__(self, min_freq: int = 2):
        self.min_freq = min_freq
        self.itos: List[str] = [PAD, SOS, EOS, UNK]
        self.stoi: Dict[str, int] = {t: i for i, t in enumerate(self.itos)}

    def build(self, texts: Iterable[str]) -> "Vocab":
        cnt = Counter(tok for t in texts for tok in tokenize(t))
        for tok, c in cnt.most_common():
            if c >= self.min_freq and tok not in self.stoi:
                self.stoi[tok] = len(self.itos)
                self.itos.append(tok)
        return self

    def encode(self, text: str, max_len: int = 100) -> List[int]:
        ids = [self.stoi[SOS]] + [self.stoi.get(t, self.stoi[UNK]) for t in tokenize(text)][:max_len - 2]
        return ids + [self.stoi[EOS]]

    def decode(self, ids: Iterable[int]) -> str:
        out = []
        for i in ids:
            t = self.itos[i]
            if t == EOS:
                break
            if t not in (PAD, SOS):
                out.append(t)
        return " ".join(out)

    def __len__(self):
        return len(self.itos)
