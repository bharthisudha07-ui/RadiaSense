"""Encoder-decoder report generator.

Encoder: CNN (ResNet50) -> image feature vector.
Decoder: LSTM initialised from image features, input = BioWordVec word embeddings.
Trained with teacher forcing + cross-entropy; decoded with greedy search.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torchvision import models


class ImageEncoder(nn.Module):
    def __init__(self, hidden: int = 512, pretrained: bool = True):
        super().__init__()
        net = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None)
        self.backbone = nn.Sequential(*list(net.children())[:-1])  # up to global avg-pool
        self.proj = nn.Linear(2048, hidden)

    def forward(self, x):
        f = self.backbone(x).flatten(1)
        return torch.tanh(self.proj(f))


class ReportDecoder(nn.Module):
    def __init__(self, emb_matrix: np.ndarray, hidden: int = 512, layers: int = 1,
                 freeze_emb: bool = False):
        super().__init__()
        V, D = emb_matrix.shape
        self.emb = nn.Embedding.from_pretrained(torch.from_numpy(emb_matrix), freeze=freeze_emb, padding_idx=0)
        self.lstm = nn.LSTM(D, hidden, layers, batch_first=True)
        self.out = nn.Linear(hidden, V)
        self.layers = layers

    def forward(self, feats, tokens):
        h0 = feats.unsqueeze(0).repeat(self.layers, 1, 1).contiguous()
        c0 = torch.zeros_like(h0)
        o, _ = self.lstm(self.emb(tokens), (h0, c0))
        return self.out(o)

    @torch.no_grad()
    def greedy(self, feats, sos_id: int, eos_id: int, max_len: int = 80):
        h = feats.unsqueeze(0).repeat(self.layers, 1, 1).contiguous()
        c = torch.zeros_like(h)
        tok = torch.full((feats.size(0), 1), sos_id, dtype=torch.long, device=feats.device)
        out = []
        for _ in range(max_len):
            o, (h, c) = self.lstm(self.emb(tok), (h, c))
            tok = self.out(o[:, -1]).argmax(-1, keepdim=True)
            out.append(tok)
            if (tok == eos_id).all():
                break
        return torch.cat(out, 1)


class ReportGenerator(nn.Module):
    def __init__(self, emb_matrix: np.ndarray, hidden: int = 512):
        super().__init__()
        self.encoder = ImageEncoder(hidden)
        self.decoder = ReportDecoder(emb_matrix, hidden)

    def forward(self, images, tokens):
        return self.decoder(self.encoder(images), tokens)
