"""EXPERIMENTAL / PROPOSED UPGRADE: Attention U-Net for semantic segmentation.

This is part of the "attention-infused segmentation" future enhancement. It is
provided as a starting point and is NOT part of the core pipeline.
"""
from __future__ import annotations

import torch
import torch.nn as nn


def conv_block(i, o):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True),
                         nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class AttentionGate(nn.Module):
    """Additive attention gate: skip features are re-weighted by the decoder signal."""

    def __init__(self, f_g, f_l, f_int):
        super().__init__()
        self.wg = nn.Sequential(nn.Conv2d(f_g, f_int, 1), nn.BatchNorm2d(f_int))
        self.wx = nn.Sequential(nn.Conv2d(f_l, f_int, 1), nn.BatchNorm2d(f_int))
        self.psi = nn.Sequential(nn.Conv2d(f_int, 1, 1), nn.BatchNorm2d(1), nn.Sigmoid())
        self.relu = nn.ReLU(inplace=True)

    def forward(self, g, x):
        return x * self.psi(self.relu(self.wg(g) + self.wx(x)))


class AttentionUNet(nn.Module):
    def __init__(self, in_ch=1, out_ch=1, base=32):
        super().__init__()
        c = [base, base * 2, base * 4, base * 8]
        self.enc = nn.ModuleList([conv_block(in_ch, c[0]), conv_block(c[0], c[1]),
                                  conv_block(c[1], c[2]), conv_block(c[2], c[3])])
        self.pool = nn.MaxPool2d(2)
        self.bott = conv_block(c[3], c[3] * 2)
        self.up, self.att, self.dec = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        prev = c[3] * 2
        for ch in reversed(c):
            self.up.append(nn.ConvTranspose2d(prev, ch, 2, stride=2))
            self.att.append(AttentionGate(ch, ch, ch // 2))
            self.dec.append(conv_block(ch * 2, ch))
            prev = ch
        self.head = nn.Conv2d(c[0], out_ch, 1)

    def forward(self, x):
        skips = []
        for e in self.enc:
            x = e(x)
            skips.append(x)
            x = self.pool(x)
        x = self.bott(x)
        for up, att, dec, s in zip(self.up, self.att, self.dec, reversed(skips)):
            x = up(x)
            x = dec(torch.cat([att(x, s), x], dim=1))
        return self.head(x)  # logits; apply sigmoid for probabilities


class DiceLoss(nn.Module):
    def forward(self, logits, target, eps=1e-6):
        p = torch.sigmoid(logits)
        inter = (p * target).sum(dim=(1, 2, 3))
        return 1 - ((2 * inter + eps) / (p.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + eps)).mean()
