"""Classification backbones: ResNet50 / VGG16 (CNN) and ViT (advanced)."""
from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


def build_resnet50(num_outputs: int, pretrained: bool = True, freeze_backbone: bool = True) -> nn.Module:
    """Transfer learning: ImageNet-pretrained ResNet50 + new head.

    num_outputs=1  -> binary (normal vs abnormal), use BCEWithLogitsLoss
    num_outputs=14 -> multi-label, use BCEWithLogitsLoss (sigmoid per class)
    """
    weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    net = models.resnet50(weights=weights)
    if freeze_backbone:
        for p in net.parameters():
            p.requires_grad = False
    net.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(net.fc.in_features, num_outputs))
    return net


def build_vgg16(num_outputs: int, pretrained: bool = True, freeze_backbone: bool = True) -> nn.Module:
    weights = models.VGG16_Weights.IMAGENET1K_V1 if pretrained else None
    net = models.vgg16(weights=weights)
    if freeze_backbone:
        for p in net.features.parameters():
            p.requires_grad = False
    net.classifier[-1] = nn.Linear(net.classifier[-1].in_features, num_outputs)
    return net


def build_vit(num_outputs: int, pretrained: bool = True, name: str = "vit_base_patch16_224") -> nn.Module:
    """Vision Transformer via timm (intermediate exploration)."""
    import timm
    return timm.create_model(name, pretrained=pretrained, num_classes=num_outputs)


def unfreeze(net: nn.Module) -> None:
    """Fine-tuning stage: unfreeze everything (use a lower LR)."""
    for p in net.parameters():
        p.requires_grad = True


def get_model(arch: str, num_outputs: int, **kw) -> nn.Module:
    arch = arch.lower()
    if arch == "resnet50":
        return build_resnet50(num_outputs, **kw)
    if arch == "vgg16":
        return build_vgg16(num_outputs, **kw)
    if arch == "vit":
        return build_vit(num_outputs, **kw)
    raise ValueError(f"Unknown arch '{arch}'")


def last_conv_layer(net: nn.Module, arch: str) -> nn.Module:
    """Target layer for Grad-CAM."""
    arch = arch.lower()
    if arch == "resnet50":
        return net.layer4[-1]
    if arch == "vgg16":
        return net.features[-1]
    raise ValueError("Grad-CAM target layer is defined for CNNs (resnet50, vgg16). "
                     "For ViT use attention rollout instead.")
