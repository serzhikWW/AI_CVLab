"""Фабрики моделей из torchvision для бейзлайна.

ТЗ требует две модели — свёрточную и трансформерную. Намеренно берём
небольшие варианты, чтобы прогон на одной GPU / даже на CPU оставался
реалистичным по времени.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


def build_resnet18(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    """Создаёт ResNet-18 с заново инициализированной классификационной головой.

    Параметры
    ---------
    num_classes : int
        Количество выходных классов (2 для задачи AI vs Real).
    pretrained : bool
        Если ``True``, загружает веса, предобученные на ImageNet. Настоятельно
        рекомендуется — датасет маленький, обучение с нуля переобучит модель.
    """
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def build_vit_b16(num_classes: int = 2, pretrained: bool = True) -> nn.Module:
    """Создаёт ViT-B/16 (трансформер) с новой классификационной головой."""
    weights = models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.vit_b_16(weights=weights)
    in_features = model.heads.head.in_features
    model.heads.head = nn.Linear(in_features, num_classes)
    return model


def freeze_backbone(model: nn.Module, unfreeze_head_only: bool = False) -> None:
    """Замораживает все параметры, при необходимости размораживает только голову.

    Полезно, когда ресурсы очень ограничены и нужен только linear probe.
    """
    for p in model.parameters():
        p.requires_grad = False
    if not unfreeze_head_only:
        return
    # ResNet → ``fc``; ViT → ``heads``
    for attr in ("fc", "heads", "classifier"):
        if hasattr(model, attr):
            head = getattr(model, attr)
            for p in head.parameters():
                p.requires_grad = True
            break


MODEL_REGISTRY: dict[str, callable] = {
    "resnet18": build_resnet18,
    "vit_b16": build_vit_b16,
}


def build_model(name: str, **kwargs) -> nn.Module:
    """Диспатчер на одну из фабрик из :data:`MODEL_REGISTRY`."""
    if name not in MODEL_REGISTRY:
        raise KeyError(f"Неизвестная модель '{name}'. Доступны: {list(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[name](**kwargs)
