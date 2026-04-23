"""Хелперы, собирающие троицы ``DataLoader`` для всего пайплайна.

Вынесены отдельно, чтобы каждый эксперимент оставался коротким и чтобы
одна и та же конфигурация DataLoader'ов использовалась во всех заданиях (2/3/4).
"""

from __future__ import annotations

from typing import Callable

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from .dataset import AIvsRealDataset, Sample, build_sample_index, stratified_split


def build_datasets(
    data_root: str,
    train_tf: Callable,
    eval_tf: Callable,
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> tuple[AIvsRealDataset, AIvsRealDataset, AIvsRealDataset, list[Sample]]:
    """Читает датасет с диска и заворачивает каждый сплит в ``AIvsRealDataset``.

    Возвращает
    ----------
    train_ds, val_ds, test_ds : AIvsRealDataset
    full_samples : list[Sample]
        Плоский список всех найденных объектов — удобно для отчёта по
        распределению классов.
    """
    samples = build_sample_index(data_root)
    train_s, val_s, test_s = stratified_split(samples, val_size=val_size, test_size=test_size, seed=seed)

    train_ds = AIvsRealDataset(train_s, transform=train_tf)
    val_ds = AIvsRealDataset(val_s, transform=eval_tf)
    test_ds = AIvsRealDataset(test_s, transform=eval_tf)
    return train_ds, val_ds, test_ds, samples


def build_loaders(
    train_ds: AIvsRealDataset,
    val_ds: AIvsRealDataset,
    test_ds: AIvsRealDataset,
    batch_size: int = 32,
    num_workers: int = 2,
    use_weighted_sampler: bool = False,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """Собирает троицу DataLoader'ов; по флагу балансирует training sampler."""
    if use_weighted_sampler:
        weights = train_ds.sample_weights()
        sampler: WeightedRandomSampler | None = WeightedRandomSampler(
            weights=torch.tensor(weights, dtype=torch.double),
            num_samples=len(weights),
            replacement=True,
        )
        shuffle = False
    else:
        sampler = None
        shuffle = True

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, val_loader, test_loader


def compute_class_weights(train_ds: AIvsRealDataset) -> torch.Tensor:
    """Возвращает ``torch.Tensor`` с обратно-частотными весами ``[w_real, w_ai]``.

    Передаётся в ``nn.CrossEntropyLoss(weight=...)``, когда сэмплер
    сам по себе НЕ выравнивает классы.
    """
    counts = train_ds.class_counts()
    total = sum(counts.values())
    weights = [total / (2.0 * counts[c]) if counts[c] > 0 else 0.0 for c in (0, 1)]
    return torch.tensor(weights, dtype=torch.float32)
