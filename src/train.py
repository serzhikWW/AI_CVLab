"""Общий цикл обучения и оценки, используемый всеми скриптами экспериментов.

Цикл намеренно небольшой: один оптимизатор, один scheduler, ранняя остановка
по лучшему F1 на валидации. Всё, что отличается между экспериментами
(модель, трансформы, функция потерь, сэмплер), передаётся аргументами.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .metrics import ClassificationReport, compute_metrics, pretty_print


@dataclass
class TrainHistory:
    """История потерь и метрик по эпохам — пригодится для графиков/отчёта."""

    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    val_metrics: list[dict] = field(default_factory=list)


@dataclass
class TrainConfig:
    """Гиперпараметры для :func:`train_classifier`."""

    epochs: int = 10
    lr: float = 1e-3
    weight_decay: float = 1e-4
    use_scheduler: bool = False
    early_stop_patience: int = 5
    grad_clip: float | None = 1.0


def _step_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    grad_clip: float | None = None,
    desc: str = "train",
) -> tuple[float, list[int], list[int], list[float]]:
    """Прогоняет одну эпоху. Возвращает среднюю потерю и собранные предсказания."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    n_total = 0
    y_true_all: list[int] = []
    y_pred_all: list[int] = []
    y_score_all: list[float] = []

    for images, labels in tqdm(loader, desc=desc, leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with torch.set_grad_enabled(is_train):
            logits = model(images)
            loss = criterion(logits, labels)
            if is_train:
                optimizer.zero_grad()
                loss.backward()
                if grad_clip is not None:
                    nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

        probs = torch.softmax(logits, dim=1)[:, 1].detach().cpu().tolist()
        preds = logits.argmax(dim=1).detach().cpu().tolist()
        y_true_all.extend(labels.cpu().tolist())
        y_pred_all.extend(preds)
        y_score_all.extend(probs)

        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        n_total += batch_size

    return total_loss / max(n_total, 1), y_true_all, y_pred_all, y_score_all


def train_classifier(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    device: torch.device,
    config: TrainConfig,
    class_weights: torch.Tensor | None = None,
    param_groups: Iterable[dict] | None = None,
    checkpoint_path: str | Path | None = None,
) -> tuple[TrainHistory, ClassificationReport]:
    """Обучает ``model`` с ранней остановкой по val F1.

    Параметры
    ---------
    model : nn.Module
        Обучаемая модель. Внутри переносится на ``device``.
    train_loader, val_loader : DataLoader
        DataLoader'ы для двух сплитов.
    device : torch.device
        CPU или CUDA.
    config : TrainConfig
        Набор гиперпараметров.
    class_weights : Tensor, опционально
        Веса классов, передаваемые в ``nn.CrossEntropyLoss``. Пригодится, когда
        сэмплер НЕ сбалансирован по классам.
    param_groups : iterable of dict, опционально
        Если передано — используется как ``params`` для оптимизатора.
        Позволяет задать разные LR для бэкбоны и головы.
    checkpoint_path : str | Path, опционально
        Если задан, сюда сохраняется ``state_dict`` лучшей модели.

    Возвращает
    ----------
    history : TrainHistory
    best_val_report : ClassificationReport
        Метрики валидации на эпохе с лучшим F1.
    """
    model.to(device)

    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device) if class_weights is not None else None)

    params = param_groups if param_groups is not None else [{"params": [p for p in model.parameters() if p.requires_grad]}]
    optimizer = torch.optim.AdamW(params, lr=config.lr, weight_decay=config.weight_decay)
    scheduler = (
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
        if config.use_scheduler
        else None
    )

    history = TrainHistory()
    best_f1 = -1.0
    best_report: ClassificationReport | None = None
    patience_left = config.early_stop_patience

    for epoch in range(1, config.epochs + 1):
        train_loss, *_ = _step_loader(
            model, train_loader, device, criterion, optimizer,
            grad_clip=config.grad_clip, desc=f"epoch {epoch} [train]",
        )
        val_loss, y_true, y_pred, y_score = _step_loader(
            model, val_loader, device, criterion, optimizer=None, desc=f"epoch {epoch} [val]",
        )
        val_report = compute_metrics(y_true, y_pred, y_score)
        history.train_loss.append(train_loss)
        history.val_loss.append(val_loss)
        history.val_metrics.append(val_report.as_row())

        print(
            f"[эпоха {epoch:02d}] "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_f1={val_report.f1:.4f} val_acc={val_report.accuracy:.4f}"
        )

        if scheduler is not None:
            scheduler.step()

        improved = val_report.f1 > best_f1
        if improved:
            best_f1 = val_report.f1
            best_report = val_report
            patience_left = config.early_stop_patience
            if checkpoint_path is not None:
                Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), checkpoint_path)
        else:
            patience_left -= 1
            if patience_left <= 0:
                print(f"Ранняя остановка на эпохе {epoch} (нет улучшений {config.early_stop_patience} эпох подряд)")
                break

    assert best_report is not None
    return history, best_report


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> ClassificationReport:
    """Прогоняет инференс по ``loader`` и возвращает полный отчёт с метриками."""
    model.to(device).eval()
    y_true_all: list[int] = []
    y_pred_all: list[int] = []
    y_score_all: list[float] = []
    for images, labels in tqdm(loader, desc="eval", leave=False):
        images = images.to(device, non_blocking=True)
        logits = model(images)
        probs = torch.softmax(logits, dim=1)[:, 1].cpu().tolist()
        preds = logits.argmax(dim=1).cpu().tolist()
        y_true_all.extend(labels.tolist())
        y_pred_all.extend(preds)
        y_score_all.extend(probs)
    report = compute_metrics(y_true_all, y_pred_all, y_score_all)
    pretty_print(report, title="оценка на тесте")
    return report
