"""Эксперимент 3: собственные модели, бейзлайн-режим.

Обучаем :class:`SimpleCNN` и :class:`SimpleViT` из ``src.models_custom``
на простых трансформах из эксперимента 1. Так мы отделяем эффект
*архитектуры* от эффекта *приёмов обучения* (последний измеряем
в эксперименте 4).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.augmentations import baseline_eval_transforms, baseline_train_transforms
from src.data_loaders import build_datasets, build_loaders, compute_class_weights
from src.models_custom import SimpleCNN, SimpleViT
from src.train import TrainConfig, evaluate, train_classifier
from src.utils import count_parameters, ensure_dir, get_device, save_json, set_seed


def build_custom(name: str) -> torch.nn.Module:
    """Создаёт кастомную модель по короткому имени."""
    if name == "simple_cnn":
        return SimpleCNN(num_classes=2)
    if name == "simple_vit":
        return SimpleViT(num_classes=2, embed_dim=192, depth=6, num_heads=3)
    raise KeyError(name)


def parse_args() -> argparse.Namespace:
    """Аргументы командной строки."""
    p = argparse.ArgumentParser(description="Кастомные модели, бейзлайн (задание 4 a-e)")
    p.add_argument("--data-root", default="data")
    p.add_argument("--results-dir", default="results/03_custom_baseline")
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--models", nargs="+", default=["simple_cnn", "simple_vit"])
    return p.parse_args()


def main() -> None:
    """Точка входа: обучает кастомные модели на простых трансформах."""
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    print(f"Используется устройство: {device}")

    results_dir = ensure_dir(args.results_dir)

    train_tf = baseline_train_transforms(args.image_size)
    eval_tf = baseline_eval_transforms(args.image_size)
    train_ds, val_ds, test_ds, _ = build_datasets(args.data_root, train_tf, eval_tf, seed=args.seed)

    class_weights = compute_class_weights(train_ds)
    print(f"Веса классов (real, ai) = {class_weights.tolist()}")

    train_loader, val_loader, test_loader = build_loaders(
        train_ds, val_ds, test_ds,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_weighted_sampler=False,
    )

    summary: dict[str, dict] = {}
    cfg = TrainConfig(epochs=args.epochs, lr=args.lr, use_scheduler=False)

    for model_name in args.models:
        print(f"\n========== Обучение {model_name} (с нуля) ==========")
        model = build_custom(model_name)
        print(f"Параметров: {count_parameters(model):,}")

        ckpt = results_dir / f"{model_name}.pt"
        history, best_val = train_classifier(
            model, train_loader, val_loader, device, cfg,
            class_weights=class_weights,
            checkpoint_path=ckpt,
        )
        model.load_state_dict(torch.load(ckpt, map_location=device))
        test_report = evaluate(model, test_loader, device)

        summary[model_name] = {
            "val_best": best_val.as_row(),
            "val_confusion": best_val.confusion,
            "test": test_report.as_row(),
            "test_confusion": test_report.confusion,
            "history": {
                "train_loss": history.train_loss,
                "val_loss": history.val_loss,
                "val_metrics": history.val_metrics,
            },
        }

    save_json(summary, results_dir / "summary.json")
    print(f"\nСводка записана в {results_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
