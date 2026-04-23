"""Эксперимент 1: бейзлайн на torchvision.

Цель
----
Обучить *без* дополнительных приёмов:
* ResNet-18 (свёрточное семейство),
* ViT-B/16 (трансформерное семейство).

Веса инициализируются из ImageNet-предобучения, затем вся сеть дообучается.
Дисбаланс классов тут НЕ компенсируется — мы специально хотим увидеть наивный
бейзлайн, чтобы улучшенной версии (эксперимент 2) было что превосходить.

Запуск
------
Из корня проекта: ``python experiments/01_baseline.py``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.augmentations import baseline_eval_transforms, baseline_train_transforms
from src.data_loaders import build_datasets, build_loaders
from src.metrics import pretty_print
from src.models_torchvision import build_model
from src.train import TrainConfig, evaluate, train_classifier
from src.utils import count_parameters, ensure_dir, get_device, save_json, set_seed


MODELS: tuple[str, ...] = ("resnet18", "vit_b16")


def parse_args() -> argparse.Namespace:
    """Аргументы командной строки для бейзлайн-эксперимента."""
    p = argparse.ArgumentParser(description="Бейзлайн на torchvision (задание 2)")
    p.add_argument("--data-root", default="data", help="Корневая папка датасета")
    p.add_argument("--results-dir", default="results/01_baseline")
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    return p.parse_args()


def main() -> None:
    """Точка входа: обучает каждую выбранную модель и пишет метрики в JSON."""
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    print(f"Используется устройство: {device}")

    results_dir = ensure_dir(args.results_dir)

    train_tf = baseline_train_transforms(args.image_size)
    eval_tf = baseline_eval_transforms(args.image_size)
    train_ds, val_ds, test_ds, _ = build_datasets(args.data_root, train_tf, eval_tf, seed=args.seed)
    print(
        f"Train={len(train_ds)} Val={len(val_ds)} Test={len(test_ds)}\n"
        f"Количество объектов по классам (train): {train_ds.class_counts()}"
    )

    train_loader, val_loader, test_loader = build_loaders(
        train_ds, val_ds, test_ds,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_weighted_sampler=False,
    )

    summary: dict[str, dict] = {}
    cfg = TrainConfig(epochs=args.epochs, lr=args.lr, use_scheduler=False)

    for model_name in args.models:
        print(f"\n========== Обучение {model_name} ==========")
        model = build_model(model_name, num_classes=2, pretrained=True)
        print(f"Параметров: {count_parameters(model):,}")

        ckpt = results_dir / f"{model_name}.pt"
        history, best_val = train_classifier(
            model, train_loader, val_loader, device, cfg,
            checkpoint_path=ckpt,
        )

        import torch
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
