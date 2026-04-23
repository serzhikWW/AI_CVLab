"""Эксперимент 2: улучшенный бейзлайн.

Проверяемые гипотезы (по одной на каждый чекбокс задания):

**H1. Аугментации данных улучшат обобщаемость.**
    Датасет маленький (~1000 изображений). Добавляем
    ``RandomResizedCrop`` / ``RandomHorizontalFlip`` / ``RandomRotation`` /
    ``ColorJitter`` / ``RandomErasing`` — ожидаем, что модели станут менее
    чувствительны к фону и композиции, а качество на тесте подрастёт.

**H2. Балансировка классов через `WeightedRandomSampler` повысит recall
    на положительном классе (`ai`).**
    Соотношение ai:real ~1:3 — без балансировки модель склонна предсказывать
    мажоритарный класс. `WeightedRandomSampler` заставляет каждый мини-батч
    содержать примерно равное число AI и real, что должно поднять recall и F1.

**H3. Cosine LR-scheduling улучшит сходимость по сравнению с постоянным LR.**
    При ограниченном количестве эпох плавное снижение LR помогает попасть
    в более плоский минимум и улучшает качество на последних эпохах.

**H4. Разные LR для бэкбоны и головы («discriminative fine-tuning»)
    ускорят сходимость и повысят финальное качество.**
    Бэкбон уже знает полезные визуальные признаки из ImageNet, и его надо
    править аккуратно (малый LR). Голова инициализирована случайно и требует
    большего LR. Ожидаем, что обе метрики и recall, и F1 улучшатся.

Скрипт прогоняет каждую модель в обоих режимах («baseline» и «improved»),
чтобы результаты можно было сравнить напрямую.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from src.augmentations import (
    baseline_eval_transforms,
    baseline_train_transforms,
    improved_train_transforms,
)
from src.data_loaders import build_datasets, build_loaders
from src.models_torchvision import build_model
from src.train import TrainConfig, evaluate, train_classifier
from src.utils import ensure_dir, get_device, save_json, set_seed


MODELS: tuple[str, ...] = ("resnet18", "vit_b16")


def parse_args() -> argparse.Namespace:
    """Аргументы командной строки для эксперимента с улучшенным бейзлайном."""
    p = argparse.ArgumentParser(description="Улучшенный бейзлайн (задание 3)")
    p.add_argument("--data-root", default="data")
    p.add_argument("--results-dir", default="results/02_improved_baseline")
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--lr-backbone", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    return p.parse_args()


def _split_param_groups(model: torch.nn.Module, lr_head: float, lr_backbone: float) -> list[dict]:
    """Возвращает param-группы оптимизатора: свой LR у головы и у бэкбоны.

    Используются именные соглашения torchvision-моделей: ``fc`` у ResNet,
    ``heads`` у ViT.
    """
    head_names = ("fc.", "heads.")
    head_params: list[torch.nn.Parameter] = []
    backbone_params: list[torch.nn.Parameter] = []
    for name, p in model.named_parameters():
        if any(name.startswith(h) for h in head_names):
            head_params.append(p)
        else:
            backbone_params.append(p)
    return [
        {"params": backbone_params, "lr": lr_backbone},
        {"params": head_params, "lr": lr_head},
    ]


def run_regime(
    model_name: str,
    regime: str,
    args: argparse.Namespace,
    device: torch.device,
) -> dict:
    """Обучает одну модель в указанном режиме ('baseline' или 'improved').

    Возвращает dict, готовый к JSON-сериализации.
    """
    train_tf = (
        improved_train_transforms(args.image_size)
        if regime == "improved"
        else baseline_train_transforms(args.image_size)
    )
    eval_tf = baseline_eval_transforms(args.image_size)
    train_ds, val_ds, test_ds, _ = build_datasets(args.data_root, train_tf, eval_tf, seed=args.seed)

    use_weighted = regime == "improved"  # H2: сбалансированный сэмплер
    train_loader, val_loader, test_loader = build_loaders(
        train_ds, val_ds, test_ds,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        use_weighted_sampler=use_weighted,
    )

    model = build_model(model_name, num_classes=2, pretrained=True)

    if regime == "improved":
        param_groups = _split_param_groups(model, args.lr_head, args.lr_backbone)
        cfg = TrainConfig(
            epochs=args.epochs,
            lr=args.lr_head,            # перекрывается LR из param-групп
            use_scheduler=True,
            early_stop_patience=5,
        )
    else:
        param_groups = None
        cfg = TrainConfig(
            epochs=args.epochs,
            lr=args.lr_backbone,
            use_scheduler=False,
            early_stop_patience=5,
        )

    ckpt = ensure_dir(args.results_dir) / f"{model_name}_{regime}.pt"
    history, best_val = train_classifier(
        model, train_loader, val_loader, device, cfg,
        param_groups=param_groups,
        checkpoint_path=ckpt,
    )
    model.load_state_dict(torch.load(ckpt, map_location=device))
    test_report = evaluate(model, test_loader, device)

    return {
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


def main() -> None:
    """Точка входа: прогоняет оба режима для каждой модели и считает дельты."""
    args = parse_args()
    set_seed(args.seed)
    device = get_device()
    print(f"Используется устройство: {device}")

    results_dir = ensure_dir(args.results_dir)
    summary: dict[str, dict] = {}

    for model_name in args.models:
        summary[model_name] = {}
        for regime in ("baseline", "improved"):
            print(f"\n========== {model_name} / {regime} ==========")
            summary[model_name][regime] = run_regime(model_name, regime, args, device)

        base = summary[model_name]["baseline"]["test"]
        impr = summary[model_name]["improved"]["test"]
        delta = {k: round(impr[k] - base[k], 4) for k in base}
        summary[model_name]["delta_test"] = delta
        print(f"\nΔ тестовых метрик ({model_name}, improved − baseline): {delta}")

    save_json(summary, results_dir / "summary.json")
    print(f"\nСводка записана в {results_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
