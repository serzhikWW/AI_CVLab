"""Пайплайны torchvision-трансформов для бейзлайна и улучшенного бейзлайна.

Улучшенный пайплайн реализует гипотезы из пункта 3 ТЗ:
* колор-джиттер (AI-изображения часто имеют характерную палитру цветов),
* случайное горизонтальное отражение (метка не меняется),
* случайный небольшой поворот (метка не меняется),
* random resized crop (устойчивость к масштабу/положению объекта),
* random erasing (регуляризация, имитация перекрытия объекта).
"""

from __future__ import annotations

from torchvision import transforms

# Статистики ImageNet — подходят, так как мы используем предобученные на нём бэкбоны.
IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def baseline_train_transforms(image_size: int = 224) -> transforms.Compose:
    """Минимальные трансформы для бейзлайна (эксперимент 1)."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def baseline_eval_transforms(image_size: int = 224) -> transforms.Compose:
    """Детерминированный пайплайн для валидации и теста."""
    return transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ]
    )


def improved_train_transforms(image_size: int = 224) -> transforms.Compose:
    """Усиленный пайплайн аугментаций для улучшенного бейзлайна (задание 3)."""
    return transforms.Compose(
        [
            transforms.Resize((image_size + 32, image_size + 32)),
            transforms.RandomResizedCrop(image_size, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.05),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
            transforms.RandomErasing(p=0.25, scale=(0.02, 0.2)),
        ]
    )
