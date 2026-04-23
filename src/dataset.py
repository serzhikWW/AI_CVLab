"""PyTorch Dataset и логика сплита для датасета AI-vs-Real Images.

Исходный датасет организован так:

    data/
        Ai_generated_dataset/
            animals/<изображения>
            city/<изображения>
            food/<изображения>
            nature/<изображения>
            people/<изображения>
        real_dataset/
            animals/<изображения>
            city/<изображения>
            food/<изображения>
            nature/<изображения>
            people/<изображения>

Решается *бинарная* классификация: метка 0 == настоящее фото, метка 1 == AI-генерация.
Стратификация выполняется совместно по (метке, подкатегории), чтобы в каждом
сплите сохранялось одинаковое тематическое распределение.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

# Допустимые расширения изображений. Список намеренно короткий и явный.
IMAGE_EXTS: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

# Подкатегории датасета AI-vs-Real (одинаковы для AI и real частей).
SUBCATEGORIES: tuple[str, ...] = ("animals", "city", "food", "nature", "people")

CLASS_NAMES: tuple[str, str] = ("real", "ai")


@dataclass(frozen=True)
class Sample:
    """Одна запись датасета: путь, бинарная метка и тематическая подкатегория."""

    path: str
    label: int  # 0 == real, 1 == ai
    sub: str   # подкатегория; нужна только для стратификации / анализа


def _scan(folder: Path, label: int) -> list[Sample]:
    """Обходит ``folder`` и возвращает по одному :class:`Sample` на каждое
    валидное изображение."""
    samples: list[Sample] = []
    for sub in SUBCATEGORIES:
        sub_dir = folder / sub
        if not sub_dir.is_dir():
            continue
        for p in sorted(sub_dir.iterdir()):
            if p.suffix.lower() in IMAGE_EXTS:
                samples.append(Sample(path=str(p), label=label, sub=sub))
    return samples


def build_sample_index(data_root: str | Path) -> list[Sample]:
    """Перечисляет все изображения под ``data_root`` в виде плоского списка.

    Параметры
    ---------
    data_root : str | Path
        Путь до каталога ``data`` с двумя поддатасетами.
    """
    root = Path(data_root)
    ai_samples = _scan(root / "Ai_generated_dataset", label=1)
    real_samples = _scan(root / "real_dataset", label=0)
    samples = ai_samples + real_samples
    if not samples:
        raise RuntimeError(f"Под {root!s} не найдено ни одной картинки")
    return samples


def stratified_split(
    samples: Iterable[Sample],
    val_size: float = 0.15,
    test_size: float = 0.15,
    seed: int = 42,
) -> tuple[list[Sample], list[Sample], list[Sample]]:
    """Делит датасет на train/val/test воспроизводимо и со стратификацией.

    Ключ стратификации: ``(label, sub_category)`` — каждый сплит сохраняет
    исходное распределение AI/real и тем.

    Параметры
    ---------
    samples : итерируемое из Sample
    val_size, test_size : float
        Доли датасета, попадающие в валидацию и тест.
    seed : int
        Сид генератора случайных чисел.

    Возвращает
    ----------
    train, val, test : list[Sample]
    """
    rng = np.random.default_rng(seed)
    by_group: dict[tuple[int, str], list[Sample]] = {}
    for s in samples:
        by_group.setdefault((s.label, s.sub), []).append(s)

    train: list[Sample] = []
    val: list[Sample] = []
    test: list[Sample] = []
    for group, items in by_group.items():
        items = list(items)
        rng.shuffle(items)
        n = len(items)
        n_test = int(round(n * test_size))
        n_val = int(round(n * val_size))
        test.extend(items[:n_test])
        val.extend(items[n_test:n_test + n_val])
        train.extend(items[n_test + n_val:])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


class AIvsRealDataset(Dataset):
    """PyTorch :class:`Dataset`, оборачивающий список :class:`Sample`.

    Параметры
    ---------
    samples : list[Sample]
        Обычно один из сплитов, возвращаемых :func:`stratified_split`.
    transform : Callable, опционально
        Torchvision-трансформ, преобразующий :class:`PIL.Image.Image`
        в ``torch.Tensor``. Обязателен для обучения.
    """

    def __init__(self, samples: list[Sample], transform: Callable | None = None):
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        s = self.samples[idx]
        # ``convert("RGB")`` нормализует палитровые / ч-б картинки к 3 каналам.
        img = Image.open(s.path).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, s.label

    def class_counts(self) -> dict[int, int]:
        """Возвращает ``{метка: количество}`` по текущему сплиту."""
        counts: dict[int, int] = {0: 0, 1: 0}
        for s in self.samples:
            counts[s.label] = counts.get(s.label, 0) + 1
        return counts

    def sample_weights(self) -> list[float]:
        """Обратно-частотные веса на каждый объект (для ``WeightedRandomSampler``)."""
        counts = self.class_counts()
        total = sum(counts.values())
        class_w = {c: total / (2.0 * n) for c, n in counts.items() if n > 0}
        return [class_w[s.label] for s in self.samples]
