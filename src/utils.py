from __future__ import annotations

import json
import os
import random
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Фиксирует все источники случайности, чтобы прогон был воспроизводимым.

    Параметры
    ---------
    seed : int
        Значение, которым инициализируются ``random``, ``numpy`` и ``torch``
        (как на CPU, так и на CUDA).
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device() -> torch.device:
    """Возвращает CUDA-устройство, если доступно, иначе CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def count_parameters(model: torch.nn.Module) -> int:
    """Возвращает количество обучаемых параметров модели.

    Параметры
    ---------
    model : torch.nn.Module
        Любая PyTorch-модель.
    """
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_json(payload: Any, path: str | Path) -> None:
    """Сохраняет ``payload`` в JSON-файл с отступами.

    Поддерживаются датаклассы (конвертируются через ``asdict``) и стандартные
    Python-типы.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if is_dataclass(payload):
        payload = asdict(payload)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, default=str)


def load_json(path: str | Path) -> Any:
    """Загружает JSON-файл с диска."""
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def ensure_dir(path: str | Path) -> Path:
    """Создаёт директорию (и все родительские) при отсутствии,
    возвращает её в виде ``Path``."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
