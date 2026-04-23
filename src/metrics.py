"""Метрики качества для задачи бинарной классификации AI-vs-Real.

Почему именно эти метрики?
--------------------------
* **Accuracy** — стандартная sanity-метрика, понятна бизнесу.
* **Precision / Recall / F1** по положительному классу (``ai`` == 1) —
  датасет несбалансирован (~1:3 ai:real), одной accuracy недостаточно.
* **ROC-AUC** — не зависит от выбора порога, показывает качество ранжирования
  даже у моделей с разной калибровкой.
* **Confusion matrix** — оставлена для разбора ошибок в отчёте.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass
class ClassificationReport:
    """Контейнер с набором метрик, посчитанных по паре (y_true, y_pred)."""

    accuracy: float
    precision: float
    recall: float
    f1: float
    roc_auc: float
    confusion: list[list[int]] = field(default_factory=list)

    def as_row(self) -> dict[str, float]:
        """Плоское dict-представление, удобное для печати / экспорта в CSV."""
        return {
            "accuracy": round(self.accuracy, 4),
            "precision": round(self.precision, 4),
            "recall": round(self.recall, 4),
            "f1": round(self.f1, 4),
            "roc_auc": round(self.roc_auc, 4),
        }


def compute_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    y_score: Sequence[float] | None = None,
) -> ClassificationReport:
    """Считает полный набор метрик для бинарного классификатора.

    Параметры
    ---------
    y_true : последовательность int
        Истинные метки (0/1).
    y_pred : последовательность int
        Жёсткие предсказания (0/1) — обычно ``argmax`` или порогование скоров.
    y_score : последовательность float, опционально
        Вероятность / логит для положительного класса. Нужна для ROC-AUC;
        при отсутствии AUC возвращает ``NaN``.

    Возвращает
    ----------
    ClassificationReport
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    try:
        auc = roc_auc_score(y_true, y_score) if y_score is not None else float("nan")
    except ValueError:
        # Бросается, если в y_true остался только один класс.
        auc = float("nan")
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist()

    return ClassificationReport(
        accuracy=acc,
        precision=prec,
        recall=rec,
        f1=f1,
        roc_auc=auc,
        confusion=cm,
    )


def pretty_print(report: ClassificationReport, title: str = "") -> None:
    """Печатает отчёт по метрикам в человекочитаемом табличном виде."""
    if title:
        print(f"\n=== {title} ===")
    for k, v in report.as_row().items():
        print(f"  {k:<10s}: {v:.4f}")
    print(f"  confusion  : {report.confusion}")
