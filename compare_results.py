"""Агрегирует ``results/*/summary.json`` в одну сравнительную таблицу.

На выходе:
* ``results/comparison.csv`` — по строке на каждую пару (эксперимент, модель)
  с тестовыми метриками;
* человекочитаемая версия печатается в stdout.

Запускать после ``run_all.py``, когда всё уже прогнано и в ``results/`` лежат
файлы summary.json.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path


RESULTS_ROOT = Path(__file__).resolve().parent / "results"
OUTPUT_CSV = RESULTS_ROOT / "comparison.csv"

METRIC_KEYS: tuple[str, ...] = ("accuracy", "precision", "recall", "f1", "roc_auc")


def _iter_reports():
    """Итератор троек ``(директория_эксперимента, имя_модели, dict_метрик)``."""
    for exp_dir in sorted(RESULTS_ROOT.iterdir()):
        summary_path = exp_dir / "summary.json"
        if not summary_path.exists():
            continue
        with summary_path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        for model_name, payload in data.items():
            # Эксперимент 2 хранит результаты с вложенностью по режимам.
            if isinstance(payload, dict) and "baseline" in payload and "improved" in payload:
                for regime in ("baseline", "improved"):
                    yield exp_dir.name, f"{model_name}/{regime}", payload[regime]["test"]
            elif isinstance(payload, dict) and "test" in payload:
                yield exp_dir.name, model_name, payload["test"]


def main() -> None:
    """Собирает итоговый CSV и печатает его в stdout."""
    rows: list[dict[str, object]] = []
    for exp, model, metrics in _iter_reports():
        row = {"experiment": exp, "model": model}
        row.update({k: metrics.get(k, "") for k in METRIC_KEYS})
        rows.append(row)

    if not rows:
        print("В results/ не найдено ни одного summary.json. Сначала запусти эксперименты.")
        return

    fieldnames = ["experiment", "model", *METRIC_KEYS]
    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # Человекочитаемый вывод.
    header = " | ".join(f"{k:<18s}" for k in fieldnames)
    print(header)
    print("-" * len(header))
    for r in rows:
        print(" | ".join(f"{str(r[k]):<18s}" for k in fieldnames))
    print(f"\nСохранено в {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
