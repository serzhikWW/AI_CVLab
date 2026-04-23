"""Удобный скрипт-диспатчер: запускает все эксперименты по очереди.

Повторяет структуру ТЗ, так что преподавателю/проверяющему достаточно одной
команды (``python run_all.py``), чтобы воспроизвести весь пайплайн.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


EXPERIMENTS: tuple[str, ...] = (
    "experiments/01_baseline.py",
    "experiments/02_improved_baseline.py",
    "experiments/03_custom_models.py",
    "experiments/04_custom_improved.py",
)


def parse_args() -> argparse.Namespace:
    """Аргументы командной строки. Неизвестные аргументы пробрасываются в дочерние скрипты."""
    p = argparse.ArgumentParser(description="Прогон всех экспериментов Лаб.1 подряд")
    p.add_argument("--data-root", default="data")
    p.add_argument("--skip", nargs="*", default=[], help="Имена файлов экспериментов, которые надо пропустить")
    return p.parse_known_args()[0]


def main() -> None:
    """Запускает каждый скрипт эксперимента отдельным процессом."""
    args = parse_args()
    root = Path(__file__).resolve().parent
    for script in EXPERIMENTS:
        if Path(script).name in args.skip:
            print(f"[пропуск] {script}")
            continue
        print(f"\n\n################ Запуск {script} ################")
        result = subprocess.run(
            [sys.executable, script, "--data-root", args.data_root],
            cwd=root,
        )
        if result.returncode != 0:
            raise SystemExit(f"Эксперимент {script} завершился с кодом {result.returncode}")


if __name__ == "__main__":
    main()
