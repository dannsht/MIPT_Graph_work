"""Автоматическое сохранение результатов каждого эксперимента.

Создаёт папку experiments/YYYY-MM-DD_HHMMSS_<command>/ с:
- params.json   — параметры запуска
- output.txt    — полный консольный вывод
- results.json  — структурированные результаты
- *.png         — графики (копируются, если были созданы)
"""
from __future__ import annotations

import io
import json
import os
import shutil
import sys
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path


EXPERIMENTS_DIR = Path(__file__).parent / "experiments"


class ExperimentSaver:
    """Контекстный менеджер: перехватывает stdout и сохраняет всё в папку."""

    def __init__(self, command: str, args_dict: dict, enabled: bool = True):
        self.command = command
        self.args_dict = args_dict
        self.enabled = enabled
        self.results: dict = {}
        self.plot_files: list[str] = []
        self._exp_dir: Path | None = None
        self._stdout_capture: io.StringIO | None = None
        self._original_stdout = None

    @property
    def experiment_dir(self) -> Path | None:
        return self._exp_dir

    def __enter__(self):
        if not self.enabled:
            return self

        timestamp = datetime.now().strftime("%Y-%m-%d_%H%M%S")
        self._exp_dir = EXPERIMENTS_DIR / f"{timestamp}_{self.command}"
        self._exp_dir.mkdir(parents=True, exist_ok=True)

        # Сохраняем параметры
        params = {k: v for k, v in self.args_dict.items() if not k.startswith("_")}
        (self._exp_dir / "params.json").write_text(
            json.dumps(params, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )

        # Перехватываем stdout (tee — дублируем в консоль и файл)
        self._original_stdout = sys.stdout
        self._stdout_capture = io.StringIO()
        sys.stdout = _TeeWriter(self._original_stdout, self._stdout_capture)

        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if not self.enabled:
            return

        # Восстанавливаем stdout
        sys.stdout = self._original_stdout
        captured = self._stdout_capture.getvalue()

        # Сохраняем вывод
        (self._exp_dir / "output.txt").write_text(captured, encoding="utf-8")

        # Сохраняем структурированные результаты
        if self.results:
            serializable = _make_serializable(self.results)
            (self._exp_dir / "results.json").write_text(
                json.dumps(serializable, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )

        # Копируем графики
        for plot_path in self.plot_files:
            if os.path.isfile(plot_path):
                shutil.copy2(plot_path, self._exp_dir)

        print(f"\n[Эксперимент сохранён: {self._exp_dir}]")

    def add_result(self, key: str, value):
        """Добавить результат в results.json."""
        self.results[key] = value

    def track_plot(self, path: str):
        """Запомнить путь к графику для копирования."""
        if path:
            self.plot_files.append(path)


class _TeeWriter:
    """Дублирует запись в два потока (консоль + буфер)."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for s in self.streams:
            s.write(text)

    def flush(self):
        for s in self.streams:
            s.flush()

    # Поддержка атрибутов реального stdout (encoding и т.п.)
    def __getattr__(self, name):
        return getattr(self.streams[0], name)


def _make_serializable(obj):
    """Рекурсивно приводит объект к JSON-сериализуемому виду."""
    if is_dataclass(obj) and not isinstance(obj, type):
        return _make_serializable(asdict(obj))
    if isinstance(obj, dict):
        return {k: _make_serializable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_make_serializable(x) for x in obj]
    if isinstance(obj, float):
        if obj != obj:  # NaN
            return None
        if obj == float("inf"):
            return "inf"
        if obj == float("-inf"):
            return "-inf"
        return obj
    if isinstance(obj, (int, str, bool, type(None))):
        return obj
    return str(obj)
