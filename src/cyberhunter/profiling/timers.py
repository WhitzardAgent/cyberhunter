"""StageTimer: context manager for timing named pipeline stages."""

import time
from collections import defaultdict
from typing import Any


class StageTimer:
    """Context manager for timing named stages with accumulation support.

    Usage:
        timer = StageTimer()
        with timer.stage("file_read"):
            ...  # read file
        with timer.stage("recall_filter"):
            ...  # filter docs
        print(timer.durations)  # {"file_read": 0.123, "recall_filter": 0.456}
    """

    def __init__(self) -> None:
        self.durations: dict[str, float] = defaultdict(float)
        self._active: str | None = None
        self._start: float = 0.0

    def stage(self, name: str) -> "StageTimer._StageContext":
        return self._StageContext(self, name)

    def add_duration(self, name: str, seconds: float) -> None:
        self.durations[name] += seconds

    def get_duration(self, name: str) -> float:
        return self.durations.get(name, 0.0)

    def total(self) -> float:
        return sum(self.durations.values())

    def to_dict(self) -> dict[str, float]:
        return dict(self.durations)

    class _StageContext:
        def __init__(self, timer: "StageTimer", name: str) -> None:
            self._timer = timer
            self._name = name

        def __enter__(self) -> "StageTimer._StageContext":
            self._timer._active = self._name
            self._timer._start = time.perf_counter()
            return self

        def __exit__(self, *args: Any) -> None:
            elapsed = time.perf_counter() - self._timer._start
            self._timer.durations[self._name] += elapsed
            self._timer._active = None
