"""FIFO queue and fixed-size sliding window for sensor increments."""
from __future__ import annotations

from collections import deque
from typing import Any


class SensorStreamBuffer:
    def __init__(self, window_size: int = 5):
        if window_size < 1:
            raise ValueError("window_size must be positive")
        self.queue: deque[dict[str, float]] = deque()
        self.window: deque[dict[str, float]] = deque(maxlen=window_size)
        self.processed: list[dict[str, float]] = []

    def add(self, sample: dict[str, float]) -> None:
        self.queue.append(sample)
        self.window.append(sample)

    def pop_fifo(self) -> dict[str, float]:
        if not self.queue:
            raise IndexError("sensor queue is empty")
        sample = self.queue.popleft()
        self.processed.append(sample)
        return sample

    def __len__(self) -> int:
        return len(self.queue)

    def latest(self) -> list[dict[str, float]]:
        return list(self.window)
