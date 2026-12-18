"""Per-stage wall-clock timing for the RAG pipelines."""
import logging
import time
from contextlib import contextmanager

logger = logging.getLogger(__name__)


class StageTimer:
    def __init__(self) -> None:
        self.seconds: dict[str, float] = {}
        self._last = time.perf_counter()

    def mark(self, name: str) -> None:
        """Record the time since the previous mark (or creation); for linear code."""
        now = time.perf_counter()
        self.seconds[name] = round(now - self._last, 3)
        self._last = now
        logger.info(f"stage={name} seconds={self.seconds[name]}")

    @contextmanager
    def stage(self, name: str):
        start = time.perf_counter()
        try:
            yield
        finally:
            self.seconds[name] = round(time.perf_counter() - start, 3)
            logger.info(f"stage={name} seconds={self.seconds[name]}")
