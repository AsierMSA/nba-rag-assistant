"""Arranque local de Qdrant compartido por CLI y web."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

from .config import PROJECT_ROOT, QDRANT_URL

QDRANT_BIN = PROJECT_ROOT / "tools" / "qdrant" / "bin" / "qdrant"
QDRANT_STORAGE = PROJECT_ROOT / "data" / "qdrant"
QDRANT_LOG = PROJECT_ROOT / "data" / "qdrant-web.log"


class ManagedQdrant:
    def __init__(self, qdrant_is_available) -> None:
        self.process: subprocess.Popen | None = None
        self.log_file = None
        self._qdrant_is_available = qdrant_is_available

    @property
    def started_here(self) -> bool:
        return self.process is not None

    def start(self) -> bool:
        if self._qdrant_is_available(timeout=0.2):
            return True
        if not self.should_autostart():
            return False

        QDRANT_STORAGE.mkdir(parents=True, exist_ok=True)
        QDRANT_LOG.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env.setdefault("QDRANT__STORAGE__STORAGE_PATH", str(QDRANT_STORAGE))
        self.log_file = QDRANT_LOG.open("ab")
        self.process = subprocess.Popen(
            [str(QDRANT_BIN), "--disable-telemetry"],
            cwd=PROJECT_ROOT,
            env=env,
            stdout=self.log_file,
            stderr=subprocess.STDOUT,
        )
        for _ in range(40):
            if self._qdrant_is_available(timeout=0.25):
                return True
            if self.process.poll() is not None:
                break
            time.sleep(0.25)
        return False

    def should_autostart(self) -> bool:
        if not QDRANT_BIN.exists():
            return False
        normalized_url = QDRANT_URL.rstrip("/")
        return normalized_url in {
            "http://127.0.0.1:6333",
            "http://localhost:6333",
        }

    def stop(self) -> None:
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        if self.log_file:
            self.log_file.close()
