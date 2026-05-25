#!/usr/bin/env python3
"""Launcher CLI compatible para la API/UI web del RAG NBA."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ragcore.api import app, main  # noqa: E402,F401


if __name__ == "__main__":
    raise SystemExit(main())
