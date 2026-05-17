"""Modelos compartidos para las herramientas NBA."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

MAX_ROWS_FOR_PROMPT = 8


@dataclass
class NbaApiResult:
    kind: str
    title: str
    summary: str
    rows: list[dict[str, Any]]
    fields: list[str]
    source: str = "NBA Stats API"
    error: str | None = None
    cache_hit: bool = False
