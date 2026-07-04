"""Clasificacion ligera de documentos fuente."""

from __future__ import annotations


def source_kind_for_file(source_file: str) -> str:
    lowered = source_file.lower()
    if lowered.startswith("user/") or lowered.startswith("uploads/"):
        return "user"
    if "cba" in lowered:
        return "cba"
    if "playing-rules" in lowered or "rules" in lowered:
        return "rules"
    return "other"
