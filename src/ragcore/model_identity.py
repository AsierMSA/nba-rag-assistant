"""Normalizacion de nombres de modelos compartida por varios backends."""

from __future__ import annotations

from .config import AUTO_EMBEDDING_MODEL_ALIASES, GOOGLE_EMBED_PREFIX, GOOGLE_EMBEDDING_MODELS


def is_auto_embedding_model(model: str) -> bool:
    return model.strip().lower() in AUTO_EMBEDDING_MODEL_ALIASES


def normalize_google_embedding_model(model: str) -> str:
    normalized = model.strip()
    if normalized.startswith(GOOGLE_EMBED_PREFIX):
        normalized = normalized.removeprefix(GOOGLE_EMBED_PREFIX)
    if normalized.startswith("models/"):
        normalized = normalized.removeprefix("models/")
    return normalized


def is_google_embedding_model(model: str) -> bool:
    candidate = model.strip()
    if not candidate or is_auto_embedding_model(candidate):
        return False
    if candidate.startswith(GOOGLE_EMBED_PREFIX) or candidate.startswith("models/"):
        return True
    normalized = normalize_google_embedding_model(candidate)
    return normalized in GOOGLE_EMBEDDING_MODELS


def normalize_model_identity(model: str) -> str:
    normalized = model.strip()
    if is_auto_embedding_model(normalized):
        return normalized.lower()
    if is_google_embedding_model(normalized):
        return f"{GOOGLE_EMBED_PREFIX}{normalize_google_embedding_model(normalized)}"
    return normalized.removesuffix(":latest")
