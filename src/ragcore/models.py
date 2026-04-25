"""Tipos de dominio compartidos por ingesta, recuperacion y generacion."""

from __future__ import annotations

from dataclasses import dataclass

from .config import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, DEFAULT_LOCAL_EMBED_MODEL


class RagError(RuntimeError):
    """Error funcional del pipeline RAG."""


@dataclass
class ChunkRecord:
    source_file: str
    page_start: int
    page_end: int
    chunk_index: int
    content: str
    embedding: list[float]
    score: float = 0.0


@dataclass
class DocumentState:
    source_file: str
    file_size: int
    modified_time: int
    index_version: int
    embedding_model: str = DEFAULT_LOCAL_EMBED_MODEL
    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP


@dataclass
class RetrievalResult:
    source_preference: str | None
    retrieval_question: str
    contexts: list[ChunkRecord]
    total_chunks: int


@dataclass
class ChunkUnit:
    page_start: int
    page_end: int
    context: tuple[str, ...]
    content: str
