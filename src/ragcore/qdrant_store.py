"""Operaciones sobre Qdrant para almacenar y consultar chunks."""

from __future__ import annotations

import hashlib
from functools import lru_cache
from urllib.request import Request, urlopen

from .config import QDRANT_COLLECTION, QDRANT_URL
from .model_identity import normalize_model_identity
from .models import ChunkRecord, RagError
from .sources import source_kind_for_file


def qdrant_is_available(timeout: float = 0.6) -> bool:
    try:
        request = Request(f"{QDRANT_URL}/healthz", method="GET")
        with urlopen(request, timeout=timeout) as response:
            return response.status == 200
    except Exception:
        return False


def _require_qdrant() -> tuple[object, object, object]:
    try:
        from qdrant_client import QdrantClient  # type: ignore
        from qdrant_client.http import models as qmodels  # type: ignore
        from qdrant_client.http.exceptions import UnexpectedResponse  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise RagError(
            "Falta la dependencia qdrant-client. Instala con: pip install -r requirements.txt"
        ) from exc
    return QdrantClient, qmodels, UnexpectedResponse


@lru_cache(maxsize=2)
def qdrant_client() -> object:
    QdrantClient, _, _ = _require_qdrant()
    return QdrantClient(url=QDRANT_URL, prefer_grpc=False, timeout=8.0)


def qdrant_ensure_collection(
    vector_size: int,
    collection: str = QDRANT_COLLECTION,
) -> None:
    _, qmodels, _ = _require_qdrant()
    client = qdrant_client()
    try:
        info = client.get_collection(collection)  # type: ignore[attr-defined]
    except Exception:
        client.create_collection(  # type: ignore[attr-defined]
            collection_name=collection,
            vectors_config=qmodels.VectorParams(
                size=int(vector_size),
                distance=qmodels.Distance.COSINE,
            ),
        )
    else:
        vectors = getattr(info.config.params, "vectors", None)
        existing_size = None
        if hasattr(vectors, "size"):
            existing_size = vectors.size
        if existing_size is not None and int(existing_size) != int(vector_size):
            raise RagError(
                "La colección de Qdrant existe pero el tamaño del vector no coincide "
                f"({existing_size} vs {vector_size}). Crea otra colección o borra la actual."
            )
    qdrant_ensure_payload_indexes(collection=collection)


def qdrant_ensure_payload_indexes(collection: str = QDRANT_COLLECTION) -> None:
    _, qmodels, _ = _require_qdrant()
    client = qdrant_client()
    for field_name in ("source_kind", "source_file", "embedding_model"):
        try:
            client.create_payload_index(  # type: ignore[attr-defined]
                collection_name=collection,
                field_name=field_name,
                field_schema=qmodels.PayloadSchemaType.KEYWORD,
                wait=True,
            )
        except Exception:
            continue


def qdrant_clear_collection(collection: str = QDRANT_COLLECTION) -> None:
    client = qdrant_client()
    try:
        client.delete_collection(collection)  # type: ignore[attr-defined]
    except Exception:
        return


def qdrant_delete_sources(
    source_files: list[str],
    collection: str = QDRANT_COLLECTION,
) -> None:
    if not source_files:
        return
    _, qmodels, _ = _require_qdrant()
    client = qdrant_client()
    should = [
        qmodels.FieldCondition(
            key="source_file",
            match=qmodels.MatchValue(value=source_file),
        )
        for source_file in source_files
    ]
    client.delete(  # type: ignore[attr-defined]
        collection_name=collection,
        points_selector=qmodels.Filter(should=should),
    )


def stable_chunk_id(source_file: str, chunk_index: int, page_start: int, page_end: int) -> int:
    raw = f"{source_file}|{chunk_index}|{page_start}|{page_end}"
    digest = hashlib.blake2b(raw.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, byteorder="big", signed=False)
    return int(value % (2**63 - 1))


def qdrant_upsert_chunks(
    chunks: list[ChunkRecord],
    embedding_model: str,
    index_version: int,
    chunk_size: int,
    chunk_overlap: int,
    collection: str = QDRANT_COLLECTION,
    batch_size: int = 128,
) -> None:
    if not chunks:
        return
    _, qmodels, _ = _require_qdrant()
    client = qdrant_client()
    vector_size = len(chunks[0].embedding)
    qdrant_ensure_collection(vector_size=vector_size, collection=collection)
    embedding_id = normalize_model_identity(embedding_model)

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        points = []
        for chunk in batch:
            payload = {
                "source_file": chunk.source_file,
                "source_kind": source_kind_for_file(chunk.source_file),
                "page_start": chunk.page_start,
                "page_end": chunk.page_end,
                "chunk_index": chunk.chunk_index,
                "content": chunk.content,
                "embedding_model": embedding_id,
                "index_version": int(index_version),
                "chunk_size": int(chunk_size),
                "chunk_overlap": int(chunk_overlap),
            }
            points.append(
                qmodels.PointStruct(
                    id=stable_chunk_id(
                        chunk.source_file,
                        chunk.chunk_index,
                        chunk.page_start,
                        chunk.page_end,
                    ),
                    vector=chunk.embedding,
                    payload=payload,
                )
            )
        client.upsert(collection_name=collection, points=points)  # type: ignore[attr-defined]


def qdrant_count(
    collection: str = QDRANT_COLLECTION,
    embedding_model: str | None = None,
) -> int:
    _, qmodels, _ = _require_qdrant()
    client = qdrant_client()
    filt = None
    if embedding_model:
        filt = qmodels.Filter(
            must=[
                qmodels.FieldCondition(
                    key="embedding_model",
                    match=qmodels.MatchValue(value=normalize_model_identity(embedding_model)),
                )
            ]
        )
    result = client.count(  # type: ignore[attr-defined]
        collection_name=collection, count_filter=filt, exact=False
    )
    return int(getattr(result, "count", 0) or 0)


def qdrant_source_stats(
    collection: str = QDRANT_COLLECTION,
    embedding_model: str | None = None,
    page_size: int = 256,
) -> list[dict]:
    _, qmodels, _ = _require_qdrant()
    client = qdrant_client()
    filt = None
    if embedding_model:
        filt = qmodels.Filter(
            must=[
                qmodels.FieldCondition(
                    key="embedding_model",
                    match=qmodels.MatchValue(value=normalize_model_identity(embedding_model)),
                )
            ]
        )

    counts: dict[str, dict] = {}
    next_offset = None
    while True:
        points, next_offset = client.scroll(  # type: ignore[attr-defined]
            collection_name=collection,
            scroll_filter=filt,
            limit=page_size,
            offset=next_offset,
            with_payload=True,
            with_vectors=False,
        )
        for point in points or []:
            payload = getattr(point, "payload", {}) or {}
            source_file = str(payload.get("source_file") or "").strip()
            if not source_file:
                continue
            entry = counts.setdefault(
                source_file,
                {
                    "source_file": source_file,
                    "source_kind": str(payload.get("source_kind") or source_kind_for_file(source_file)),
                    "embedding_model": str(payload.get("embedding_model") or ""),
                    "chunks": 0,
                },
            )
            entry["chunks"] += 1
            if not entry["embedding_model"] and payload.get("embedding_model"):
                entry["embedding_model"] = str(payload.get("embedding_model"))
        if next_offset is None:
            break

    return sorted(counts.values(), key=lambda item: item["source_file"])


def qdrant_search_candidates(
    question_embedding: list[float],
    limit: int,
    source_preference: str | None,
    embedding_model: str,
    collection: str = QDRANT_COLLECTION,
) -> list[ChunkRecord]:
    _, qmodels, _ = _require_qdrant()
    client = qdrant_client()
    must = [
        qmodels.FieldCondition(
            key="embedding_model",
            match=qmodels.MatchValue(value=normalize_model_identity(embedding_model)),
        )
    ]
    if source_preference in {"rules", "cba", "user"}:
        must.append(
            qmodels.FieldCondition(
                key="source_kind",
                match=qmodels.MatchValue(value=source_preference),
            )
        )
    filt = qmodels.Filter(must=must)
    response = client.query_points(  # type: ignore[attr-defined]
        collection_name=collection,
        query=question_embedding,
        limit=int(limit),
        query_filter=filt,
        with_payload=True,
        with_vectors=False,
    )
    hits = getattr(response, "points", response)
    results: list[ChunkRecord] = []
    for hit in hits or []:
        payload = getattr(hit, "payload", {}) or {}
        results.append(
            ChunkRecord(
                source_file=str(payload.get("source_file") or ""),
                page_start=int(payload.get("page_start") or 1),
                page_end=int(payload.get("page_end") or 1),
                chunk_index=int(payload.get("chunk_index") or 0),
                content=str(payload.get("content") or ""),
                embedding=[],
                score=float(getattr(hit, "score", 0.0) or 0.0),
            )
        )
    return [item for item in results if item.source_file and item.content]
