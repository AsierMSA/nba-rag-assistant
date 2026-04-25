#!/usr/bin/env python3
"""Indexa los PDFs de docs/ en SQLite con embeddings locales o Gemini."""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rag_core import (  # noqa: E402
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_EMBED_MODEL,
    DEFAULT_INGEST_BATCH_SIZE,
    DEFAULT_VECTOR_BACKEND,
    DB_PATH,
    DOCS_DIR,
    INDEX_VERSION,
    QDRANT_COLLECTION,
    QDRANT_URL,
    ChunkRecord,
    DocumentState,
    RagError,
    chunk_pages,
    clear_chunks,
    delete_documents_not_in,
    embed_texts,
    fetch_document_states,
    init_db,
    is_google_embedding_model,
    normalize_model_identity,
    pdf_to_pages,
    qdrant_clear_collection,
    qdrant_delete_sources,
    qdrant_is_available,
    qdrant_upsert_chunks,
    replace_document_chunks,
    resolve_embedding_model,
    resolve_vector_backend,
    upsert_document_state,
)

DEFAULT_GOOGLE_BATCH_SIZE = 20
DEFAULT_GOOGLE_REQUEST_DELAY = 1.0
DEFAULT_LOCAL_BATCH_SIZE = 64


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("debe ser un entero positivo")
    return parsed


def non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("debe ser cero o un entero positivo")
    return parsed


def non_negative_float(value: str) -> float:
    parsed = float(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("debe ser cero o un numero positivo")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Indexa incrementalmente los PDFs de docs/ (SQLite o Qdrant)."
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Recalcula embeddings aunque los PDFs y la configuracion no hayan cambiado.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Muestra que documentos se reindexarian sin llamar a Ollama ni modificar SQLite.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Borra el indice completo antes de indexar.",
    )
    parser.add_argument(
        "--vector-backend",
        choices=["auto", "sqlite", "qdrant"],
        default=DEFAULT_VECTOR_BACKEND,
        help=(
            "Backend del índice vectorial. "
            f"Por defecto: {DEFAULT_VECTOR_BACKEND}. "
            "auto usa Qdrant si está definido QDRANT_URL o el servicio esta vivo; si no, SQLite."
        ),
    )
    parser.add_argument(
        "--embedding-model",
        default=DEFAULT_EMBED_MODEL,
        help=(
            "Modelo de embeddings. "
            f"Por defecto: {DEFAULT_EMBED_MODEL} (auto Gemini free-tier con fallback local)."
        ),
    )
    parser.add_argument(
        "--chunk-size",
        type=positive_int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Caracteres aproximados por chunk. Por defecto: {DEFAULT_CHUNK_SIZE}",
    )
    parser.add_argument(
        "--overlap",
        type=non_negative_int,
        default=DEFAULT_CHUNK_OVERLAP,
        help=f"Solapamiento entre chunks. Por defecto: {DEFAULT_CHUNK_OVERLAP}",
    )
    parser.add_argument(
        "--batch-size",
        type=positive_int,
        default=None,
        help=(
            "Numero de chunks por peticion de embeddings. "
            f"Por defecto: {DEFAULT_GOOGLE_BATCH_SIZE} con Google y "
            f"{DEFAULT_LOCAL_BATCH_SIZE} con Ollama."
        ),
    )
    parser.add_argument(
        "--no-embedding-cache",
        action="store_true",
        help=(
            "Desactiva la cache local de embeddings por hash. Por defecto se reutiliza "
            "para acelerar reintentos y reindexaciones repetidas."
        ),
    )
    parser.add_argument(
        "--request-delay",
        type=non_negative_float,
        default=None,
        help=(
            "Segundos de pausa entre lotes de embeddings. "
            "Por defecto: 2.0 con Google y 0.0 con Ollama."
        ),
    )
    parser.add_argument(
        "--retry-delay",
        type=non_negative_float,
        default=30.0,
        help="Segundos de espera tras un error temporal de cuota. Por defecto: 30.0",
    )
    parser.add_argument(
        "--max-retries",
        type=non_negative_int,
        default=3,
        help="Reintentos por lote tras error de embeddings. Por defecto: 3",
    )
    args = parser.parse_args()
    if args.overlap >= args.chunk_size:
        parser.error("--overlap debe ser menor que --chunk-size")
    if args.reset and args.dry_run:
        parser.error(
            "--reset no se combina con --dry-run porque dry-run no modifica SQLite"
        )
    return args


def effective_request_delay(args: argparse.Namespace) -> float:
    if args.request_delay is not None:
        return args.request_delay
    if is_google_embedding_model(args.embedding_model):
        return DEFAULT_GOOGLE_REQUEST_DELAY
    return 0.0


def effective_batch_size(args: argparse.Namespace) -> int:
    if args.batch_size is not None:
        return args.batch_size
    if is_google_embedding_model(args.embedding_model):
        return DEFAULT_GOOGLE_BATCH_SIZE
    return DEFAULT_LOCAL_BATCH_SIZE


def init_embedding_cache(db_path: Path = DB_PATH) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS embedding_cache (
                cache_key TEXT PRIMARY KEY,
                embedding_model TEXT NOT NULL,
                task_type TEXT NOT NULL,
                title TEXT NOT NULL,
                content_hash TEXT NOT NULL,
                embedding TEXT NOT NULL,
                created_at INTEGER NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_embedding_cache_model
            ON embedding_cache(embedding_model, task_type)
            """
        )


def embedding_cache_key(
    embedding_model: str,
    task_type: str,
    title: str | None,
    text: str,
) -> str:
    content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
    parts = [
        normalize_model_identity(embedding_model),
        task_type,
        title or "",
        content_hash,
    ]
    return hashlib.sha256("\0".join(parts).encode("utf-8")).hexdigest()


def fetch_cached_embeddings(
    cache_keys: list[str],
    db_path: Path = DB_PATH,
) -> dict[str, list[float]]:
    if not cache_keys or not db_path.exists():
        return {}
    cached: dict[str, list[float]] = {}
    with sqlite3.connect(db_path) as conn:
        for start in range(0, len(cache_keys), 500):
            batch = cache_keys[start: start + 500]
            placeholders = ",".join("?" for _ in batch)
            rows = conn.execute(
                f"""
                SELECT cache_key, embedding
                FROM embedding_cache
                WHERE cache_key IN ({placeholders})
                """,
                batch,
            ).fetchall()
            for cache_key, embedding_json in rows:
                cached[cache_key] = json.loads(embedding_json)
    return cached


def store_cached_embeddings(
    rows: list[tuple[str, str, str, str, str, list[float]]],
    db_path: Path = DB_PATH,
) -> None:
    if not rows:
        return
    timestamp = int(time.time())
    with sqlite3.connect(db_path) as conn:
        conn.executemany(
            """
            INSERT OR REPLACE INTO embedding_cache (
                cache_key,
                embedding_model,
                task_type,
                title,
                content_hash,
                embedding,
                created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    cache_key,
                    embedding_model,
                    task_type,
                    title,
                    content_hash,
                    json.dumps(embedding),
                    timestamp,
                )
                for (
                    cache_key,
                    embedding_model,
                    task_type,
                    title,
                    content_hash,
                    embedding,
                ) in rows
            ],
        )


def embed_batch_with_retries(
    texts: list[str],
    args: argparse.Namespace,
    titles: list[str | None] | None = None,
) -> tuple[list[list[float]], int, int]:
    task_type = "RETRIEVAL_DOCUMENT"
    titles = titles or [None] * len(texts)
    if not args.no_embedding_cache:
        cache_keys = [
            embedding_cache_key(args.embedding_model, task_type, title, text)
            for text, title in zip(texts, titles)
        ]
        cached = fetch_cached_embeddings(cache_keys)
        missing_indices = [
            index for index, cache_key in enumerate(cache_keys) if cache_key not in cached
        ]
        if not missing_indices:
            return [cached[cache_key] for cache_key in cache_keys], len(texts), 0
    else:
        cache_keys = []
        cached = {}
        missing_indices = list(range(len(texts)))

    missing_texts = [texts[index] for index in missing_indices]
    missing_titles = [titles[index] for index in missing_indices]
    missing_embeddings: list[list[float]] = []
    for attempt in range(args.max_retries + 1):
        try:
            missing_embeddings = embed_texts(
                missing_texts,
                model=args.embedding_model,
                task_type=task_type,
                titles=missing_titles,
            )
            break
        except RagError as exc:
            message = str(exc).lower()
            retryable = (
                "429" in message
                or "too many requests" in message
                or "quota" in message
                or "rate" in message
                or "temporar" in message
            )
            if not retryable or attempt >= args.max_retries:
                raise
            wait_seconds = args.retry_delay * (attempt + 1)
            print(
                "  limite temporal al generar embeddings; "
                f"reintentando en {wait_seconds:.1f}s "
                f"({attempt + 1}/{args.max_retries})"
            )
            time.sleep(wait_seconds)
    else:
        raise RagError("No se pudieron generar embeddings tras los reintentos.")

    generated_by_key: dict[str, list[float]] = {}
    cache_rows = []
    for index, embedding in zip(missing_indices, missing_embeddings):
        if args.no_embedding_cache:
            continue
        cache_key = cache_keys[index]
        title = titles[index] or ""
        text = texts[index]
        generated_by_key[cache_key] = embedding
        cache_rows.append(
            (
                cache_key,
                normalize_model_identity(args.embedding_model),
                task_type,
                title,
                hashlib.sha256(text.encode("utf-8")).hexdigest(),
                embedding,
            )
        )
    if not args.no_embedding_cache:
        store_cached_embeddings(cache_rows)
        combined = {**cached, **generated_by_key}
        return [combined[cache_key] for cache_key in cache_keys], len(cached), len(cache_rows)
    return missing_embeddings, 0, len(missing_embeddings)


def build_document_state(pdf_path: Path, args: argparse.Namespace) -> DocumentState:
    stat = pdf_path.stat()
    return DocumentState(
        source_file=pdf_path.name,
        file_size=stat.st_size,
        modified_time=int(stat.st_mtime),
        index_version=INDEX_VERSION,
        embedding_model=args.embedding_model,
        chunk_size=args.chunk_size,
        chunk_overlap=args.overlap,
    )


def embedding_title_for_chunk(
    source_file: str,
    page_start: int,
    page_end: int,
) -> str:
    lowered = source_file.lower()
    if "cba" in lowered:
        document_title = "NBA Collective Bargaining Agreement"
    elif "rules" in lowered or "playing" in lowered:
        document_title = "Official NBA Playing Rules"
    else:
        document_title = Path(source_file).stem.replace("_", " ").replace("-", " ")

    if page_start == page_end:
        page_label = f"page {page_start}"
    else:
        page_label = f"pages {page_start}-{page_end}"
    return f"{document_title} - {page_label}"


def state_change_reason(
    previous_state: DocumentState | None,
    current_state: DocumentState,
    force: bool,
) -> str | None:
    if force:
        return "forzado por --force"
    if previous_state is None:
        return "documento nuevo"

    changes = []
    if previous_state.file_size != current_state.file_size:
        changes.append("tamano")
    if previous_state.modified_time != current_state.modified_time:
        changes.append("fecha de modificacion")
    if previous_state.index_version != current_state.index_version:
        changes.append("version del indice")
    if previous_state.embedding_model != current_state.embedding_model:
        changes.append("modelo de embeddings")
    if previous_state.chunk_size != current_state.chunk_size:
        changes.append("chunk-size")
    if previous_state.chunk_overlap != current_state.chunk_overlap:
        changes.append("overlap")

    if not changes:
        return None
    return "cambio en " + ", ".join(changes)


def main() -> int:
    args = parse_args()
    vector_backend = resolve_vector_backend(args.vector_backend)
    requested_embedding_model = args.embedding_model
    args.embedding_model = resolve_embedding_model(args.embedding_model)
    batch_size = effective_batch_size(args)
    if (
        normalize_model_identity(requested_embedding_model)
        != normalize_model_identity(args.embedding_model)
    ):
        print(
            "Modelo de embeddings resuelto: "
            f"{requested_embedding_model} -> {args.embedding_model}"
        )
    request_delay = effective_request_delay(args)
    pdf_files = sorted(DOCS_DIR.glob("*.pdf"))
    if not pdf_files:
        print("No se encontraron PDFs en la carpeta docs/.")
        return 1

    print(f"Indexando {len(pdf_files)} PDFs con embeddings en {args.embedding_model}...")
    cache_status = "desactivada" if args.no_embedding_cache else "activada"
    print(
        "Configuracion: "
        f"chunk_size={args.chunk_size}, overlap={args.overlap}, "
        f"version_indice={INDEX_VERSION}, batch_size={batch_size}, "
        f"request_delay={request_delay:.1f}s, cache_embeddings={cache_status}"
    )
    if args.dry_run:
        existing_states = fetch_document_states() if DB_PATH.exists() else {}
    else:
        init_db()
        if not args.no_embedding_cache:
            init_embedding_cache()
        if args.reset:
            print("Reiniciando indice completo...")
            clear_chunks()
            if vector_backend == "qdrant":
                if not qdrant_is_available():
                    raise RagError(
                        f"Qdrant no está disponible en {QDRANT_URL}. "
                        "Arráncalo o usa --vector-backend sqlite."
                    )
                qdrant_clear_collection()
        existing_states = fetch_document_states()
    active_source_files = {pdf_path.name for pdf_path in pdf_files}
    stale_source_files = sorted(set(existing_states) - active_source_files)

    total_chunks = 0
    skipped_files = 0
    reindexed_files = 0
    dry_run_files = 0

    try:
        if stale_source_files:
            if args.dry_run:
                print(
                    "Indices huerfanos que se eliminarian: "
                    + ", ".join(stale_source_files)
                )
            else:
                deleted_sources = delete_documents_not_in(active_source_files)
                if vector_backend == "qdrant":
                    qdrant_delete_sources(deleted_sources)
                print(
                    "Indices huerfanos eliminados: "
                    + ", ".join(deleted_sources)
                )

        for pdf_path in pdf_files:
            current_state = build_document_state(pdf_path, args)
            previous_state = existing_states.get(pdf_path.name)
            reason = state_change_reason(previous_state, current_state, args.force)
            if reason is None:
                print(f"- Sin cambios: {pdf_path.name} (se reutiliza el indice)")
                skipped_files += 1
                continue

            if args.dry_run:
                print(f"- Se reindexaria: {pdf_path.name} ({reason})")
                dry_run_files += 1
                continue

            print(f"- Reindexando: {pdf_path.name} ({reason})")
            pages = pdf_to_pages(pdf_path)
            raw_chunks = chunk_pages(
                pdf_path.name,
                pages,
                chunk_size=args.chunk_size,
                overlap=args.overlap,
            )
            print(f"  {len(raw_chunks)} chunks generados")
            records: list[ChunkRecord] = []

            cache_hits = 0
            cache_misses = 0
            for batch_start in range(0, len(raw_chunks), batch_size):
                batch = raw_chunks[batch_start: batch_start + batch_size]
                embeddings, batch_cache_hits, batch_cache_misses = embed_batch_with_retries(
                    [content for _, _, _, content in batch],
                    args=args,
                    titles=[
                        embedding_title_for_chunk(pdf_path.name, page_start, page_end)
                        for _, page_start, page_end, _ in batch
                    ],
                )
                cache_hits += batch_cache_hits
                cache_misses += batch_cache_misses
                for (chunk_index, page_start, page_end, content), embedding in zip(
                    batch,
                    embeddings,
                ):
                    records.append(
                        ChunkRecord(
                            source_file=pdf_path.name,
                            page_start=page_start,
                            page_end=page_end,
                            chunk_index=chunk_index,
                            content=content,
                            embedding=embedding,
                        )
                    )
                print(
                    "  embeddings generados: "
                    f"{min(batch_start + len(batch), len(raw_chunks))}/{len(raw_chunks)} "
                    f"(cache: {cache_hits}, nuevos: {cache_misses})"
                )
                if request_delay > 0 and batch_start + len(batch) < len(raw_chunks):
                    time.sleep(request_delay)
            if vector_backend == "qdrant":
                if not qdrant_is_available():
                    raise RagError(
                        f"Qdrant no está disponible en {QDRANT_URL}. "
                        "Arráncalo o usa --vector-backend sqlite."
                    )
                qdrant_upsert_chunks(
                    records,
                    embedding_model=args.embedding_model,
                    index_version=INDEX_VERSION,
                    chunk_size=args.chunk_size,
                    chunk_overlap=args.overlap,
                    collection=QDRANT_COLLECTION,
                )
                upsert_document_state(current_state)
            else:
                replace_document_chunks(current_state, records)
            reindexed_files += 1
            total_chunks += len(raw_chunks)
    except RagError as exc:
        print(f"Error durante la indexacion: {exc}")
        return 1
    except Exception as exc:
        print(f"Fallo inesperado durante la indexacion: {exc}")
        return 1

    if args.dry_run:
        print(f"Dry-run completado. Documentos que se reindexarian: {dry_run_files}")
        return 0
    if skipped_files:
        print(f"Documentos sin cambios reutilizados: {skipped_files}")
    print(
        "Indexacion completada. "
        f"Documentos reindexados: {reindexed_files}. "
        f"Chunks regenerados: {total_chunks}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
