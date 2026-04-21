#!/usr/bin/env python3
"""Indexa los PDFs de docs/ en SQLite con embeddings locales o Gemini."""

from __future__ import annotations

import argparse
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
    DB_PATH,
    DOCS_DIR,
    INDEX_VERSION,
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
    replace_document_chunks,
    resolve_embedding_model,
)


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
        description="Indexa incrementalmente los PDFs de docs/ en SQLite."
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
        default=DEFAULT_INGEST_BATCH_SIZE,
        help=(
            "Frecuencia de mensajes de progreso durante embeddings. "
            f"Por defecto: {DEFAULT_INGEST_BATCH_SIZE}"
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
        return 2.0
    return 0.0


def embed_batch_with_retries(
    texts: list[str],
    args: argparse.Namespace,
) -> list[list[float]]:
    for attempt in range(args.max_retries + 1):
        try:
            return embed_texts(
                texts,
                model=args.embedding_model,
                task_type="RETRIEVAL_DOCUMENT",
            )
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

    raise RagError("No se pudieron generar embeddings tras los reintentos.")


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
    requested_embedding_model = args.embedding_model
    args.embedding_model = resolve_embedding_model(args.embedding_model)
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
    print(
        "Configuracion: "
        f"chunk_size={args.chunk_size}, overlap={args.overlap}, "
        f"version_indice={INDEX_VERSION}, batch_size={args.batch_size}, "
        f"request_delay={request_delay:.1f}s"
    )
    if args.dry_run:
        existing_states = fetch_document_states() if DB_PATH.exists() else {}
    else:
        init_db()
        if args.reset:
            print("Reiniciando indice completo...")
            clear_chunks()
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

            for batch_start in range(0, len(raw_chunks), args.batch_size):
                batch = raw_chunks[batch_start: batch_start + args.batch_size]
                embeddings = embed_batch_with_retries(
                    [content for _, _, _, content in batch],
                    args=args,
                )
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
                    f"{min(batch_start + len(batch), len(raw_chunks))}/{len(raw_chunks)}"
                )
                if request_delay > 0 and batch_start + len(batch) < len(raw_chunks):
                    time.sleep(request_delay)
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
