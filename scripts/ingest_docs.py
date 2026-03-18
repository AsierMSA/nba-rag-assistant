#!/usr/bin/env python3
"""Indexa los PDFs de docs/ en SQLite con embeddings de Ollama."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rag_core import (  # noqa: E402
    DEFAULT_EMBED_MODEL,
    DOCS_DIR,
    INDEX_VERSION,
    ChunkRecord,
    DocumentState,
    RagError,
    chunk_pages,
    clear_chunks,
    delete_document_chunks,
    embed_text,
    fetch_document_states,
    init_db,
    pdf_to_pages,
    store_chunks,
    upsert_document_state,
)


def main() -> int:
    pdf_files = sorted(DOCS_DIR.glob("*.pdf"))
    if not pdf_files:
        print("No se encontraron PDFs en la carpeta docs/.")
        return 1

    print(f"Indexando {len(pdf_files)} PDFs con embeddings en {DEFAULT_EMBED_MODEL}...")
    init_db()
    existing_states = fetch_document_states()

    total_chunks = 0
    skipped_files = 0

    try:
        for pdf_path in pdf_files:
            stat = pdf_path.stat()
            current_state = DocumentState(
                source_file=pdf_path.name,
                file_size=stat.st_size,
                modified_time=int(stat.st_mtime),
                index_version=INDEX_VERSION,
            )
            previous_state = existing_states.get(pdf_path.name)
            if previous_state == current_state:
                print(f"- Sin cambios: {pdf_path.name} (se reutiliza el indice)")
                skipped_files += 1
                continue

            print(f"- Extrayendo texto: {pdf_path.name}")
            delete_document_chunks(pdf_path.name)
            pages = pdf_to_pages(pdf_path)
            raw_chunks = chunk_pages(pdf_path.name, pages)
            print(f"  {len(raw_chunks)} chunks generados")
            pending_records: list[ChunkRecord] = []

            for position, (chunk_index, page_start, page_end, content) in enumerate(
                raw_chunks, start=1
            ):
                embedding = embed_text(content)
                pending_records.append(
                    ChunkRecord(
                        source_file=pdf_path.name,
                        page_start=page_start,
                        page_end=page_end,
                        chunk_index=chunk_index,
                        content=content,
                        embedding=embedding,
                    )
                )
                if position % 25 == 0:
                    store_chunks(pending_records)
                    pending_records = []
                    print(
                        f"  embeddings generados: {position}/{len(raw_chunks)}"
                    )

            if pending_records:
                store_chunks(pending_records)
                print(f"  embeddings generados: {len(raw_chunks)}/{len(raw_chunks)}")
            upsert_document_state(current_state)
            total_chunks += len(raw_chunks)
    except RagError as exc:
        print(f"Error durante la indexacion: {exc}")
        return 1
    except Exception as exc:
        print(f"Fallo inesperado durante la indexacion: {exc}")
        return 1

    if skipped_files:
        print(f"Documentos sin cambios reutilizados: {skipped_files}")
    print(f"Indexacion completada. Chunks regenerados: {total_chunks}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
