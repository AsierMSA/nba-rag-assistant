#!/usr/bin/env python3
"""Migra el índice existente de SQLite a Qdrant sin recalcular embeddings."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rag_core import (  # noqa: E402
    DB_PATH,
    INDEX_VERSION,
    QDRANT_COLLECTION,
    QDRANT_URL,
    RagError,
    fetch_all_chunks,
    fetch_document_states,
    qdrant_clear_collection,
    qdrant_is_available,
    qdrant_upsert_chunks,
)


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("debe ser un entero positivo")
    return parsed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Migra chunks+embeddings desde SQLite a Qdrant."
    )
    parser.add_argument(
        "--db-path",
        default=str(DB_PATH),
        help=f"Ruta al SQLite actual. Por defecto: {DB_PATH}",
    )
    parser.add_argument(
        "--collection",
        default=QDRANT_COLLECTION,
        help=f"Nombre de colección Qdrant. Por defecto: {QDRANT_COLLECTION}",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Borra la colección antes de migrar (recomendado la primera vez).",
    )
    parser.add_argument(
        "--batch-size",
        type=positive_int,
        default=256,
        help="Upserts por lote en Qdrant. Por defecto: 256",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not qdrant_is_available():
        print(f"Qdrant no está disponible en {QDRANT_URL}. Arráncalo y reintenta.")
        return 1

    db_path = Path(args.db_path)
    if not db_path.exists():
        print(f"No existe el SQLite: {db_path}")
        return 1

    states = fetch_document_states(db_path)
    if not states:
        print("No hay documentos indexados en SQLite.")
        return 1

    chunks = fetch_all_chunks(db_path)
    if not chunks:
        print("No hay chunks en SQLite para migrar.")
        return 1

    embedding_models = {state.embedding_model.strip() for state in states.values() if state.embedding_model.strip()}
    if len(embedding_models) != 1:
        print(
            "El SQLite contiene múltiples modelos de embedding en documents. "
            f"Modelos: {sorted(embedding_models)}. Reindexa en un único modelo antes."
        )
        return 1
    embedding_model = next(iter(embedding_models))

    if args.reset:
        qdrant_clear_collection(collection=args.collection)

    print(
        f"Migrando {len(chunks)} chunks a Qdrant (colección={args.collection}) "
        f"usando embedding_model={embedding_model}..."
    )
    try:
        qdrant_upsert_chunks(
            chunks,
            embedding_model=embedding_model,
            index_version=INDEX_VERSION,
            chunk_size=next(iter(states.values())).chunk_size,
            chunk_overlap=next(iter(states.values())).chunk_overlap,
            collection=args.collection,
            batch_size=args.batch_size,
        )
    except RagError as exc:
        print(f"Error durante migración: {exc}")
        return 1

    print("Migración completada.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
