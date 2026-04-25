"""Persistencia SQLite del indice local."""

from __future__ import annotations

import json
import sqlite3
from functools import lru_cache
from pathlib import Path

from .config import (
    DATA_DIR,
    DB_PATH,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_LOCAL_EMBED_MODEL,
)
from .models import ChunkRecord, DocumentState


def ensure_data_dir() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def init_db(db_path: Path = DB_PATH) -> None:
    ensure_data_dir()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                source_file TEXT PRIMARY KEY,
                file_size INTEGER NOT NULL,
                modified_time INTEGER NOT NULL,
                index_version INTEGER NOT NULL DEFAULT 1
            )
            """
        )
        existing_columns = {
            row[1] for row in conn.execute("PRAGMA table_info(documents)").fetchall()
        }
        document_columns = {
            "index_version": "INTEGER NOT NULL DEFAULT 1",
            "embedding_model": f"TEXT NOT NULL DEFAULT '{DEFAULT_LOCAL_EMBED_MODEL}'",
            "chunk_size": f"INTEGER NOT NULL DEFAULT {DEFAULT_CHUNK_SIZE}",
            "chunk_overlap": f"INTEGER NOT NULL DEFAULT {DEFAULT_CHUNK_OVERLAP}",
        }
        for column_name, column_ddl in document_columns.items():
            if column_name not in existing_columns:
                conn.execute(
                    f"ALTER TABLE documents ADD COLUMN {column_name} {column_ddl}"
                )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_file TEXT NOT NULL,
                page_start INTEGER NOT NULL,
                page_end INTEGER NOT NULL,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL,
                embedding TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_chunks_source
            ON chunks(source_file, chunk_index)
            """
        )


def clear_chunks(db_path: Path = DB_PATH) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM chunks")
        conn.execute("DELETE FROM documents")


def delete_document_chunks(source_file: str, db_path: Path = DB_PATH) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM chunks WHERE source_file = ?", (source_file,))
        conn.execute("DELETE FROM documents WHERE source_file = ?", (source_file,))


def delete_documents_not_in(
    active_source_files: set[str], db_path: Path = DB_PATH
) -> list[str]:
    existing_states = fetch_document_states(db_path)
    stale_source_files = sorted(set(existing_states) - active_source_files)
    for source_file in stale_source_files:
        delete_document_chunks(source_file, db_path)
    return stale_source_files


def store_chunks(chunks: list[ChunkRecord], db_path: Path = DB_PATH) -> None:
    rows = [
        (
            chunk.source_file,
            chunk.page_start,
            chunk.page_end,
            chunk.chunk_index,
            chunk.content,
            json.dumps(chunk.embedding),
        )
        for chunk in chunks
    ]
    with sqlite3.connect(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO chunks (
                source_file, page_start, page_end, chunk_index, content, embedding
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )


def replace_document_chunks(
    document: DocumentState,
    chunks: list[ChunkRecord],
    db_path: Path = DB_PATH,
) -> None:
    rows = [
        (
            chunk.source_file,
            chunk.page_start,
            chunk.page_end,
            chunk.chunk_index,
            chunk.content,
            json.dumps(chunk.embedding),
        )
        for chunk in chunks
    ]
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "DELETE FROM chunks WHERE source_file = ?",
            (document.source_file,),
        )
        conn.executemany(
            """
            INSERT INTO chunks (
                source_file, page_start, page_end, chunk_index, content, embedding
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.execute(
            """
            INSERT INTO documents (
                source_file,
                file_size,
                modified_time,
                index_version,
                embedding_model,
                chunk_size,
                chunk_overlap
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(source_file) DO UPDATE SET
                file_size = excluded.file_size,
                modified_time = excluded.modified_time,
                index_version = excluded.index_version,
                embedding_model = excluded.embedding_model,
                chunk_size = excluded.chunk_size,
                chunk_overlap = excluded.chunk_overlap
            """,
            (
                document.source_file,
                document.file_size,
                document.modified_time,
                document.index_version,
                document.embedding_model,
                document.chunk_size,
                document.chunk_overlap,
            ),
        )


def upsert_document_state(document: DocumentState, db_path: Path = DB_PATH) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO documents (
                source_file,
                file_size,
                modified_time,
                index_version,
                embedding_model,
                chunk_size,
                chunk_overlap
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(source_file) DO UPDATE SET
                file_size = excluded.file_size,
                modified_time = excluded.modified_time,
                index_version = excluded.index_version,
                embedding_model = excluded.embedding_model,
                chunk_size = excluded.chunk_size,
                chunk_overlap = excluded.chunk_overlap
            """,
            (
                document.source_file,
                document.file_size,
                document.modified_time,
                document.index_version,
                document.embedding_model,
                document.chunk_size,
                document.chunk_overlap,
            ),
        )


def fetch_document_states(db_path: Path = DB_PATH) -> dict[str, DocumentState]:
    with sqlite3.connect(db_path) as conn:
        table_exists = conn.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table' AND name = 'documents'
            """
        ).fetchone()
        if not table_exists:
            return {}

        existing_columns = {
            row[1] for row in conn.execute("PRAGMA table_info(documents)").fetchall()
        }
        optional_columns = {
            "index_version": "1",
            "embedding_model": f"'{DEFAULT_LOCAL_EMBED_MODEL}'",
            "chunk_size": str(DEFAULT_CHUNK_SIZE),
            "chunk_overlap": str(DEFAULT_CHUNK_OVERLAP),
        }
        select_columns = ["source_file", "file_size", "modified_time"]
        for column_name, default_value in optional_columns.items():
            if column_name in existing_columns:
                select_columns.append(column_name)
            else:
                select_columns.append(f"{default_value} AS {column_name}")
        rows = conn.execute(
            f"SELECT {', '.join(select_columns)} FROM documents"
        ).fetchall()
    return {
        row[0]: DocumentState(
            source_file=row[0],
            file_size=row[1],
            modified_time=row[2],
            index_version=row[3],
            embedding_model=row[4],
            chunk_size=row[5],
            chunk_overlap=row[6],
        )
        for row in rows
    }


def fetch_all_chunks(db_path: Path = DB_PATH) -> list[ChunkRecord]:
    if not db_path.exists():
        return []
    with sqlite3.connect(db_path) as conn:
        table_exists = conn.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table' AND name = 'chunks'
            """
        ).fetchone()
        if not table_exists:
            return []
        rows = conn.execute(
            """
            SELECT source_file, page_start, page_end, chunk_index, content, embedding
            FROM chunks
            ORDER BY source_file, chunk_index
            """
        ).fetchall()

    return [
        ChunkRecord(
            source_file=row[0],
            page_start=row[1],
            page_end=row[2],
            chunk_index=row[3],
            content=row[4],
            embedding=json.loads(row[5]),
        )
        for row in rows
    ]


def index_signature(db_path: Path = DB_PATH) -> tuple[str, int, int]:
    if not db_path.exists():
        return str(db_path), 0, 0
    stat = db_path.stat()
    return str(db_path), stat.st_mtime_ns, stat.st_size


@lru_cache(maxsize=4)
def fetch_all_chunks_cached(
    db_path_str: str,
    modified_time_ns: int,
    file_size: int,
) -> tuple[ChunkRecord, ...]:
    del modified_time_ns, file_size
    return tuple(fetch_all_chunks(Path(db_path_str)))


def fetch_query_chunks(db_path: Path = DB_PATH) -> list[ChunkRecord]:
    return list(fetch_all_chunks_cached(*index_signature(db_path)))


def index_stats(db_path: Path = DB_PATH) -> dict:
    if not db_path.exists():
        return {
            "db_exists": False,
            "db_path": str(db_path),
            "document_count": 0,
            "chunk_count": 0,
            "sources": [],
        }

    with sqlite3.connect(db_path) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        if "documents" not in tables or "chunks" not in tables:
            return {
                "db_exists": True,
                "db_path": str(db_path),
                "document_count": 0,
                "chunk_count": 0,
                "sources": [],
            }

        chunk_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        chunk_rows = conn.execute(
            """
            SELECT source_file, COUNT(id)
            FROM chunks
            GROUP BY source_file
            ORDER BY source_file
            """
        ).fetchall()
    states = fetch_document_states(db_path)
    chunk_counts = {row[0]: row[1] for row in chunk_rows}

    return {
        "db_exists": True,
        "db_path": str(db_path),
        "document_count": len(states),
        "chunk_count": chunk_count,
        "sources": [
            {
                "source_file": state.source_file,
                "file_size": state.file_size,
                "modified_time": state.modified_time,
                "index_version": state.index_version,
                "embedding_model": state.embedding_model,
                "chunk_size": state.chunk_size,
                "chunk_overlap": state.chunk_overlap,
                "chunks": chunk_counts.get(state.source_file, 0),
            }
            for state in sorted(states.values(), key=lambda item: item.source_file)
        ],
    }

