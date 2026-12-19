"""Persistencia SQLite del indice local."""

from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
from contextlib import closing
from functools import lru_cache
from pathlib import Path

from .sources import source_kind_for_file
from .config import (
    DATA_DIR,
    DB_PATH,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_LOCAL_EMBED_MODEL,
)
from .models import ChunkRecord, DocumentState

FTS_TABLE = "chunks_fts"
USER_CHUNKS_TABLE = "user_chunks"
USER_FTS_TABLE = "user_chunks_fts"


def sqlite_supports_fts5(conn: sqlite3.Connection) -> bool:
    try:
        conn.execute("CREATE VIRTUAL TABLE IF NOT EXISTS fts5_probe USING fts5(value)")
        conn.execute("DROP TABLE IF EXISTS fts5_probe")
        return True
    except sqlite3.DatabaseError:
        return False


def ensure_fts_index(conn: sqlite3.Connection) -> bool:
    if not sqlite_supports_fts5(conn):
        return False
    conn.execute(
        """
        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts
        USING fts5(
            source_file,
            content,
            content='chunks',
            content_rowid='id',
            tokenize='unicode61 remove_diacritics 2'
        )
        """
    )
    conn.execute(
        """
        CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
            INSERT INTO chunks_fts(rowid, source_file, content)
            VALUES (new.id, new.source_file, new.content);
        END;
        """
    )
    conn.execute(
        """
        CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
            INSERT INTO chunks_fts(chunks_fts, rowid, source_file, content)
            VALUES ('delete', old.id, old.source_file, old.content);
        END;
        """
    )
    conn.execute(
        """
        CREATE TRIGGER IF NOT EXISTS chunks_au AFTER UPDATE ON chunks BEGIN
            INSERT INTO chunks_fts(chunks_fts, rowid, source_file, content)
            VALUES ('delete', old.id, old.source_file, old.content);
            INSERT INTO chunks_fts(rowid, source_file, content)
            VALUES (new.id, new.source_file, new.content);
        END;
        """
    )
    return True


def rebuild_fts_index(db_path: Path = DB_PATH) -> bool:
    if not db_path.exists():
        return False
    with closing(sqlite3.connect(db_path)) as conn, conn:
        if not ensure_fts_index(conn):
            return False
        conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('rebuild')")
    return True


FTS_SPANISH_STOPWORDS = {
    "que", "qué", "de", "del", "la", "las", "el", "los", "en", "un", "una", "unos", "unas",
    "por", "para", "con", "sin", "sobre", "entre", "hasta", "desde", "hacia", "durante",
    "hay", "haber", "esta", "está", "estan", "están", "este", "estos", "estas", "ese", "esos",
    "esa", "esas", "aquel", "aquella", "aquellos", "aquellas", "como", "cómo", "cuando", "cuándo",
    "donde", "dónde", "quien", "quién", "quienes", "quiénes", "cual", "cuál", "cuales", "cuáles",
    "cuanto", "cuánto", "cuanta", "cuánta", "cuantos", "cuántos", "cuantas", "cuántas",
    "diferencia", "cada", "todo", "toda", "todos", "todas", "otro", "otra", "otros", "otras",
    "mismo", "misma", "mismos", "mismas", "tan", "tanto", "tanta", "tantos", "tantas",
    "mas", "más", "menos", "muy", "mucho", "mucha", "muchos", "muchas", "poco", "poca",
    "pocos", "pocas", "ser", "es", "son", "era", "eran", "fue", "fueron", "sea", "sean",
    "sido", "estar", "tiene", "tienen", "tenia", "tenían", "tuvo", "tuvieron", "tenga", "tengan",
    "hacer", "hace", "hacen", "hizo", "hicieron", "dime", "cuenta", "explica", "segun", "según",
    "y", "e", "o", "u", "pero", "sino", "aunque", "porque", "pues", "si", "sí", "no", "ni",
}


def _fold_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def fts_query_for_text(text: str, max_terms: int = 16) -> str:
    tokens = [
        t for t in re.findall(r"[a-z0-9]+", _fold_accents(text.lower()))
        if len(t) > 2 and t not in FTS_SPANISH_STOPWORDS
    ]
    seen = set()
    unique = []
    for t in tokens:
        if t not in seen:
            seen.add(t)
            unique.append(t)
    if len(unique) > max_terms:
        unique = unique[: max_terms // 2] + unique[-(max_terms - max_terms // 2) :]
    return " OR ".join(f'"{term}"' for term in unique)


def ensure_data_dir() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def init_db(db_path: Path = DB_PATH) -> None:
    ensure_data_dir()
    with closing(sqlite3.connect(db_path)) as conn, conn:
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
        ensure_fts_index(conn)


def clear_chunks(db_path: Path = DB_PATH) -> None:
    with closing(sqlite3.connect(db_path)) as conn, conn:
        ensure_fts_index(conn)
        conn.execute("DELETE FROM chunks")
        conn.execute("DELETE FROM documents")


def delete_document_chunks(source_file: str, db_path: Path = DB_PATH) -> None:
    with closing(sqlite3.connect(db_path)) as conn, conn:
        ensure_fts_index(conn)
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
    with closing(sqlite3.connect(db_path)) as conn, conn:
        ensure_fts_index(conn)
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
    with closing(sqlite3.connect(db_path)) as conn, conn:
        ensure_fts_index(conn)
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
    with closing(sqlite3.connect(db_path)) as conn, conn:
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
    with closing(sqlite3.connect(db_path)) as conn, conn:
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
    with closing(sqlite3.connect(db_path)) as conn, conn:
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


def search_chunks_fts(
    query: str,
    limit: int,
    source_preference: str | None = None,
    db_path: Path = DB_PATH,
) -> list[ChunkRecord]:
    if limit <= 0 or not db_path.exists():
        return []
    match_query = fts_query_for_text(query)
    if not match_query:
        return []
    with closing(sqlite3.connect(db_path)) as conn, conn:
        if not ensure_fts_index(conn):
            return []
        table_exists = conn.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table' AND name = 'chunks'
            """
        ).fetchone()
        if not table_exists:
            return []
        chunk_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        fts_count = conn.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
        if chunk_count and fts_count == 0:
            conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('rebuild')")
        try:
            rows = conn.execute(
                """
                SELECT
                    c.source_file,
                    c.page_start,
                    c.page_end,
                    c.chunk_index,
                    c.content,
                    c.embedding,
                    bm25(chunks_fts) AS rank
                FROM chunks_fts
                JOIN chunks c ON c.id = chunks_fts.rowid
                WHERE chunks_fts MATCH ?
                ORDER BY rank
                LIMIT ?
                """,
                (match_query, int(limit * 3)),
            ).fetchall()
        except sqlite3.DatabaseError:
            conn.execute("INSERT INTO chunks_fts(chunks_fts) VALUES ('rebuild')")
            rows = conn.execute(
                """
                SELECT
                    c.source_file,
                    c.page_start,
                    c.page_end,
                    c.chunk_index,
                    c.content,
                    c.embedding,
                    bm25(chunks_fts) AS rank
                FROM chunks_fts
                JOIN chunks c ON c.id = chunks_fts.rowid
                WHERE chunks_fts MATCH ?
                ORDER BY rank
                LIMIT ?
                """,
                (match_query, int(limit * 3)),
            ).fetchall()

    results = []
    for row in rows:
        source_file = row[0]
        if source_preference in {"rules", "cba"} and source_kind_for_file(source_file) != source_preference:
            continue
        results.append(
            ChunkRecord(
                source_file=source_file,
                page_start=row[1],
                page_end=row[2],
                chunk_index=row[3],
                content=row[4],
                embedding=json.loads(row[5]),
                score=0.0,
            )
        )
        if len(results) >= limit:
            break
    return results


def ensure_user_fts_tables(conn: sqlite3.Connection) -> bool:
    if not sqlite_supports_fts5(conn):
        return False
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {USER_CHUNKS_TABLE} (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            source_file TEXT NOT NULL,
            page_start INTEGER NOT NULL,
            page_end INTEGER NOT NULL,
            chunk_index INTEGER NOT NULL,
            content TEXT NOT NULL,
            document_version TEXT NOT NULL DEFAULT ''
        )
        """
    )
    conn.execute(
        f"CREATE INDEX IF NOT EXISTS idx_{USER_CHUNKS_TABLE}_source ON {USER_CHUNKS_TABLE}(source_file)"
    )
    fts_exists = conn.execute(
        "SELECT name FROM sqlite_master WHERE type = 'table' AND name = ?",
        (USER_FTS_TABLE,),
    ).fetchone()
    if not fts_exists:
        conn.execute(
            f"""
            CREATE VIRTUAL TABLE {USER_FTS_TABLE} USING fts5(
                content,
                source_file,
                content='{USER_CHUNKS_TABLE}',
                content_rowid='id',
                tokenize='unicode61 remove_diacritics 2'
            )
            """
        )
    return True


def upsert_user_chunks_fts(
    source_file: str,
    chunks: list[ChunkRecord],
    document_version: str = "",
    db_path: Path = DB_PATH,
) -> int:
    """Reemplaza de forma atomica los fragmentos FTS5 de un documento subido."""
    ensure_data_dir()
    with closing(sqlite3.connect(db_path)) as conn, conn:
        if not ensure_user_fts_tables(conn):
            return 0
        old_rows = conn.execute(
            f"SELECT id, content, source_file FROM {USER_CHUNKS_TABLE} WHERE source_file = ?",
            (source_file,),
        ).fetchall()
        for row_id, content, sf in old_rows:
            conn.execute(
                f"INSERT INTO {USER_FTS_TABLE}({USER_FTS_TABLE}, rowid, content, source_file) VALUES('delete', ?, ?, ?)",
                (row_id, content, sf),
            )
        conn.execute(
            f"DELETE FROM {USER_CHUNKS_TABLE} WHERE source_file = ?",
            (source_file,),
        )
        for chunk in chunks:
            cursor = conn.execute(
                f"""
                INSERT INTO {USER_CHUNKS_TABLE} (
                    source_file, page_start, page_end, chunk_index, content, document_version
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    source_file,
                    int(chunk.page_start),
                    int(chunk.page_end),
                    int(chunk.chunk_index),
                    chunk.content,
                    document_version,
                ),
            )
            conn.execute(
                f"INSERT INTO {USER_FTS_TABLE}(rowid, content, source_file) VALUES (?, ?, ?)",
                (cursor.lastrowid, chunk.content, source_file),
            )
    return len(chunks)


def delete_user_document_fts(source_file: str, db_path: Path = DB_PATH) -> int:
    if not db_path.exists():
        return 0
    with closing(sqlite3.connect(db_path)) as conn, conn:
        if not ensure_user_fts_tables(conn):
            return 0
        old_rows = conn.execute(
            f"SELECT id, content, source_file FROM {USER_CHUNKS_TABLE} WHERE source_file = ?",
            (source_file,),
        ).fetchall()
        for row_id, content, sf in old_rows:
            conn.execute(
                f"INSERT INTO {USER_FTS_TABLE}({USER_FTS_TABLE}, rowid, content, source_file) VALUES('delete', ?, ?, ?)",
                (row_id, content, sf),
            )
        conn.execute(
            f"DELETE FROM {USER_CHUNKS_TABLE} WHERE source_file = ?",
            (source_file,),
        )
    return len(old_rows)


def user_document_fts_exists(
    source_file: str,
    document_version: str = "",
    db_path: Path = DB_PATH,
) -> bool:
    if not db_path.exists():
        return False
    with closing(sqlite3.connect(db_path)) as conn, conn:
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
        }
        if USER_CHUNKS_TABLE not in tables:
            return False
        if document_version:
            row = conn.execute(
                f"SELECT COUNT(*) FROM {USER_CHUNKS_TABLE} WHERE source_file = ? AND document_version = ?",
                (source_file, document_version),
            ).fetchone()
        else:
            row = conn.execute(
                f"SELECT COUNT(*) FROM {USER_CHUNKS_TABLE} WHERE source_file = ?",
                (source_file,),
            ).fetchone()
    return bool(row and row[0] > 0)


def search_user_chunks_fts(
    query: str,
    limit: int,
    source_file: str | None = None,
    db_path: Path = DB_PATH,
) -> list[ChunkRecord]:
    if limit <= 0 or not db_path.exists():
        return []
    match_query = fts_query_for_text(query)
    if not match_query:
        return []
    with closing(sqlite3.connect(db_path)) as conn, conn:
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type = 'table'").fetchall()
        }
        if USER_CHUNKS_TABLE not in tables or USER_FTS_TABLE not in tables:
            return []
        try:
            if source_file:
                rows = conn.execute(
                    f"""
                    SELECT c.source_file, c.page_start, c.page_end, c.chunk_index, c.content, bm25({USER_FTS_TABLE}) AS rank
                    FROM {USER_FTS_TABLE}
                    JOIN {USER_CHUNKS_TABLE} c ON c.id = {USER_FTS_TABLE}.rowid
                    WHERE {USER_FTS_TABLE} MATCH ? AND c.source_file = ?
                    ORDER BY rank
                    LIMIT ?
                    """,
                    (match_query, source_file, int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    f"""
                    SELECT c.source_file, c.page_start, c.page_end, c.chunk_index, c.content, bm25({USER_FTS_TABLE}) AS rank
                    FROM {USER_FTS_TABLE}
                    JOIN {USER_CHUNKS_TABLE} c ON c.id = {USER_FTS_TABLE}.rowid
                    WHERE {USER_FTS_TABLE} MATCH ?
                    ORDER BY rank
                    LIMIT ?
                    """,
                    (match_query, int(limit)),
                ).fetchall()
        except sqlite3.DatabaseError:
            return []

    return [
        ChunkRecord(
            source_file=row[0],
            page_start=row[1],
            page_end=row[2],
            chunk_index=row[3],
            content=row[4],
            embedding=[],
            score=0.0,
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

    with closing(sqlite3.connect(db_path)) as conn, conn:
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
