#!/usr/bin/env python3
"""Utilidades basicas para un MVP de RAG local con Ollama y SQLite."""

from __future__ import annotations

import json
import math
import os
import re
import sqlite3
import subprocess
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterator
from urllib.parse import quote
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DOCS_DIR = PROJECT_ROOT / "docs"
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "rag_index.db"
OLLAMA_HOST = "http://127.0.0.1:11434"
OLLAMA_BIN = Path("/home/asier/.local/bin/ollama")
OLLAMA_LOG = Path("/home/asier/.local/share/ollama/serve.log")
DEFAULT_LOCAL_EMBED_MODEL = "nomic-embed-text"
DEFAULT_EMBED_MODEL = "google:auto-free"
DEFAULT_CHAT_MODEL = "qwen2.5:3b-instruct"
SUGGESTED_CHAT_MODELS = (
    DEFAULT_CHAT_MODEL,
    "llama3.1",
)
SUGGESTED_EMBED_MODELS = (
    DEFAULT_EMBED_MODEL,
    "google:gemini-embedding-001",
    DEFAULT_LOCAL_EMBED_MODEL,
    "mxbai-embed-large",
    "snowflake-arctic-embed",
)
DEFAULT_CHUNK_SIZE = 1200
DEFAULT_CHUNK_OVERLAP = 500
DEFAULT_INGEST_BATCH_SIZE = 25
DEFAULT_NUM_THREADS = min(max((os.cpu_count() or 8) - 2, 4), 12)
INDEX_VERSION = 3
GOOGLE_EMBED_PREFIX = "google:"
GOOGLE_FREE_TIER_EMBEDDING_PRIORITY = (
    "gemini-embedding-001",
)
GOOGLE_EMBEDDING_MODELS = set(GOOGLE_FREE_TIER_EMBEDDING_PRIORITY)
AUTO_EMBEDDING_MODEL_ALIASES = {
    "auto",
    "google:auto",
    "google:auto-free",
    "google:auto-free-tier",
    "google:sota-free",
}
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
FAST_GENERATION_OPTIONS = {
    "temperature": 0.1,
    "num_ctx": 2048,
    "num_predict": 160,
    "num_thread": DEFAULT_NUM_THREADS,
}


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


RULES_HINT_TERMS = {
    "duracion",
    "duración",
    "dura un partido",
    "dura el partido",
    "game duration",
    "game length",
    "traveling",
    "travelling",
    "steps",
    "pasos",
    "violation",
    "violacion",
    "foul",
    "faul",
    "double dribble",
    "dribble",
    "goaltending",
    "jump ball",
    "free throw",
    "three seconds",
    "shot clock",
    "backcourt",
    "out of bounds",
    "nba playing rules",
    "playing rules",
    "referee",
    "official rule",
    "periodo",
    "período",
    "period",
    "playing time",
    "tiempo de juego",
}

CBA_HINT_TERMS = {
    "cap salarial",
    "salary cap",
    "limite salarial",
    "límite salarial",
    "luxury tax",
    "bird rights",
    "mid-level exception",
    "trade",
    "waiver",
    "collective bargaining agreement",
    "cba",
    "contract",
    "rookie scale",
    "free agency",
    "moratorium",
    "cap hold",
    "sign-and-trade",
}

CBA_DEFINITION_ALIASES = {
    "cap salarial": ["salary cap"],
    "limite salarial": ["salary cap"],
    "límite salarial": ["salary cap"],
    "luxury tax": ["tax level"],
    "tax": ["tax level"],
    "bird rights": ["qualifying veteran free agent exception", "larry bird exception"],
    "mid-level exception": ["mid-level salary exception", "non-taxpayer mid-level salary exception"],
    "sign and trade": ["sign-and-trade", "simultaneous trade and signing"],
    "sign-and-trade": ["simultaneous trade and signing"],
    "cap hold": ["free agent amount", "cap hold"],
    "rookie scale contract": ["rookie scale contract"],
}

RULES_DEFINITION_ALIASES = {
    "steps": ["steps", "pivot foot", "traveling violation", "traveling"],
    "pasos": ["steps", "pivot foot", "traveling violation", "traveling"],
    "traveling": ["traveling violation", "steps", "pivot foot"],
    "travelling": ["travelling violation", "traveling violation"],
    "double dribble": ["dribble"],
}

RETRIEVAL_TERM_ALIASES = {
    "cuanto dura": [
        "timing",
        "all periods of regulation play in the nba will be twelve minutes",
        "all overtime periods of play will be five minutes",
    ],
    "cuánto dura": [
        "timing",
        "all periods of regulation play in the nba will be twelve minutes",
        "all overtime periods of play will be five minutes",
    ],
    "duracion": [
        "timing",
        "all periods of regulation play in the nba will be twelve minutes",
        "all overtime periods of play will be five minutes",
    ],
    "duración": [
        "timing",
        "all periods of regulation play in the nba will be twelve minutes",
        "all overtime periods of play will be five minutes",
    ],
    "pasos": ["steps", "pivot foot", "traveling", "traveling violation"],
    "steps": ["steps", "pivot foot", "traveling", "traveling violation"],
    "falta": ["foul", "personal foul"],
    "faltas": ["foul", "personal foul"],
    "doble drible": ["double dribble"],
    "dobles": ["double dribble"],
    "cap salarial": ["salary cap"],
    "limite salarial": ["salary cap"],
    "límite salarial": ["salary cap"],
    "impuesto de lujo": ["luxury tax", "tax level"],
    "derechos bird": ["bird rights", "qualifying veteran free agent exception"],
}

STOPWORDS = {
    "a",
    "an",
    "and",
    "according",
    "about",
    "al",
    "ante",
    "by",
    "con",
    "de",
    "del",
    "do",
    "does",
    "el",
    "en",
    "for",
    "in",
    "is",
    "la",
    "las",
    "los",
    "lo",
    "nba",
    "of",
    "por",
    "que",
    "rules",
    "rule",
    "segun",
    "según",
    "the",
    "to",
    "un",
    "una",
    "what",
}


def ollama_is_available(timeout: float = 2.0) -> bool:
    try:
        with urlopen(f"{OLLAMA_HOST}/api/tags", timeout=timeout) as response:
            return response.status == 200
    except Exception:
        return False


def ollama_model_names(timeout: float = 1.5) -> list[str]:
    try:
        with urlopen(f"{OLLAMA_HOST}/api/tags", timeout=timeout) as response:
            data = json.load(response)
    except Exception:
        return []

    names = []
    for model in data.get("models", []):
        name = model.get("name")
        if isinstance(name, str) and name.strip():
            names.append(name.strip())
    return names


def is_auto_embedding_model(model: str) -> bool:
    return model.strip().lower() in AUTO_EMBEDDING_MODEL_ALIASES


@lru_cache(maxsize=8)
def google_embedding_models_for_key(api_key: str) -> tuple[str, ...]:
    page_token = ""
    discovered: set[str] = set()

    while True:
        page_token_param = f"&pageToken={quote(page_token, safe='')}" if page_token else ""
        request = Request(
            f"{GEMINI_API_BASE}/models?pageSize=1000{page_token_param}",
            headers={"x-goog-api-key": api_key},
            method="GET",
        )
        try:
            with urlopen(request) as response:
                data = json.load(response)
        except Exception:
            return tuple()

        for model in data.get("models", []):
            if not isinstance(model, dict):
                continue
            methods = model.get("supportedGenerationMethods")
            if not isinstance(methods, list):
                continue
            if "batchEmbedContents" not in methods and "embedContent" not in methods:
                continue
            name = model.get("name")
            if not isinstance(name, str):
                continue
            discovered.add(normalize_google_embedding_model(name))

        next_page = data.get("nextPageToken")
        if not isinstance(next_page, str) or not next_page.strip():
            break
        page_token = next_page.strip()

    return tuple(sorted(discovered))


def preferred_google_free_embedding_model() -> str | None:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None

    discovered = set(google_embedding_models_for_key(api_key))
    for model in GOOGLE_FREE_TIER_EMBEDDING_PRIORITY:
        if not discovered or model in discovered:
            return model

    discovered_embedding_models = sorted(
        model for model in discovered if "embedding" in model
    )
    if discovered_embedding_models:
        return discovered_embedding_models[-1]
    return None


def best_available_embedding_model() -> str:
    google_model = preferred_google_free_embedding_model()
    if google_model:
        return f"{GOOGLE_EMBED_PREFIX}{google_model}"
    return DEFAULT_LOCAL_EMBED_MODEL


def indexed_embedding_model(db_path: Path = DB_PATH) -> str | None:
    states = fetch_document_states(db_path)
    if not states:
        return None
    indexed_models = {
        normalize_model_identity(state.embedding_model)
        for state in states.values()
        if state.embedding_model.strip()
    }
    if len(indexed_models) == 1:
        return next(iter(indexed_models))
    return None


def resolve_embedding_model(
    model: str,
    db_path: Path = DB_PATH,
    prefer_indexed: bool = False,
) -> str:
    normalized = model.strip() or DEFAULT_EMBED_MODEL
    if is_auto_embedding_model(normalized):
        if prefer_indexed:
            indexed_model = indexed_embedding_model(db_path)
            if indexed_model:
                return indexed_model
        return best_available_embedding_model()
    if is_google_embedding_model(normalized):
        return f"{GOOGLE_EMBED_PREFIX}{normalize_google_embedding_model(normalized)}"
    return normalized.removesuffix(":latest")


def model_catalog() -> dict:
    installed = ollama_model_names()
    installed_embeddings = [
        model for model in installed if "embed" in model.lower()
    ]
    installed_chat = [
        model for model in installed if model not in installed_embeddings
    ]
    return {
        "installed": installed,
        "chat_models": unique_model_names(
            [*SUGGESTED_CHAT_MODELS, *installed_chat]
        ),
        "embedding_models": unique_model_names(
            [*SUGGESTED_EMBED_MODELS, *installed_embeddings]
        ),
    }


def unique_model_names(models: list[str]) -> list[str]:
    names = []
    seen = set()
    for model in models:
        normalized = model.strip()
        key = normalized.removesuffix(":latest")
        if not normalized or key in seen:
            continue
        seen.add(key)
        names.append(normalized)
    return names


def start_ollama_server() -> None:
    if ollama_is_available():
        return
    if not OLLAMA_BIN.exists():
        raise RagError(
            "Ollama no esta instalado en ~/.local/bin/ollama. "
            "Instalalo o ajusta la ruta del binario."
        )

    OLLAMA_LOG.parent.mkdir(parents=True, exist_ok=True)
    with OLLAMA_LOG.open("ab") as log_file:
        subprocess.Popen(  # noqa: S603
            [str(OLLAMA_BIN), "serve"],
            stdout=log_file,
            stderr=log_file,
            start_new_session=True,
        )

    for _ in range(20):
        if ollama_is_available(timeout=1.0):
            return
        time.sleep(0.5)

    raise RagError(
        "No se pudo iniciar Ollama automaticamente. "
        f"Revisa el log en {OLLAMA_LOG}"
    )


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


@lru_cache(maxsize=8)
def pdf_to_pages_cached(pdf_path_str: str) -> tuple[str, ...]:
    return tuple(pdf_to_pages(Path(pdf_path_str)))


def pdf_to_pages(pdf_path: Path) -> list[str]:
    command = ["pdftotext", "-layout", "-enc", "UTF-8", str(pdf_path), "-"]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    raw_text = result.stdout
    pages = raw_text.split("\f")
    return [normalize_text(page) for page in pages if normalize_text(page)]


def normalize_text(text: str) -> str:
    lines = [line.strip() for line in text.splitlines()]
    cleaned = "\n".join(line for line in lines if line)
    return cleaned.strip()


def chunk_pages(
    source_file: str,
    pages: list[str],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[tuple[int, int, int, str]]:
    chunks: list[tuple[int, int, int, str]] = []
    current_text = ""
    current_start_page = 1
    chunk_index = 0

    for page_number, page_text in enumerate(pages, start=1):
        candidate = f"{current_text}\n\n{page_text}".strip() if current_text else page_text
        if not current_text:
            current_start_page = page_number

        if len(candidate) <= chunk_size:
            current_text = candidate
            continue

        if current_text:
            chunks.append(
                (chunk_index, current_start_page, page_number - 1, current_text)
            )
            chunk_index += 1

            overlap_text = current_text[-overlap:] if overlap > 0 else ""
            current_text = f"{overlap_text}\n\n{page_text}".strip()
            current_start_page = max(page_number - 1, 1)
        else:
            partials = split_long_text(page_text, chunk_size, overlap)
            for partial in partials[:-1]:
                chunks.append((chunk_index, page_number, page_number, partial))
                chunk_index += 1
            current_text = partials[-1]
            current_start_page = page_number

    if current_text:
        chunks.append((chunk_index, current_start_page, len(pages), current_text))

    return [
        (chunk_idx, page_start, page_end, text)
        for chunk_idx, page_start, page_end, text in chunks
        if text.strip()
    ]


def split_long_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            paragraph_break = text.rfind("\n\n", start, end)
            if paragraph_break != -1 and paragraph_break > start + (chunk_size // 2):
                end = paragraph_break
            else:
                line_break = text.rfind("\n", start, end)
                if line_break != -1 and line_break > start + (chunk_size // 2):
                    end = line_break
                else:
                    sentence_break = max(
                        text.rfind(". ", start, end),
                        text.rfind("; ", start, end),
                    )
                    if sentence_break != -1 and sentence_break > start + (chunk_size // 2):
                        end = sentence_break + 1
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        start = max(end - overlap, start + 1)
    return [chunk for chunk in chunks if chunk]


def ollama_request(path: str, payload: dict) -> dict:
    if not ollama_is_available():
        start_ollama_server()

    body = json.dumps(payload).encode("utf-8")
    request = Request(
        f"{OLLAMA_HOST}{path}",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request) as response:
            return json.load(response)
    except HTTPError as exc:
        message = exc.read().decode("utf-8", errors="ignore")
        if "model" in message.lower():
            raise RagError(
                "Ollama no encuentra el modelo solicitado. "
                "Si falta el modelo de embeddings, ejecuta: "
                f"ollama pull {DEFAULT_LOCAL_EMBED_MODEL}"
            ) from exc
        raise RagError(f"Error HTTP de Ollama: {exc.code} {exc.reason}") from exc
    except URLError as exc:
        raise RagError(
            f"No se pudo conectar con Ollama en {OLLAMA_HOST}"
        ) from exc


def ollama_stream(path: str, payload: dict) -> Iterator[dict]:
    if not ollama_is_available():
        start_ollama_server()

    body = json.dumps(payload).encode("utf-8")
    request = Request(
        f"{OLLAMA_HOST}{path}",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8").strip()
                if line:
                    yield json.loads(line)
    except HTTPError as exc:
        message = exc.read().decode("utf-8", errors="ignore")
        raise RagError(f"Error HTTP de Ollama: {exc.code} {exc.reason}. {message}") from exc
    except URLError as exc:
        raise RagError(f"No se pudo conectar con Ollama en {OLLAMA_HOST}") from exc


def embed_texts(
    texts: list[str],
    model: str = DEFAULT_EMBED_MODEL,
    task_type: str | None = None,
) -> list[list[float]]:
    if not texts:
        return []
    resolved_model = resolve_embedding_model(model)
    if is_google_embedding_model(resolved_model):
        return google_embed_texts(texts, model=resolved_model, task_type=task_type)

    input_value: str | list[str] = texts[0] if len(texts) == 1 else texts
    data = ollama_request("/api/embed", {"model": resolved_model, "input": input_value})
    embeddings = data.get("embeddings", [])
    if not embeddings and "embedding" in data:
        embeddings = [data["embedding"]]
    if not embeddings:
        raise RagError("Ollama no devolvio embeddings.")
    if len(embeddings) != len(texts):
        raise RagError(
            "Ollama devolvio un numero inesperado de embeddings "
            f"({len(embeddings)} para {len(texts)} textos)."
        )
    return embeddings


def embed_text(
    text: str,
    model: str = DEFAULT_EMBED_MODEL,
    task_type: str | None = None,
) -> list[float]:
    return embed_texts([text], model=model, task_type=task_type)[0]


def is_google_embedding_model(model: str) -> bool:
    candidate = model.strip()
    if not candidate or is_auto_embedding_model(candidate):
        return False
    if candidate.startswith(GOOGLE_EMBED_PREFIX) or candidate.startswith("models/"):
        return True
    normalized = normalize_google_embedding_model(candidate)
    return normalized in GOOGLE_EMBEDDING_MODELS


def normalize_google_embedding_model(model: str) -> str:
    normalized = model.strip()
    if normalized.startswith(GOOGLE_EMBED_PREFIX):
        normalized = normalized.removeprefix(GOOGLE_EMBED_PREFIX)
    if normalized.startswith("models/"):
        normalized = normalized.removeprefix("models/")
    return normalized


def google_embed_texts(
    texts: list[str],
    model: str,
    task_type: str | None = None,
) -> list[list[float]]:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RagError(
            "Falta GEMINI_API_KEY para usar embeddings de Google. "
            "Define la variable y reindexa con el mismo modelo."
        )

    model_id = normalize_google_embedding_model(model)
    requests = []
    for text in texts:
        item = {
            "model": f"models/{model_id}",
            "content": {"parts": [{"text": text}]},
        }
        if task_type:
            item["taskType"] = task_type
        if task_type == "RETRIEVAL_DOCUMENT":
            item["title"] = "NBA RAG document chunk"
        requests.append(item)

    body = json.dumps({"requests": requests}).encode("utf-8")
    request = Request(
        f"{GEMINI_API_BASE}/models/{model_id}:batchEmbedContents",
        data=body,
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    try:
        with urlopen(request) as response:
            data = json.load(response)
    except HTTPError as exc:
        message = exc.read().decode("utf-8", errors="ignore")
        raise RagError(
            f"Error HTTP de Gemini embeddings: {exc.code} {exc.reason}. {message}"
        ) from exc
    except URLError as exc:
        raise RagError("No se pudo conectar con Gemini embeddings.") from exc

    embeddings = data.get("embeddings", [])
    values = [
        embedding.get("values")
        for embedding in embeddings
        if isinstance(embedding, dict) and isinstance(embedding.get("values"), list)
    ]
    if len(values) != len(texts):
        raise RagError(
            "Gemini devolvio un numero inesperado de embeddings "
            f"({len(values)} para {len(texts)} textos)."
        )
    return values


def retrieve_context(
    question: str,
    top_k: int = 4,
    source: str = "auto",
    embedding_model: str = DEFAULT_EMBED_MODEL,
    max_chunk_chars: int = 450,
    db_path: Path = DB_PATH,
    use_cache: bool = True,
) -> RetrievalResult:
    if top_k <= 0:
        raise RagError("top_k debe ser mayor que cero.")
    if max_chunk_chars <= 0:
        raise RagError("max_chunk_chars debe ser mayor que cero.")
    if source not in {"auto", "rules", "cba"}:
        raise RagError("source debe ser auto, rules o cba.")

    chunks = fetch_query_chunks(db_path) if use_cache else fetch_all_chunks(db_path)
    if not chunks:
        raise RagError("No hay chunks indexados. Ejecuta primero scripts/ingest_docs.py.")
    resolved_embedding_model = resolve_embedding_model(
        embedding_model,
        db_path=db_path,
        prefer_indexed=True,
    )
    ensure_embedding_model_matches_index(resolved_embedding_model, db_path)

    source_preference = detect_source_preference(question) if source == "auto" else source
    retrieval_question = build_retrieval_query(question, source_preference)
    question_embedding = embed_text(
        retrieval_question,
        model=resolved_embedding_model,
        task_type="RETRIEVAL_QUERY",
    )
    selected = rank_chunks(
        question=retrieval_question,
        question_embedding=question_embedding,
        chunks=chunks,
        top_k=top_k,
        source_preference=source_preference,
    )

    definition_context = find_definition_context(
        question=question,
        source_preference=source_preference,
        max_chars=max(max_chunk_chars * 2, 700),
    )
    if definition_context:
        selected = [definition_context, *selected]

    deduped_selected = []
    for chunk in selected:
        if any(chunks_too_similar(chunk, existing) for existing in deduped_selected):
            continue
        deduped_selected.append(chunk)

    return RetrievalResult(
        source_preference=source_preference,
        retrieval_question=retrieval_question,
        contexts=deduped_selected[:top_k],
        total_chunks=len(chunks),
    )


def ensure_embedding_model_matches_index(
    embedding_model: str,
    db_path: Path = DB_PATH,
) -> None:
    states = fetch_document_states(db_path)
    if not states:
        return

    indexed_models = {
        normalize_model_identity(state.embedding_model)
        for state in states.values()
    }
    selected_model = normalize_model_identity(
        resolve_embedding_model(
            embedding_model,
            db_path=db_path,
            prefer_indexed=True,
        )
    )
    if indexed_models == {selected_model}:
        return

    indexed_label = ", ".join(sorted(indexed_models))
    raise RagError(
        "El indice esta creado con embeddings "
        f"{indexed_label}, pero la consulta usa {selected_model}. "
        "Reindexa antes de cambiar el modelo: "
        f"python3 scripts/ingest_docs.py --reset --embedding-model {embedding_model}"
    )


def normalize_model_identity(model: str) -> str:
    normalized = model.strip()
    if is_auto_embedding_model(normalized):
        return normalized.lower()
    if is_google_embedding_model(normalized):
        return f"{GOOGLE_EMBED_PREFIX}{normalize_google_embedding_model(normalized)}"
    return normalized.removesuffix(":latest")


def answer_with_context(
    question: str,
    contexts: list[ChunkRecord],
    model: str = DEFAULT_CHAT_MODEL,
    max_chunk_chars: int = 450,
    retrieval_question: str | None = None,
) -> str:
    context_blocks = []
    for idx, chunk in enumerate(contexts, start=1):
        context_blocks.append(
            f"[Fuente {idx}] {chunk.source_file}, paginas {chunk.page_start}-{chunk.page_end}\n"
            f"{compress_chunk_for_question(question, chunk.content, max_chunk_chars)}"
        )

    prompt = build_answer_prompt(question, context_blocks, retrieval_question)
    data = ollama_request(
        "/api/generate",
        {"model": model, "prompt": prompt, "stream": False, "options": FAST_GENERATION_OPTIONS},
    )
    return ensure_source_citations(data["response"].strip(), len(contexts))


def answer_with_context_stream(
    question: str,
    contexts: list[ChunkRecord],
    model: str = DEFAULT_CHAT_MODEL,
    max_chunk_chars: int = 450,
    retrieval_question: str | None = None,
) -> Iterator[str]:
    context_blocks = []
    for idx, chunk in enumerate(contexts, start=1):
        context_blocks.append(
            f"[Fuente {idx}] {chunk.source_file}, paginas {chunk.page_start}-{chunk.page_end}\n"
            f"{compress_chunk_for_question(question, chunk.content, max_chunk_chars)}"
        )

    prompt = build_answer_prompt(question, context_blocks, retrieval_question)
    answer_parts = []
    for payload in ollama_stream(
        "/api/generate",
        {"model": model, "prompt": prompt, "stream": True, "options": FAST_GENERATION_OPTIONS},
    ):
        token = payload.get("response", "")
        if token:
            answer_parts.append(token)
            yield token
    suffix = citation_suffix_if_missing("".join(answer_parts), len(contexts))
    if suffix:
        yield suffix


def ensure_source_citations(answer: str, source_count: int) -> str:
    suffix = citation_suffix_if_missing(answer, source_count)
    if not suffix:
        return answer
    return f"{answer}{suffix}".strip()


def citation_suffix_if_missing(answer: str, source_count: int) -> str:
    if source_count <= 0 or re.search(r"\[Fuente\s+\d+\]", answer, flags=re.IGNORECASE):
        return ""
    return "\n\nFuentes: [Fuente 1]"


def build_answer_prompt(
    question: str,
    context_blocks: list[str],
    retrieval_question: str | None = None,
) -> str:
    language_instruction = (
        "Responde en espanol. "
        if looks_like_spanish(question)
        else "Answer in the same language as the question. "
    )
    normalization_note = ""
    if retrieval_question and retrieval_question.strip() != question.strip():
        normalization_note = (
            f"Consulta normalizada para recuperar contexto: {retrieval_question}\n\n"
        )
    equivalence_note = build_equivalence_note(question)
    context_prefix = ""
    if equivalence_note:
        context_prefix = f"Nota de normalizacion: {equivalence_note.strip()}\n\n"
    return (
        "Responde solo con base en el contexto proporcionado. "
        "Si la respuesta no aparece claramente en el contexto, dilo de forma explicita. "
        f"{language_instruction}"
        "Si la pregunta usa un termino en espanol y el contexto usa el equivalente en ingles, "
        "tratalos como el mismo concepto. "
        "No exijas coincidencia literal entre las palabras de la pregunta y las del contexto. "
        "Si el contexto contiene el termino equivalente o describe la misma regla, eso cuenta "
        "como evidencia explicita suficiente para responder. "
        "No digas que falta informacion solo porque el documento use un termino equivalente. "
        "Termina siempre con una linea de fuentes usando exactamente el formato "
        "Fuentes: [Fuente N].\n\n"
        f"{normalization_note}{equivalence_note}"
        f"Contexto:\n\n{context_prefix}{'\n\n'.join(context_blocks)}\n\n"
        f"Pregunta original: {question}\n"
        f"Pregunta normalizada: {retrieval_question or question}"
    )


def looks_like_spanish(text: str) -> bool:
    lowered = text.lower()
    markers = ("¿", "qué", "que ", "cuál", "regla", "pasos", "falta", "salario")
    return any(marker in lowered for marker in markers)


def build_equivalence_note(question: str) -> str:
    source_preference = detect_source_preference(question)
    target = extract_definition_target(question)
    if not target:
        return ""
    variants = definition_target_variants(target, source_preference)
    normalized_target = sanitize_definition_target(target)
    alternate_variants = [variant for variant in variants if variant.lower() != normalized_target.lower()]
    if not alternate_variants:
        return ""
    joined = ", ".join(alternate_variants[:4])
    return (
        "Equivalencia terminologica obligatoria para esta pregunta: "
        f"trata '{normalized_target}' y {joined} como el mismo concepto en el documento. "
        f"Si el contexto habla de {joined}, responde la pregunta sobre '{normalized_target}'.\n\n"
    )


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


def informative_tokens(text: str) -> set[str]:
    return {token for token in tokenize(text) if token not in STOPWORDS and len(token) > 2}


def compress_chunk_for_question(question: str, content: str, max_chars: int) -> str:
    compact = content.replace("\n", " ").strip()
    if len(compact) <= max_chars:
        return compact

    lowered_content = compact.lower()
    target = extract_definition_target(question)
    if target:
        definition_patterns = definition_patterns_for_question(
            question, detect_source_preference(question)
        )
        for pattern in definition_patterns:
            position = lowered_content.find(pattern.lower())
            if position != -1:
                start = position
                end = min(len(compact), position + max_chars)
                snippet = compact[start:end].strip()
                if start > 0:
                    snippet = "..." + snippet
                if end < len(compact):
                    snippet = snippet + "..."
                return snippet

    question_tokens = sorted(informative_tokens(question), key=len, reverse=True)

    for token in question_tokens:
        position = lowered_content.find(token.lower())
        if position != -1:
            start = max(0, position - (max_chars // 2))
            end = min(len(compact), start + max_chars)
            snippet = compact[start:end].strip()
            if start > 0:
                snippet = "..." + snippet
            if end < len(compact):
                snippet = snippet + "..."
            return snippet

    return compact[:max_chars].strip() + "..."


def find_definition_context(
    question: str,
    source_preference: str | None = None,
    max_chars: int = 900,
) -> ChunkRecord | None:
    target = extract_definition_target(question)
    if not target:
        return None
    target_variants = definition_target_variants(target, source_preference)

    candidate_pdfs = list(candidate_source_files(source_preference))
    if not candidate_pdfs:
        candidate_pdfs = sorted(DOCS_DIR.glob("*.pdf"))

    best_match: tuple[float, ChunkRecord] | None = None
    for pdf_path in candidate_pdfs:
        pages = pdf_to_pages_cached(str(pdf_path))
        for page_index, page_text in enumerate(pages):
            window_text, score, page_end = definition_window_for_variants(
                target_variants=target_variants,
                pages=pages,
                page_index=page_index,
                max_chars=max_chars,
            )
            if not window_text or score <= 0:
                continue
            record = ChunkRecord(
                source_file=pdf_path.name,
                page_start=page_index + 1,
                page_end=page_end,
                chunk_index=-1,
                content=window_text,
                embedding=[],
            )
            if best_match is None or score > best_match[0]:
                best_match = (score, record)

    if best_match is None:
        return None
    return best_match[1]


def candidate_source_files(source_preference: str | None) -> Iterator[Path]:
    pdf_files = sorted(DOCS_DIR.glob("*.pdf"))
    for pdf_path in pdf_files:
        name = pdf_path.name.lower()
        if source_preference == "cba" and "cba" in name:
            yield pdf_path
        elif source_preference == "rules" and ("playing-rules" in name or "rules" in name):
            yield pdf_path
        elif source_preference is None:
            yield pdf_path


def definition_window_for_variants(
    target_variants: list[str],
    pages: tuple[str, ...],
    page_index: int,
    max_chars: int,
) -> tuple[str | None, float, int]:
    page_text = pages[page_index]
    combined = page_text
    page_end = page_index + 1
    if page_index + 1 < len(pages):
        combined = f"{page_text}\n\n{pages[page_index + 1]}"
        page_end = page_index + 2

    lowered = combined.lower()
    best_position = -1
    best_score = 0.0

    for variant in target_variants:
        for pattern in definition_patterns_for_target(variant):
            position = lowered.find(pattern.lower())
            if position != -1 and best_score < 8.0:
                best_position = position
                best_score = 8.0

        target_tokens = [token for token in tokenize(variant) if token not in STOPWORDS]
        phrase_position = lowered.find(variant.lower())
        if phrase_position != -1:
            vicinity = lowered[max(0, phrase_position - 80): phrase_position + 180]
            score = 3.5
            if "means" in vicinity:
                score += 2.0
            if "required to pay a tax" in vicinity:
                score += 4.0
            if "exceeds the tax level" in vicinity:
                score += 2.0
            if '"' in vicinity or "“" in vicinity or "”" in vicinity:
                score += 1.0
            if score > best_score:
                best_position = phrase_position
                best_score = score

        if target_tokens:
            token_positions = [lowered.find(token) for token in target_tokens]
            if all(position != -1 for position in token_positions) and best_score < 2.0:
                best_position = min(token_positions)
                best_score = 2.0

    if best_position == -1 or best_score <= 0:
        return None, 0.0, page_end

    if best_score >= 8.0:
        start = best_position
    else:
        start = max(0, best_position - 140)
    end = min(len(combined), best_position + max_chars)
    snippet = combined[start:end].strip()
    if start > 0:
        snippet = "..." + snippet
    if end < len(combined):
        snippet = snippet + "..."
    return snippet, best_score, page_end


def detect_source_preference(question: str) -> str | None:
    lowered = question.lower()
    if any(term in lowered for term in RULES_HINT_TERMS):
        return "rules"
    if any(term in lowered for term in CBA_HINT_TERMS):
        return "cba"
    return None


def build_retrieval_query(question: str, source_preference: str | None = None) -> str:
    expanded_terms: list[str] = []
    lowered = question.lower()

    for term, aliases in RETRIEVAL_TERM_ALIASES.items():
        if term in lowered:
            expanded_terms.extend(aliases)

    target = extract_definition_target(question)
    if target:
        expanded_terms.extend(definition_target_variants(target, source_preference))

    seen: set[str] = set()
    deduped_terms: list[str] = []
    for term in expanded_terms:
        normalized = term.lower().strip()
        if normalized and normalized not in lowered and normalized not in seen:
            seen.add(normalized)
            deduped_terms.append(term)

    if not deduped_terms:
        return question
    return f"{question} {' '.join(deduped_terms)}"


def source_matches(chunk: ChunkRecord, source_preference: str | None) -> bool:
    if source_preference == "rules":
        return "playing-rules" in chunk.source_file.lower() or "rules" in chunk.source_file.lower()
    if source_preference == "cba":
        return "cba" in chunk.source_file.lower()
    return True


def lexical_overlap_score(question: str, content: str) -> float:
    question_tokens = informative_tokens(question)
    content_tokens = informative_tokens(content)
    if not question_tokens or not content_tokens:
        return 0.0
    shared = question_tokens & content_tokens
    exact_phrase_bonus = 0.0
    lowered_question = question.lower()
    lowered_content = content.lower()
    for phrase in (
        "traveling violation",
        "travelling violation",
        "pivot foot",
        "double dribble",
        "salary cap",
        "luxury tax",
    ):
        if phrase in lowered_question and phrase in lowered_content:
            exact_phrase_bonus += 1.0

    term_bonus = 0.0
    for term in question_tokens:
        if term in lowered_content:
            term_bonus += 0.2

    return (len(shared) / len(question_tokens)) + exact_phrase_bonus + term_bonus


def extract_definition_target(question: str) -> str | None:
    patterns = [
        r"¿?\s*what are (?:the )?(.+?)\??$",
        r"¿?\s*what is (?:the )?(.+?)\??$",
        r"¿?\s*what is (?:an?|the )?(.+?)\??$",
        r"¿?\s*what does (?:the )?(.+?) mean\??$",
        r"¿?\s*according to (?:the )?cba, what are (?:the )?(.+?)\??$",
        r"¿?\s*according to (?:the )?cba, what is (?:the )?(.+?)\??$",
        r"¿?\s*according to (?:the )?nba playing rules, what is (?:the )?(.+?)\??$",
        r"¿?\s*qu[eé]\s+son\s+(.+?)\??$",
        r"¿?\s*qu[eé]\s+es\s+(.+?)\??$",
        r"¿?\s*qu[eé]\s+significa\s+(.+?)\??$",
        r"¿?\s*cu[aá]l\s+es\s+(.+?)\??$",
        r"what are (?:the )?(.+?)\??$",
        r"what is (?:the )?(.+?)\??$",
        r"what is (?:an?|the )?(.+?)\??$",
        r"what does (?:the )?(.+?) mean\??$",
        r"according to (?:the )?cba, what are (?:the )?(.+?)\??$",
        r"according to (?:the )?cba, what is (?:the )?(.+?)\??$",
        r"according to (?:the )?nba playing rules, what is (?:the )?(.+?)\??$",
        r"que son (.+?)\??$",
        r"que es (.+?)\??$",
        r"que significa (.+?)\??$",
    ]
    lowered = question.lower().strip()
    for pattern in patterns:
        match = re.search(pattern, lowered)
        if match:
            target = sanitize_definition_target(match.group(1))
            if target:
                return target

    # Fallback for free-form prompts like:
    # "Que dice el CBA sobre el salary cap?"
    explicit_terms: set[str] = set(CBA_DEFINITION_ALIASES) | set(RULES_DEFINITION_ALIASES)
    for aliases in CBA_DEFINITION_ALIASES.values():
        explicit_terms.update(alias.lower() for alias in aliases)
    for aliases in RULES_DEFINITION_ALIASES.values():
        explicit_terms.update(alias.lower() for alias in aliases)

    matched_terms = [
        term for term in explicit_terms
        if term and term in lowered
    ]
    if matched_terms:
        best = max(matched_terms, key=len)
        return sanitize_definition_target(best)
    return None


def sanitize_definition_target(target: str) -> str:
    cleaned = target.strip(" ?\"'")
    cleaned = re.sub(r"\(([^)]*)\)", "", cleaned).strip()
    cleaned = re.sub(r"^(el|la|los|las|un|una|the|a|an)\s+", "", cleaned, flags=re.IGNORECASE)
    trailing_noise_patterns = [
        r"\s+in the nba$",
        r"\s+in nba$",
        r"\s+under the cba$",
        r"\s+according to the cba$",
        r"\s+in the cba$",
        r"\s+in nba rules$",
        r"\s+in the nba rules$",
        r"\s+according to the nba playing rules$",
        r"\s+de los equipos$",
        r"\s+de equipos$",
        r"\s+de un equipo$",
        r"\s+de cada equipo$",
        r"\s+para los equipos$",
        r"\s+para un equipo$",
        r"\s+en la nba$",
        r"\s+en nba$",
        r"\s+seg[uú]n el cba$",
        r"\s+seg[uú]n las normas de la nba$",
        r"\s+seg[uú]n las reglas de la nba$",
    ]
    for pattern in trailing_noise_patterns:
        cleaned = re.sub(pattern, "", cleaned).strip()
    return cleaned


def definition_pattern_score(question: str, content: str) -> float:
    target = extract_definition_target(question)
    if not target:
        return 0.0

    lowered_content = content.lower()
    score = 0.0

    patterns = definition_patterns_for_question(
        question, detect_source_preference(question)
    )
    for pattern in patterns:
        if pattern in lowered_content:
            score += 4.5

    target_tokens = [
        token for token in tokenize(target) if token not in STOPWORDS
    ]
    if target_tokens and all(token in lowered_content for token in target_tokens):
            score += 0.8

    return score


def definition_patterns_for_target(target: str) -> list[str]:
    normalized_target = target.strip().strip('"')
    return [
        f'"{normalized_target}" means',
        f"“{normalized_target}” means",
        f"{normalized_target} means",
        f"the term {normalized_target}",
        f"({normalized_target}) means",
    ]


def definition_patterns_for_question(
    question: str, source_preference: str | None
) -> list[str]:
    target = extract_definition_target(question)
    if not target:
        return []
    patterns: list[str] = []
    seen: set[str] = set()
    for variant in definition_target_variants(target, source_preference):
        for pattern in definition_patterns_for_target(variant):
            lowered = pattern.lower()
            if lowered not in seen:
                seen.add(lowered)
                patterns.append(pattern)
    return patterns


def definition_target_variants(
    target: str, source_preference: str | None = None
) -> list[str]:
    normalized = target.strip().strip('"').lower()
    variants = [normalized]
    alias_map = {}
    if source_preference == "cba":
        alias_map = CBA_DEFINITION_ALIASES
    elif source_preference == "rules":
        alias_map = RULES_DEFINITION_ALIASES
    else:
        alias_map = CBA_DEFINITION_ALIASES | RULES_DEFINITION_ALIASES

    for alias in alias_map.get(normalized, []):
        if alias.lower() not in variants:
            variants.append(alias.lower())
    return variants


def rank_chunks(
    question: str,
    question_embedding: list[float],
    chunks: list[ChunkRecord],
    top_k: int,
    source_preference: str | None = None,
) -> list[ChunkRecord]:
    filtered_chunks = [
        chunk for chunk in chunks if source_matches(chunk, source_preference)
    ]
    candidate_chunks = filtered_chunks or chunks

    def score(chunk: ChunkRecord) -> float:
        semantic = cosine_similarity(question_embedding, chunk.embedding)
        lexical = lexical_overlap_score(question, chunk.content)
        definition = definition_pattern_score(question, chunk.content)
        source_bonus = 0.15 if source_matches(chunk, source_preference) and source_preference else 0.0
        return semantic + (0.8 * lexical) + definition + source_bonus

    ranked = sorted(candidate_chunks, key=score, reverse=True)
    selected: list[ChunkRecord] = []
    for candidate in ranked:
        if any(chunks_too_similar(candidate, existing) for existing in selected):
            continue
        selected.append(candidate)
        if len(selected) >= top_k:
            break
    return selected


def chunks_too_similar(left: ChunkRecord, right: ChunkRecord) -> bool:
    if left.source_file != right.source_file:
        return False
    if left.page_start <= right.page_end and right.page_start <= left.page_end:
        return True
    left_tokens = informative_tokens(left.content)
    right_tokens = informative_tokens(right.content)
    if not left_tokens or not right_tokens:
        return False
    overlap_ratio = len(left_tokens & right_tokens) / max(
        1, min(len(left_tokens), len(right_tokens))
    )
    return overlap_ratio >= 0.85
