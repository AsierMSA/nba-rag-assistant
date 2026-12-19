"""API FastAPI y UI web local para consultar el RAG NBA."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
import uuid
from collections.abc import Iterator
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag_core import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBED_MODEL,
    INDEX_VERSION,
    QDRANT_COLLECTION,
    QDRANT_URL,
    ChunkRecord,
    RagError,
    answer_with_context_stream,
    chunk_pages,
    compress_chunk_for_question,
    delete_user_document_fts,
    document_to_pages,
    embed_texts,
    estimate_query_impact,
    impact_assumptions,
    index_stats,
    local_acceleration_status,
    model_catalog,
    ollama_runtime_config,
    qdrant_count,
    qdrant_delete_source_versions,
    qdrant_delete_sources,
    qdrant_ensure_payload_indexes,
    qdrant_is_available,
    qdrant_source_stats,
    qdrant_source_version_exists,
    qdrant_upsert_chunks,
    resolve_vector_backend,
    resolve_embedding_model,
    response_profile_catalog,
    retrieve_context,
    upsert_user_chunks_fts,
    user_document_fts_exists,
)
from ragcore.config import PROJECT_ROOT
from ragcore.nba_tools import (
    deterministic_api_answer,
    maybe_fetch_nba_api,
    nba_api_results_to_dict,
    nba_api_results_to_prompt,
    normalize_query,
)
from ragcore.qdrant_runtime import ManagedQdrant, QDRANT_LOG, QDRANT_STORAGE

WEB_DIR = PROJECT_ROOT / "web"
UPLOAD_DIR = PROJECT_ROOT / "data" / "uploads"

STATUS_CACHE_SECONDS = 3.0
MAX_CONVERSATION_MESSAGES = 6
MAX_CONVERSATION_CHARS = 900
MAX_UPLOAD_BYTES = 15 * 1024 * 1024
MAX_UPLOAD_FILES = 10
UPLOAD_READ_BYTES = 1024 * 1024
UPLOAD_BATCH_SIZE = 32
SUPPORTED_UPLOAD_SUFFIXES = {".pdf", ".txt", ".md", ".markdown", ".docx"}
_STATUS_CACHE: tuple[float, dict] | None = None
_MANAGED_QDRANT: ManagedQdrant | None = None


class ConversationMessage(BaseModel):
    """Turno breve de conversacion enviado por la UI para resolver referencias."""

    role: str = Field(default="", max_length=20)
    content: str = Field(default="", max_length=3000)


class AskRequest(BaseModel):
    """Payload validado automaticamente por FastAPI/Pydantic."""

    question: str = Field(default="", min_length=0, max_length=4000)
    conversation_history: list[ConversationMessage] = Field(default_factory=list, alias="conversationHistory")
    mode: str = Field(default="answer")
    response_profile: str = Field(default="normal", alias="responseProfile")
    source: str = Field(default="auto")
    source_file: str | None = Field(default=None, alias="sourceFile", max_length=260)
    top_k: int | None = Field(default=None, alias="topK")
    max_chunk_chars: int | None = Field(default=None, alias="maxChunkChars")
    max_predict: int | None = Field(default=None, alias="maxPredict")
    num_ctx: int | None = Field(default=None, alias="numCtx")
    temperature: float | None = Field(default=None)
    model: str | None = Field(default=None)
    embedding_model: str | None = Field(default=None, alias="embeddingModel")
    use_mmr: bool = Field(default=True, alias="useMMR")
    enable_rerank: bool | None = Field(default=None, alias="enableRerank")
    mmr_lambda: float | None = Field(default=None, alias="mmrLambda")
    rerank_model: str | None = Field(default=None, alias="rerankModel")


def start_qdrant_for_web() -> ManagedQdrant:
    managed_qdrant = ManagedQdrant(qdrant_is_available)
    was_available = qdrant_is_available(timeout=0.2)
    if managed_qdrant.start():
        if was_available:
            print(f"Qdrant disponible en {QDRANT_URL}")
        else:
            print(
                f"Qdrant arrancado en {QDRANT_URL} "
                f"(storage={QDRANT_STORAGE}, log={QDRANT_LOG})"
            )
        try:
            qdrant_ensure_payload_indexes(collection=QDRANT_COLLECTION)
        except Exception as exc:  # noqa: BLE001
            print(f"No se pudieron preparar indices Qdrant: {exc}")
    else:
        print(
            f"Qdrant no esta disponible en {QDRANT_URL}. "
            "La API seguira usando SQLite si existe indice local."
        )
    return managed_qdrant


@asynccontextmanager
async def lifespan(_: FastAPI):
    global _MANAGED_QDRANT
    _MANAGED_QDRANT = start_qdrant_for_web()
    try:
        yield
    finally:
        if _MANAGED_QDRANT:
            _MANAGED_QDRANT.stop()


app = FastAPI(
    title="NBA RAG Assistant API",
    description=(
        "API para consultar un asistente RAG sobre normativa NBA, CBA y datos "
        "vivos de NBA Stats."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

if (WEB_DIR / "static").exists():
    app.mount("/static", StaticFiles(directory=WEB_DIR / "static"), name="static")


def runtime_status() -> dict:
    global _STATUS_CACHE
    now = time.monotonic()
    if _STATUS_CACHE and now - _STATUS_CACHE[0] <= STATUS_CACHE_SECONDS:
        return dict(_STATUS_CACHE[1])

    status = index_stats()
    qdrant_available = qdrant_is_available(timeout=0.2)
    status.update(
        {
            "vector_backend": resolve_vector_backend(),
            "qdrant_available": qdrant_available,
            "qdrant_url": QDRANT_URL,
            "qdrant_collection": QDRANT_COLLECTION,
            "qdrant_count": None,
            "qdrant_sources": [],
            "ollama_runtime": ollama_runtime_config(),
            "acceleration": local_acceleration_status(),
            "impact_assumptions": impact_assumptions(),
        }
    )
    if qdrant_available:
        try:
            status["qdrant_count"] = qdrant_count(collection=QDRANT_COLLECTION)
            status["qdrant_sources"] = qdrant_source_stats(collection=QDRANT_COLLECTION)
        except Exception:
            status["qdrant_count"] = None
            status["qdrant_sources"] = []
    _STATUS_CACHE = (now, dict(status))
    return status


def invalidate_status_cache() -> None:
    global _STATUS_CACHE
    _STATUS_CACHE = None


def bounded_int(value: object, default: int, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, parsed))


def bounded_float(value: object, default: float, minimum: float, maximum: float) -> float:
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, parsed))


def chunk_to_dict(index: int, question: str, chunk, max_chars: int) -> dict:
    return {
        "index": index,
        "source_file": chunk.source_file,
        "page_start": chunk.page_start,
        "page_end": chunk.page_end,
        "preview": compress_chunk_for_question(question, chunk.content, max_chars),
    }


def user_document_requested(question: str) -> bool:
    lowered = normalize_query(question)
    if any(term in lowered for term in ("cba", "reglamento nba", "playing rules", "convenio colectivo")):
        return False
    user_doc_terms = (
        "documento subido",
        "documentos subidos",
        "documentos propios",
        "archivo subido",
        "archivos subidos",
        "pdf subido",
        "mi documento",
        "mis documentos",
        "mi archivo",
        "el documento que subi",
        "el documento que subí",
        "lo que he subido",
        "lo que subi",
        "lo que subí",
        "este documento",
        "este pdf",
        "este archivo",
        "archivo adjunto",
        "documento adjunto",
        "segun el pdf",
        "según el pdf",
        "segun el archivo",
        "según el archivo",
        "en el pdf",
        "en el archivo",
        "el docx",
        "uploaded document",
        "my document",
        "my file",
        "attached file",
        "attached pdf",
    )
    return any(term in lowered for term in user_doc_terms)


def safe_user_source_file(source_file: str) -> str:
    candidate = (source_file or "").strip()
    if not candidate.startswith("user/"):
        raise RagError("Solo se pueden gestionar documentos propios (prefijo user/).")
    name = candidate.removeprefix("user/")
    if not name or "/" in name or "\\" in name or ".." in name:
        raise RagError("Nombre de documento propio no valido.")
    return f"user/{name}"


def safe_upload_name(filename: str) -> str:
    candidate = Path(filename or "documento.txt").name
    stem = re.sub(r"[^A-Za-z0-9._-]+", "_", candidate).strip("._")
    return stem[:120] or "documento.txt"


def text_pages_from_upload(path: Path) -> list[str]:
    try:
        return document_to_pages(path)
    except RuntimeError as exc:
        raise RagError(str(exc)) from exc


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(UPLOAD_READ_BYTES), b""):
            digest.update(block)
    return digest.hexdigest()


def index_user_document(
    path: Path,
    embedding_model: str,
    *,
    filename: str | None = None,
    content_sha256: str | None = None,
) -> dict:
    if not qdrant_is_available(timeout=0.6):
        raise RagError(
            f"Qdrant no esta disponible en {QDRANT_URL}. "
            "Arranca la API de nuevo o levanta Qdrant antes de subir documentos."
        )

    document_name = safe_upload_name(filename or path.name)
    source_file = f"user/{document_name}"
    document_hash = content_sha256 or file_sha256(path)
    resolved_embedding_model = resolve_embedding_model(embedding_model)
    version_material = "|".join(
        (
            document_hash,
            resolved_embedding_model,
            str(INDEX_VERSION),
            str(DEFAULT_CHUNK_SIZE),
            str(DEFAULT_CHUNK_OVERLAP),
        )
    )
    document_version = "index:" + hashlib.sha256(
        version_material.encode("utf-8")
    ).hexdigest()
    pages = text_pages_from_upload(path)
    if not pages:
        raise RagError("No pude extraer texto util del documento.")

    chunk_tuples = chunk_pages(
        source_file,
        pages,
        chunk_size=DEFAULT_CHUNK_SIZE,
        overlap=DEFAULT_CHUNK_OVERLAP,
    )
    if not chunk_tuples:
        raise RagError("El documento no genero chunks indexables.")

    if qdrant_source_version_exists(
        source_file,
        document_version,
        resolved_embedding_model,
        collection=QDRANT_COLLECTION,
        index_version=INDEX_VERSION,
        chunk_size=DEFAULT_CHUNK_SIZE,
        chunk_overlap=DEFAULT_CHUNK_OVERLAP,
        expected_chunks=len(chunk_tuples),
    ):
        try:
            if not user_document_fts_exists(source_file, document_version=document_version):
                fts_chunks = [
                    ChunkRecord(
                        source_file=source_file,
                        page_start=page_start,
                        page_end=page_end,
                        chunk_index=chunk_index,
                        content=content,
                        embedding=[],
                    )
                    for chunk_index, page_start, page_end, content in chunk_tuples
                ]
                upsert_user_chunks_fts(
                    source_file,
                    fts_chunks,
                    document_version=document_version,
                )
        except Exception:  # noqa: BLE001
            pass
        return {
            "source_file": source_file,
            "filename": document_name,
            "pages": len(pages),
            "chunks": len(chunk_tuples),
            "embedding_model": resolved_embedding_model,
            "collection": QDRANT_COLLECTION,
            "document_version": document_version,
            "unchanged": True,
        }

    chunks: list[ChunkRecord] = []
    for start in range(0, len(chunk_tuples), UPLOAD_BATCH_SIZE):
        batch = chunk_tuples[start : start + UPLOAD_BATCH_SIZE]
        texts = [item[3] for item in batch]
        titles = [document_name for _ in batch]
        embeddings = embed_texts(
            texts,
            model=resolved_embedding_model,
            task_type="RETRIEVAL_DOCUMENT",
            titles=titles,
        )
        for (chunk_index, page_start, page_end, content), embedding in zip(batch, embeddings):
            chunks.append(
                ChunkRecord(
                    source_file=source_file,
                    page_start=page_start,
                    page_end=page_end,
                    chunk_index=chunk_index,
                    content=content,
                    embedding=embedding,
                )
            )

    qdrant_upsert_chunks(
        chunks,
        embedding_model=resolved_embedding_model,
        index_version=INDEX_VERSION,
        chunk_size=DEFAULT_CHUNK_SIZE,
        chunk_overlap=DEFAULT_CHUNK_OVERLAP,
        collection=QDRANT_COLLECTION,
        document_version=document_version,
        extra_payload={
            "original_filename": document_name,
            "content_sha256": document_hash,
            "uploaded_at": datetime.now(timezone.utc).isoformat(),
        },
    )
    cleanup_warning = ""
    try:
        upsert_user_chunks_fts(
            source_file,
            chunks,
            document_version=document_version,
        )
    except Exception as exc:  # noqa: BLE001
        cleanup_warning = (
            "El documento se indexo en Qdrant, pero no se pudo actualizar "
            f"el indice lexico auxiliar FTS5: {exc}"
        )
    try:
        qdrant_delete_source_versions(
            source_file,
            keep_version=document_version,
            collection=QDRANT_COLLECTION,
        )
    except Exception as exc:  # noqa: BLE001
        extra_warning = (
            "La nueva version esta indexada, pero no se pudieron limpiar "
            f"versiones anteriores: {exc}"
        )
        cleanup_warning = f"{cleanup_warning} {extra_warning}".strip()
    invalidate_status_cache()
    return {
        "source_file": source_file,
        "filename": document_name,
        "pages": len(pages),
        "chunks": len(chunks),
        "embedding_model": resolved_embedding_model,
        "collection": QDRANT_COLLECTION,
        "document_version": document_version,
        "unchanged": False,
        "warning": cleanup_warning,
    }


async def stage_upload(file: UploadFile) -> tuple[str, Path, int, str]:
    filename = safe_upload_name(file.filename or "")
    suffix = Path(filename).suffix.lower()
    if suffix not in SUPPORTED_UPLOAD_SUFFIXES:
        raise RagError("Formato no soportado. Sube PDF, TXT, Markdown o DOCX.")

    staging_dir = UPLOAD_DIR / ".staging"
    staging_dir.mkdir(parents=True, exist_ok=True)
    staged = staging_dir / f"{uuid.uuid4().hex}{suffix}"
    digest = hashlib.sha256()
    size = 0
    # Starlette assumes file-like objects without ``_rolled`` are disk files and
    # delegates their I/O to a worker thread.  Plain in-memory objects (for
    # example BytesIO in API clients and tests) are safe to read synchronously;
    # doing so also avoids a Python 3.14/AnyIO worker shutdown hang.
    direct_io = not hasattr(file.file, "_rolled")
    try:
        with staged.open("wb") as stream:
            while True:
                block = (
                    file.file.read(UPLOAD_READ_BYTES)
                    if direct_io
                    else await file.read(UPLOAD_READ_BYTES)
                )
                if not block:
                    break
                size += len(block)
                if size > MAX_UPLOAD_BYTES:
                    raise RagError("El documento supera el limite de 15 MB.")
                digest.update(block)
                stream.write(block)
    except Exception:
        staged.unlink(missing_ok=True)
        raise
    finally:
        if direct_io:
            file.file.close()
        else:
            await file.close()

    if size == 0:
        staged.unlink(missing_ok=True)
        raise RagError("El archivo esta vacio.")
    return filename, staged, size, digest.hexdigest()


async def persist_and_index_upload(file: UploadFile, embedding_model: str) -> dict:
    filename, staged, size, content_sha256 = await stage_upload(file)
    target = UPLOAD_DIR / filename
    try:
        result = index_user_document(
            staged,
            embedding_model,
            filename=filename,
            content_sha256=content_sha256,
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.replace(staged, target)
        except OSError as exc:
            result["warning"] = (
                str(result.get("warning") or "")
                + " El indice se actualizo, pero no se pudo guardar la copia local: "
                + str(exc)
            ).strip()
            staged.unlink(missing_ok=True)
        result["bytes"] = size
        return result
    except Exception:
        staged.unlink(missing_ok=True)
        raise


def should_retrieve_documents(question: str, mode: str, has_api_results: bool) -> bool:
    if not has_api_results:
        return True
    if mode == "compare":
        return True
    lowered = question.lower()
    document_terms = (
        "regla",
        "reglas",
        "rules",
        "cba",
        "convenio",
        "salary cap",
        "limite salarial",
        "límite salarial",
        "luxury tax",
        "impuesto de lujo",
        "contrato",
        "contract",
        "excepcion",
        "excepción",
        "falta",
        "violacion",
        "violación",
        "pasos",
        "traveling",
        "vigente",
        "documento",
        "segun",
        "según",
        "explica",
        "historia",
        "historico",
        "histórico",
        "por que",
        "por qué",
        "estrategia",
        "tactica",
        "táctica",
    )
    return any(term in lowered for term in document_terms)


def has_usable_api_results(api_results: list) -> bool:
    """Un fallo de NBA Stats no debe bloquear el fallback RAG; un resultado vacio valido si."""
    return any(not result.error for result in api_results)


def document_focus_question(question: str) -> str:
    """Extrae la parte documental de preguntas mixtas doc + NBA API."""
    normalized = normalize_query(question)
    if " y " not in normalized and "?" not in question:
        return question

    document_terms = (
        "reglamento",
        "regla",
        "reglas",
        "rules",
        "cba",
        "convenio",
        "salary cap",
        "limite salarial",
        "luxury tax",
        "apron",
        "falta",
        "technical foul",
        "violacion",
        "pasos",
        "traveling",
    )
    live_terms = (
        "clasificacion",
        "standings",
        "division",
        "conferencia",
        "partido",
        "partidos",
        "hoy",
        "ayer",
        "manana",
        "stats",
        "estadisticas",
        "plantilla",
        "roster",
        "promedia",
    )

    parts = [
        part.strip(" ¿?.,;:")
        for part in question.replace("?", " ? ").split(" y ")
        if part.strip(" ¿?.,;:")
    ]
    if len(parts) <= 1:
        return question

    scored_parts: list[tuple[int, int, str]] = []
    for part in parts:
        lowered = normalize_query(part)
        doc_score = sum(1 for term in document_terms if term in lowered)
        live_score = sum(1 for term in live_terms if term in lowered)
        scored_parts.append((doc_score, live_score, part))

    doc_parts = [part for doc_score, live_score, part in scored_parts if doc_score > 0 and doc_score >= live_score]
    return ". ".join(doc_parts) if doc_parts else question


def sanitized_conversation_history(messages: list[ConversationMessage]) -> list[dict[str, str]]:
    cleaned: list[dict[str, str]] = []
    for message in messages[-MAX_CONVERSATION_MESSAGES:]:
        role = message.role.strip().lower()
        if role not in {"user", "assistant"}:
            continue
        content = " ".join(message.content.strip().split())
        if not content:
            continue
        cleaned.append({"role": role, "content": content[:MAX_CONVERSATION_CHARS]})
    return cleaned


def conversation_context_text(messages: list[dict[str, str]]) -> str:
    lines = []
    for message in messages:
        label = "Usuario" if message["role"] == "user" else "Asistente"
        lines.append(f"{label}: {message['content']}")
    return "\n".join(lines)


def is_followup_question(question: str) -> bool:
    normalized = normalize_query(question).strip()
    if not normalized:
        return False
    tokens = normalized.split()
    if normalized.startswith(("pero ", "y ", "entonces ", "segun eso", "segun lo anterior")):
        return True
    followup_terms = (
        "cual es",
        "cuál es",
        "cuales son",
        "cuáles son",
        "eso",
        "esa",
        "ese",
        "esta",
        "este",
        "lo anterior",
        "la anterior",
        "la mas grave",
        "la más grave",
        "que conducta",
        "qué conducta",
    )
    if any(term in normalized for term in followup_terms):
        return True
    definition_starters = ("que es ", "qué es ", "que son ", "qué son ", "what is ", "define ")
    if normalized.startswith(definition_starters):
        return False
    return len(tokens) <= 4 and normalized.endswith("?")


def contextualize_question(question: str, messages: list[dict[str, str]]) -> str:
    if not messages or not is_followup_question(question):
        return question

    last_user = next((msg["content"] for msg in reversed(messages) if msg["role"] == "user"), "")
    last_assistant = next((msg["content"] for msg in reversed(messages) if msg["role"] == "assistant"), "")
    if not last_user and not last_assistant:
        return question

    context_parts = []
    if last_user:
        context_parts.append(f"pregunta previa: {last_user}")
    if last_assistant:
        context_parts.append(f"respuesta previa: {last_assistant}")
    context = "; ".join(context_parts)
    return f"{question} Contexto conversacional para resolver la referencia: {context}"


def ndjson_event(event: dict) -> str:
    return json.dumps(event, ensure_ascii=False) + "\n"


def chitchat_answer(question: str) -> str | None:
    cleaned = normalize_query(question).strip(" ¿?¡!.,;:-")
    if not cleaned:
        return None
    nba_terms = (
        "nba",
        "cba",
        "regla",
        "reglas",
        "partido",
        "partidos",
        "jugador",
        "jugadores",
        "equipo",
        "equipos",
        "puntos",
        "rebotes",
        "asistencias",
        "falta",
        "faltas",
        "playoff",
        "playoffs",
        "campeon",
        "campeón",
        "salario",
        "contrato",
        "draft",
        "temporada",
        "lakers",
        "celtics",
        "warriors",
        "clasificacion",
        "clasificación",
        "standings",
    )
    if any(term in cleaned for term in nba_terms):
        return None

    greetings = {
        "hola",
        "holaa",
        "holaaa",
        "buenas",
        "buenos dias",
        "buenos días",
        "buenas tardes",
        "buenas noches",
        "saludos",
        "que tal",
        "qué tal",
        "como estas",
        "cómo estás",
        "hey",
        "hello",
        "hi",
        "que hay",
        "qué hay",
    }
    if cleaned in greetings:
        return (
            "¡Hola! Soy tu asistente RAG. Puedo resolver dudas sobre tus documentos propios "
            "(PDF, TXT, Markdown o DOCX), el reglamento oficial NBA, el convenio colectivo CBA "
            "o datos en vivo de la temporada (clasificación, calendario y estadísticas). "
            "¿En qué puedo ayudarte?"
        )
    return None


def ask_event_stream(payload: AskRequest) -> Iterator[str]:
    started_at = time.perf_counter()

    try:
        question = payload.question.strip()
        if not question:
            raise RagError("Escribe una pregunta antes de consultar.")
        greeting_text = chitchat_answer(question)
        if greeting_text is not None:
            yield ndjson_event({"type": "token", "token": greeting_text})
            elapsed = time.perf_counter() - started_at
            yield done_event(
                elapsed_seconds=elapsed,
                retrieval_elapsed=0.0,
                api_elapsed=0.0,
                generation_seconds=elapsed,
                embedding_model="",
                used_api=False,
            )
            return

        conversation_history = sanitized_conversation_history(payload.conversation_history)
        conversation_context = conversation_context_text(conversation_history)
        effective_question = contextualize_question(question, conversation_history)

        yield ndjson_event(
            {"type": "progress", "stage": "understanding", "message": "Entendiendo tu pregunta"}
        )

        mode = payload.mode.strip() or "answer"
        response_profile = payload.response_profile.strip() or "normal"
        profile_catalog = response_profile_catalog()
        if response_profile not in profile_catalog:
            response_profile = "normal"
        profile_config = profile_catalog.get(response_profile, profile_catalog["normal"])
        source = payload.source.strip() or "auto"
        selected_source_file: str | None = None
        if payload.source_file and payload.source_file.strip():
            selected_source_file = safe_user_source_file(payload.source_file)
            source = "user"
        elif source == "auto" and user_document_requested(effective_question):
            source = "user"
        if source == "user" and mode == "compare":
            mode = "answer"
        top_k = bounded_int(payload.top_k, int(profile_config["top_k"]), 1, 10)
        max_chunk_chars = bounded_int(
            payload.max_chunk_chars,
            int(profile_config["max_chunk_chars"]),
            160,
            1600,
        )
        max_predict = bounded_int(payload.max_predict, int(profile_config["num_predict"]), 64, 2048)
        num_ctx = bounded_int(payload.num_ctx, int(profile_config["num_ctx"]), 512, 8192)
        temperature = bounded_float(
            payload.temperature,
            float(profile_config.get("temperature", 0.1)),
            0.0,
            1.0,
        )
        model = (payload.model or profile_config.get("model") or DEFAULT_CHAT_MODEL).strip()
        embedding_model = (payload.embedding_model or DEFAULT_EMBED_MODEL).strip()
        enable_rerank = payload.enable_rerank
        if enable_rerank is None:
            enable_rerank = bool(profile_config.get("enable_rerank", False))
        if mode == "context":
            enable_rerank = False
        rerank_model = (payload.rerank_model or model).strip()
        extra_kwargs: dict = {
            "use_mmr": payload.use_mmr,
            "enable_llm_rerank": enable_rerank,
            "rerank_model": rerank_model,
        }
        generation_overrides = {
            "num_ctx": num_ctx,
            "num_predict": max_predict,
            "temperature": temperature,
        }
        if payload.mmr_lambda is not None:
            if not 0.0 <= float(payload.mmr_lambda) <= 1.0:
                raise RagError("mmrLambda debe ser un numero entre 0 y 1.")
            extra_kwargs["mmr_lambda"] = float(payload.mmr_lambda)

        yield ndjson_event(
            {"type": "progress", "stage": "sources", "message": "Buscando la mejor evidencia"}
        )
        api_started_at = time.perf_counter()
        api_results = [] if source == "user" else maybe_fetch_nba_api(effective_question)
        api_elapsed = time.perf_counter() - api_started_at
        api_context = nba_api_results_to_prompt(api_results)
        api_payload = nba_api_results_to_dict(api_results)
        usable_api_results = has_usable_api_results(api_results)
        use_document_retrieval = should_retrieve_documents(
            effective_question,
            mode,
            usable_api_results,
        )
        doc_question = document_focus_question(effective_question) if use_document_retrieval and api_results else effective_question

        retrieval_started_at = time.perf_counter()
        if not use_document_retrieval:
            contexts = []
            source_preference = "nba-api"
            retrieval_question = effective_question
            total_chunks = 0
        elif mode == "compare":
            first = retrieve_context(
                doc_question,
                top_k=max(1, min(2, top_k)),
                source="rules",
                embedding_model=embedding_model,
                max_chunk_chars=max_chunk_chars,
                **extra_kwargs,
            )
            second = retrieve_context(
                doc_question,
                top_k=max(1, min(2, top_k)),
                source="cba",
                embedding_model=embedding_model,
                max_chunk_chars=max_chunk_chars,
                **extra_kwargs,
            )
            contexts = [*first.contexts, *second.contexts]
            source_preference = "rules+cba"
            retrieval_question = (
                f"rules: {first.retrieval_question}\n"
                f"cba: {second.retrieval_question}"
            )
            total_chunks = max(first.total_chunks, second.total_chunks)
        else:
            result = retrieve_context(
                doc_question,
                top_k=top_k,
                source=source,
                source_file=selected_source_file,
                embedding_model=embedding_model,
                max_chunk_chars=max_chunk_chars,
                **extra_kwargs,
            )
            contexts = result.contexts
            source_preference = result.source_preference
            retrieval_question = result.retrieval_question
            total_chunks = result.total_chunks
        retrieval_elapsed = time.perf_counter() - retrieval_started_at

        yield ndjson_event(
            {
                "type": "meta",
                "mode": mode,
                "response_profile": response_profile,
                "source_preference": source_preference,
                "source_file": selected_source_file,
                "original_question": question,
                "effective_question": effective_question,
                "conversation_used": effective_question != question,
                "retrieval_question": retrieval_question,
                "total_chunks": total_chunks,
                "retrieval_seconds": retrieval_elapsed,
                "api_seconds": api_elapsed,
                "model": model,
                "generation": generation_overrides,
                "api_results": api_payload,
                "contexts": [
                    chunk_to_dict(index, doc_question, chunk, max_chunk_chars)
                    for index, chunk in enumerate(contexts, start=1)
                ],
            }
        )

        if mode == "context":
            elapsed_seconds = time.perf_counter() - started_at
            yield done_event(
                elapsed_seconds=elapsed_seconds,
                retrieval_elapsed=retrieval_elapsed,
                api_elapsed=api_elapsed,
                generation_seconds=0.0,
                embedding_model=embedding_model,
                used_api=bool(api_results),
            )
            return

        if source == "user" and not contexts:
            if total_chunks == 0:
                message = (
                    "Aún no hay documentos propios indexados. Sube un PDF, TXT, Markdown "
                    "o DOCX desde el panel «Documentos propios» y vuelve a preguntar."
                )
            else:
                message = (
                    "No encontré fragmentos relevantes en tus documentos subidos para "
                    "responder esa pregunta. Prueba a reformularla o a incluir términos del texto."
                )
            yield ndjson_event({"type": "token", "token": message})
            elapsed_seconds = time.perf_counter() - started_at
            yield done_event(
                elapsed_seconds=elapsed_seconds,
                retrieval_elapsed=retrieval_elapsed,
                api_elapsed=api_elapsed,
                generation_seconds=0.0,
                embedding_model=embedding_model,
                used_api=False,
            )
            return

        direct_api_answer = deterministic_api_answer(effective_question, api_results)
        if direct_api_answer and not contexts:
            generation_started_at = time.perf_counter()
            yield ndjson_event({"type": "token", "token": direct_api_answer})
            generation_seconds = time.perf_counter() - generation_started_at
            elapsed_seconds = time.perf_counter() - started_at
            yield done_event(
                elapsed_seconds=elapsed_seconds,
                retrieval_elapsed=retrieval_elapsed,
                api_elapsed=api_elapsed,
                generation_seconds=generation_seconds,
                embedding_model=embedding_model,
                used_api=bool(api_results),
            )
            return

        yield ndjson_event(
            {"type": "progress", "stage": "writing", "message": "Redactando una respuesta precisa"}
        )
        generation_started_at = time.perf_counter()
        mixed_direct_api_answer = direct_api_answer if direct_api_answer and contexts else ""
        generation_for_model = dict(generation_overrides)
        if mixed_direct_api_answer:
            generation_for_model["num_predict"] = min(
                int(generation_for_model.get("num_predict") or max_predict),
                220,
            )
        for token in answer_with_context_stream(
            doc_question,
            contexts=contexts,
            model=model,
            max_chunk_chars=max_chunk_chars,
            retrieval_question=retrieval_question,
            generation_overrides=generation_for_model,
            api_context="" if mixed_direct_api_answer else api_context,
            response_profile=response_profile,
            conversation_context=conversation_context,
            document_scope="user" if source == "user" else None,
        ):
            yield ndjson_event({"type": "token", "token": token})
        if mixed_direct_api_answer:
            yield ndjson_event(
                {
                    "type": "token",
                    "token": f"\n\nDatos actuales: {mixed_direct_api_answer}",
                }
            )
        generation_seconds = time.perf_counter() - generation_started_at
        elapsed_seconds = time.perf_counter() - started_at
        yield done_event(
            elapsed_seconds=elapsed_seconds,
            retrieval_elapsed=retrieval_elapsed,
            api_elapsed=api_elapsed,
            generation_seconds=generation_seconds,
            embedding_model=embedding_model,
            used_api=bool(api_results),
        )
    except Exception as exc:  # noqa: BLE001
        yield ndjson_event(
            {
                "type": "error",
                "message": str(exc),
                "elapsed_seconds": time.perf_counter() - started_at,
            }
        )


def done_event(
    *,
    elapsed_seconds: float,
    retrieval_elapsed: float,
    api_elapsed: float,
    generation_seconds: float,
    embedding_model: str,
    used_api: bool,
) -> str:
    return ndjson_event(
        {
            "type": "done",
            "elapsed_seconds": elapsed_seconds,
            "retrieval_seconds": retrieval_elapsed,
            "api_seconds": api_elapsed,
            "generation_seconds": generation_seconds,
            "impact": estimate_query_impact(
                elapsed_seconds=elapsed_seconds,
                retrieval_seconds=retrieval_elapsed,
                generation_seconds=generation_seconds,
                embedding_model=embedding_model,
                used_api=used_api,
            ),
        }
    )


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/index.html", include_in_schema=False)
async def index_html() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/status", tags=["runtime"])
async def api_status() -> dict:
    return runtime_status()


@app.get("/api/health", tags=["runtime"], summary="Comprobar que la API esta activa")
async def api_health() -> dict[str, str]:
    """Liveness probe deliberadamente independiente de Qdrant y Ollama."""
    return {"status": "ok"}


@app.get("/api/models", tags=["runtime"])
async def api_models() -> dict:
    return model_catalog()


@app.get("/api/documents", tags=["rag"], summary="Listar documentos propios indexados")
async def api_list_user_documents() -> dict:
    if not qdrant_is_available(timeout=0.4):
        return {"documents": [], "qdrant_available": False}
    sources = qdrant_source_stats(collection=QDRANT_COLLECTION)
    documents = [item for item in sources if item.get("source_kind") == "user"]
    return {"documents": documents, "qdrant_available": True}


@app.delete("/api/documents", tags=["rag"], summary="Eliminar un documento propio indexado")
async def api_delete_user_document(source_file: str) -> dict:
    try:
        validated = safe_user_source_file(source_file)
    except RagError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    if not qdrant_is_available(timeout=0.6):
        raise HTTPException(
            status_code=503,
            detail=f"Qdrant no esta disponible en {QDRANT_URL}.",
        )

    qdrant_delete_sources([validated], collection=QDRANT_COLLECTION)
    fts_deleted = 0
    try:
        fts_deleted = delete_user_document_fts(validated)
    except Exception:  # noqa: BLE001
        fts_deleted = 0
    local_name = validated.removeprefix("user/")
    local_path = (UPLOAD_DIR / local_name).resolve()
    upload_root = UPLOAD_DIR.resolve()
    local_deleted = False
    if local_path.parent == upload_root and local_path.exists():
        local_path.unlink(missing_ok=True)
        local_deleted = True
    invalidate_status_cache()
    return {
        "ok": True,
        "source_file": validated,
        "fts_deleted": fts_deleted,
        "local_deleted": local_deleted,
    }


@app.post("/api/documents/upload", tags=["rag"])
async def api_upload_document(
    file: UploadFile = File(...),
    embedding_model: str = Form(default=DEFAULT_EMBED_MODEL),
) -> dict:
    try:
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        return {
            "ok": True,
            "document": await persist_and_index_upload(file, embedding_model),
        }
    except RagError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/documents/upload-batch", tags=["rag"])
async def api_upload_documents_batch(
    files: list[UploadFile] = File(...),
    embedding_model: str = Form(default=DEFAULT_EMBED_MODEL),
) -> dict:
    if not files:
        raise HTTPException(status_code=400, detail="Selecciona al menos un documento.")
    if len(files) > MAX_UPLOAD_FILES:
        raise HTTPException(
            status_code=400,
            detail=f"Se permiten como maximo {MAX_UPLOAD_FILES} archivos por lote.",
        )
    safe_names = [safe_upload_name(file.filename or "") for file in files]
    duplicate_names = sorted(
        name for name in set(safe_names) if safe_names.count(name) > 1
    )
    if duplicate_names:
        raise HTTPException(
            status_code=400,
            detail=(
                "El lote contiene nombres de archivo duplicados: "
                + ", ".join(duplicate_names)
            ),
        )

    documents: list[dict] = []
    errors: list[dict] = []
    for file in files:
        original_name = file.filename or "documento"
        try:
            documents.append(await persist_and_index_upload(file, embedding_model))
        except RagError as exc:
            errors.append({"filename": original_name, "error": str(exc)})
        except Exception as exc:  # noqa: BLE001
            errors.append(
                {
                    "filename": original_name,
                    "error": f"Error inesperado al indexar: {exc}",
                }
            )
    invalidate_status_cache()
    unchanged = sum(bool(document.get("unchanged")) for document in documents)
    return {
        "ok": not errors,
        "documents": documents,
        "errors": errors,
        "indexed": len(documents),
        "updated": len(documents) - unchanged,
        "unchanged": unchanged,
        "failed": len(errors),
    }


@app.post("/api/ask-stream", tags=["rag"])
async def api_ask_stream(payload: AskRequest) -> StreamingResponse:
    return StreamingResponse(
        ask_event_stream(payload),
        media_type="application/x-ndjson; charset=utf-8",
        headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"},
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Lanza la API/UI web del RAG NBA.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--reload", action="store_true", help="Activa recarga en desarrollo.")
    return parser.parse_args()


def main() -> int:
    import uvicorn

    args = parse_args()
    url = f"http://{args.host}:{args.port}"
    print(f"NBA RAG FastAPI disponible en {url} (backend={resolve_vector_backend()})")
    if args.reload:
        uvicorn.run(
            "ragcore.api:app",
            host=args.host,
            port=args.port,
            reload=True,
            app_dir=str(PROJECT_ROOT / "src"),
        )
    else:
        uvicorn.run(app, host=args.host, port=args.port)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
