#!/usr/bin/env python3
"""Utilidades basicas para un MVP de RAG local con Ollama y SQLite."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import time
import unicodedata
from functools import lru_cache
from pathlib import Path
from typing import Iterator
from urllib.parse import quote
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

from ragcore.config import *  # noqa: F403
from ragcore.document_processing import (  # noqa: F401
    chunk_pages,
    classify_structural_heading,
    document_to_pages,
    document_title_for_source,
    docx_to_pages,
    is_page_artifact_line,
    is_redundant_heading_unit,
    natural_chunk_end,
    natural_overlap_start,
    normalize_text,
    pdf_to_pages,
    pdf_to_pages_cached,
    render_chunk_text,
    split_long_text,
    starts_new_paragraph,
    structured_chunk_units,
    text_file_to_pages,
)
from ragcore.knowledge import *  # noqa: F403
from ragcore.model_identity import (  # noqa: F401
    is_auto_embedding_model,
    is_google_embedding_model,
    normalize_google_embedding_model,
    normalize_model_identity,
)
from ragcore.models import ChunkRecord, ChunkUnit, DocumentState, RagError, RetrievalResult
from ragcore.qdrant_store import (  # noqa: F401
    qdrant_clear_collection,
    qdrant_count,
    qdrant_delete_sources,
    qdrant_delete_source_versions,
    qdrant_ensure_collection,
    qdrant_ensure_payload_indexes,
    qdrant_is_available,
    qdrant_search_candidates,
    qdrant_source_stats,
    qdrant_source_version_exists,
    qdrant_upsert_chunks,
    stable_chunk_id,
)
from ragcore.sources import source_kind_for_file
from ragcore.sqlite_store import (  # noqa: F401
    clear_chunks,
    delete_document_chunks,
    delete_documents_not_in,
    delete_user_document_fts,
    ensure_data_dir,
    fetch_all_chunks,
    fetch_document_states,
    fetch_query_chunks,
    index_stats,
    init_db,
    replace_document_chunks,
    search_chunks_fts,
    search_user_chunks_fts,
    store_chunks,
    upsert_document_state,
    upsert_user_chunks_fts,
    user_document_fts_exists,
)
from ragcore.impact import estimate_query_impact, impact_assumptions  # noqa: F401


def resolve_vector_backend(backend: str | None = None) -> str:
    normalized = (backend or DEFAULT_VECTOR_BACKEND).strip().lower()
    if normalized in {"sqlite", "qdrant"}:
        return normalized
    if normalized != "auto":
        raise RagError("vector_backend debe ser auto, sqlite o qdrant.")
    # Auto: preferimos Qdrant si el usuario lo configuro o si el servicio ya esta vivo.
    return "qdrant" if QDRANT_URL_ENV or qdrant_is_available(timeout=0.2) else "sqlite"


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
    installed = set(name.removesuffix(":latest") for name in ollama_model_names())
    for candidate in LOCAL_EMBEDDING_PRIORITY:
        if candidate in installed:
            return candidate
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
        model for model in installed if is_embedding_model_name(model)
    ]
    installed_chat = [
        model for model in installed if model not in installed_embeddings
    ]
    active_embedding_model = indexed_embedding_model()
    return {
        "installed": installed,
        "chat_models": unique_model_names(
            [*SUGGESTED_CHAT_MODELS, *installed_chat]
        ),
        "embedding_models": unique_model_names(
            [active_embedding_model or "", *SUGGESTED_EMBED_MODELS, *installed_embeddings]
        ),
        "active_embedding_model": active_embedding_model,
        "response_profiles": response_profile_catalog(),
    }


def is_embedding_model_name(model: str) -> bool:
    normalized = normalize_model_identity(model).lower()
    if is_google_embedding_model(normalized):
        return True
    embedding_names = {
        normalize_model_identity(candidate).lower()
        for candidate in (*SUGGESTED_EMBED_MODELS, *LOCAL_EMBEDDING_PRIORITY)
    }
    embedding_prefixes = (
        "bge-",
        "bge:",
        "e5-",
        "jina-embeddings",
        "mxbai-",
        "nomic-embed",
        "snowflake-arctic-embed",
    )
    return (
        normalized in embedding_names
        or "embed" in normalized
        or any(normalized.startswith(prefix) for prefix in embedding_prefixes)
    )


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


def ollama_runtime_config() -> dict:
    return {
        "num_thread": DEFAULT_NUM_THREADS,
        "num_ctx": DEFAULT_NUM_CTX,
        "num_predict": DEFAULT_NUM_PREDICT,
        "num_gpu": OLLAMA_NUM_GPU,
        "keep_alive": OLLAMA_KEEP_ALIVE,
        "query_translation": ENABLE_QUERY_TRANSLATION,
        "hybrid_retrieval": ENABLE_HYBRID_RETRIEVAL,
        "fts_candidates": FTS_CANDIDATES,
        "specialized_reranker_model": SPECIALIZED_RERANKER_MODEL,
    }


def response_profile_catalog() -> dict:
    return RESPONSE_PROFILES


def generation_options(
    overrides: dict | None = None,
    response_profile: str | None = None,
) -> dict:
    options = dict(FAST_GENERATION_OPTIONS)
    if response_profile:
        profile = RESPONSE_PROFILES.get(response_profile, {})
        for key in ("num_ctx", "num_predict", "temperature"):
            if key in profile and profile[key] is not None:
                options[key] = profile[key]
    if not overrides:
        return options
    for key in ("num_ctx", "num_predict", "temperature", "num_thread", "num_gpu", "seed"):
        value = overrides.get(key)
        if value is not None:
            options[key] = value
    return options


def model_needs_thinking_disabled(model: str) -> bool:
    normalized = normalize_model_identity(model)
    return normalized.startswith("gemma4:")


def prepare_ollama_payload(path: str, payload: dict) -> dict:
    prepared = dict(payload)
    if path in {"/api/generate", "/api/embed"} and OLLAMA_KEEP_ALIVE:
        prepared.setdefault("keep_alive", OLLAMA_KEEP_ALIVE)
    if path == "/api/generate" and model_needs_thinking_disabled(str(prepared.get("model") or "")):
        prepared.setdefault("think", False)
    return prepared


def short_command_output(args: list[str], timeout: float = 1.0) -> str:
    try:
        result = subprocess.run(  # noqa: S603
            args,
            check=False,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return ""
    return result.stdout.strip()


@lru_cache(maxsize=1)
def local_acceleration_status() -> dict:
    gpu_output = short_command_output(["lspci"], timeout=1.0)
    gpu_lines = [
        line
        for line in gpu_output.splitlines()
        if any(
            marker in line.lower()
            for marker in (
                "vga compatible controller",
                "3d controller",
                "display controller",
            )
        )
    ]
    gpu_text = " ".join(gpu_lines).lower()
    render_devices = sorted(str(path.name) for path in Path("/dev/dri").glob("renderD*"))
    has_render_device = bool(render_devices)
    intel_gpu = "intel" in gpu_text
    amd_gpu = any(marker in gpu_text for marker in ("amd", "advanced micro devices"))
    nvidia_gpu = "nvidia" in gpu_text

    if intel_gpu and has_render_device:
        summary = "Intel iGPU detectada; Ollama queda en autodeteccion segura."
        recommendation = (
            "Puedes monitorizar uso real con intel_gpu_top. Si quieres probar offload "
            "manual, usa RAG_OLLAMA_NUM_GPU en .env y vuelve a arrancar Ollama."
        )
    elif (amd_gpu or nvidia_gpu) and has_render_device:
        summary = "GPU dedicada detectada; Ollama decidira si puede acelerar el modelo."
        recommendation = "Revisa los logs de Ollama si quieres confirmar offload GPU."
    elif has_render_device:
        summary = "Dispositivo render detectado; aceleracion GPU depende del backend de Ollama."
        recommendation = "Dejamos la configuracion en modo seguro para evitar forzar drivers."
    else:
        summary = "Sin dispositivo render /dev/dri; se espera ejecucion por CPU."
        recommendation = "Usa modelos pequeños y embeddings remotos para reducir carga local."

    return {
        "summary": summary,
        "recommendation": recommendation,
        "gpu_devices": gpu_lines,
        "render_devices": render_devices,
        "has_intel_gpu": intel_gpu,
        "has_amd_gpu": amd_gpu,
        "has_nvidia_gpu": nvidia_gpu,
        "intel_gpu_top_available": shutil.which("intel_gpu_top") is not None,
        "configured_num_gpu": OLLAMA_NUM_GPU,
        "safe_mode": OLLAMA_NUM_GPU is None,
    }


def start_ollama_server() -> None:
    if ollama_is_available():
        return
    local_ollama_hosts = (
        "http://127.0.0.1:",
        "http://localhost:",
        "https://127.0.0.1:",
        "https://localhost:",
    )
    if not OLLAMA_HOST.startswith(local_ollama_hosts):
        raise RagError(
            f"No se pudo conectar con Ollama en {OLLAMA_HOST}. "
            "Arranca Ollama en ese host o ajusta OLLAMA_HOST. "
            "En Docker, si usas Ollama en la maquina host, lanzalo con: "
            "OLLAMA_HOST=0.0.0.0:11434 ollama serve"
        )
    if not OLLAMA_BIN.exists():
        raise RagError(
            f"Ollama no esta instalado en {OLLAMA_BIN}. "
            "Instalalo o ajusta OLLAMA_BIN en .env."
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


def ollama_request(path: str, payload: dict) -> dict:
    if not ollama_is_available():
        start_ollama_server()

    payload = prepare_ollama_payload(path, payload)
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
            requested_model = str(payload.get("model") or DEFAULT_LOCAL_EMBED_MODEL)
            raise RagError(
                "Ollama no encuentra el modelo solicitado. "
                f"Si falta, ejecuta: ollama pull {requested_model}"
            ) from exc
        raise RagError(f"Error HTTP de Ollama: {exc.code} {exc.reason}") from exc
    except URLError as exc:
        raise RagError(
            f"No se pudo conectar con Ollama en {OLLAMA_HOST}"
        ) from exc


def ollama_stream(path: str, payload: dict) -> Iterator[dict]:
    if not ollama_is_available():
        start_ollama_server()

    payload = prepare_ollama_payload(path, payload)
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
    titles: list[str | None] | None = None,
    normalize: bool = True,
) -> list[list[float]]:
    if not texts:
        return []
    if titles is not None and len(titles) != len(texts):
        raise RagError(
            "El numero de titulos de embeddings no coincide con el numero de textos."
        )
    resolved_model = resolve_embedding_model(model)
    if is_google_embedding_model(resolved_model):
        embeddings = google_embed_texts(
            texts,
            model=resolved_model,
            task_type=task_type,
            titles=titles,
        )
        return [normalize_embedding(vec) for vec in embeddings] if normalize else embeddings

    local_texts = build_local_embedding_inputs(texts, titles, task_type)
    input_value: str | list[str] = local_texts[0] if len(local_texts) == 1 else local_texts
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
    return [normalize_embedding(vec) for vec in embeddings] if normalize else embeddings


def embed_text(
    text: str,
    model: str = DEFAULT_EMBED_MODEL,
    task_type: str | None = None,
    title: str | None = None,
    normalize: bool = True,
) -> list[float]:
    return embed_texts(
        [text],
        model=model,
        task_type=task_type,
        titles=[title] if title else None,
        normalize=normalize,
    )[0]


@lru_cache(maxsize=QUERY_EMBED_CACHE_SIZE)
def cached_retrieval_embedding(text: str, model: str) -> tuple[float, ...]:
    return tuple(
        embed_text(
            text,
            model=model,
            task_type="RETRIEVAL_QUERY",
        )
    )


def embed_retrieval_query(text: str, model: str) -> list[float]:
    text = normalize_embedding_cache_text(text)
    if QUERY_EMBED_CACHE_SIZE <= 0:
        return embed_text(text, model=model, task_type="RETRIEVAL_QUERY")
    return list(cached_retrieval_embedding(text, model))


def normalize_embedding_cache_text(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def build_local_embedding_inputs(
    texts: list[str],
    titles: list[str | None] | None,
    task_type: str | None,
) -> list[str]:
    if task_type != "RETRIEVAL_DOCUMENT" or titles is None:
        return texts
    enriched = []
    for text, title in zip(texts, titles):
        clean_title = (title or "").strip()
        if clean_title:
            enriched.append(f"Title: {clean_title}\n\n{text}")
        else:
            enriched.append(text)
    return enriched


def google_embed_texts(
    texts: list[str],
    model: str,
    task_type: str | None = None,
    titles: list[str | None] | None = None,
) -> list[list[float]]:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RagError(
            "Falta GEMINI_API_KEY para usar embeddings de Google. "
            "Define la variable y reindexa con el mismo modelo."
        )

    model_id = normalize_google_embedding_model(model)
    requests = []
    for index, text in enumerate(texts):
        item = {
            "model": f"models/{model_id}",
            "content": {"parts": [{"text": text}]},
        }
        if task_type:
            item["taskType"] = task_type
        if task_type == "RETRIEVAL_DOCUMENT" and titles:
            title = (titles[index] or "").strip()
            if title:
                item["title"] = title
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
        [float(value) for value in embedding.get("values")]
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
    top_k: int = 5,
    source: str = "auto",
    embedding_model: str = DEFAULT_EMBED_MODEL,
    max_chunk_chars: int = 450,
    db_path: Path = DB_PATH,
    use_cache: bool = True,
    use_mmr: bool = DEFAULT_USE_MMR,
    mmr_lambda: float = DEFAULT_MMR_LAMBDA,
    preselect_candidates: int = DEFAULT_PRESELECT_CANDIDATES,
    enable_llm_rerank: bool = DEFAULT_ENABLE_LLM_RERANK,
    rerank_candidates: int = DEFAULT_RERANK_CANDIDATES,
    rerank_model: str | None = None,
    specialized_reranker_model: str | None = SPECIALIZED_RERANKER_MODEL,
    specialized_reranker_candidates: int = SPECIALIZED_RERANKER_CANDIDATES,
    enable_hybrid_retrieval: bool = ENABLE_HYBRID_RETRIEVAL,
    fts_candidates: int = FTS_CANDIDATES,
    rrf_k: int = RRF_K,
    vector_backend: str = DEFAULT_VECTOR_BACKEND,
    source_file: str | None = None,
) -> RetrievalResult:
    if top_k <= 0:
        raise RagError("top_k debe ser mayor que cero.")
    if max_chunk_chars <= 0:
        raise RagError("max_chunk_chars debe ser mayor que cero.")
    if source not in {"auto", "rules", "cba", "user"}:
        raise RagError("source debe ser auto, rules, cba o user.")
    if not (0.0 <= mmr_lambda <= 1.0):
        raise RagError("mmr_lambda debe estar entre 0.0 y 1.0.")
    if preselect_candidates <= 0:
        raise RagError("preselect_candidates debe ser mayor que cero.")
    if rerank_candidates <= 0:
        raise RagError("rerank_candidates debe ser mayor que cero.")
    if specialized_reranker_candidates <= 0:
        raise RagError("specialized_reranker_candidates debe ser mayor que cero.")
    if fts_candidates < 0:
        raise RagError("fts_candidates no puede ser negativo.")
    if rrf_k <= 0:
        raise RagError("rrf_k debe ser mayor que cero.")

    resolved_backend = resolve_vector_backend(vector_backend)
    normalized_source_file = (source_file or "").strip() or None
    if normalized_source_file and source_kind_for_file(normalized_source_file) == "user":
        source_preference = "user"
    else:
        source_preference = detect_source_preference(question) if source == "auto" else source
    retrieval_question = build_retrieval_query(question, source_preference)
    definition_context = None
    if source_preference != "user":
        definition_context = find_definition_context(
            question=question,
            source_preference=source_preference,
            max_chars=max(max_chunk_chars * 2, 700),
        )
    target = extract_definition_target(question)
    target_variants = definition_target_variants(target, source_preference) if target else []
    if (
        definition_context
        and is_glossary_context(definition_context)
        and should_answer_from_glossary_only(question)
    ):
        total_chunks = 0
        if resolved_backend == "qdrant":
            if not qdrant_is_available():
                raise RagError(
                    f"Qdrant no está disponible en {QDRANT_URL}. "
                    "Arráncalo o usa vector_backend=sqlite."
                )
            resolved_embedding_model = resolve_embedding_model(embedding_model, prefer_indexed=False)
            total_chunks = qdrant_count(
                embedding_model=resolved_embedding_model,
                source_preference=source_preference,
            )
        else:
            chunks = fetch_query_chunks(db_path) if use_cache else fetch_all_chunks(db_path)
            total_chunks = len(chunks)
        return RetrievalResult(
            source_preference=source_preference,
            retrieval_question=retrieval_question,
            contexts=[definition_context],
            total_chunks=total_chunks,
        )

    selection_k = top_k
    if enable_llm_rerank:
        selection_k = max(selection_k, min(rerank_candidates, preselect_candidates))
    if specialized_reranker_model:
        selection_k = max(
            selection_k,
            min(specialized_reranker_candidates, preselect_candidates),
        )

    if resolved_backend == "qdrant":
        if not qdrant_is_available():
            raise RagError(
                f"Qdrant no está disponible en {QDRANT_URL}. "
                "Arráncalo o usa vector_backend=sqlite."
            )
        resolved_embedding_model = resolve_embedding_model(embedding_model, prefer_indexed=False)
        if source_preference == "user":
            matching_user_chunks = qdrant_count(
                embedding_model=resolved_embedding_model,
                source_preference="user",
                source_file=normalized_source_file,
            )
            if matching_user_chunks == 0:
                any_user_chunks = qdrant_count(
                    source_preference="user",
                    source_file=normalized_source_file,
                )
                if any_user_chunks == 0:
                    return RetrievalResult(
                        source_preference=source_preference,
                        retrieval_question=retrieval_question,
                        contexts=[],
                        total_chunks=0,
                    )
                user_models = sorted(
                    {
                        str(item.get("embedding_model") or "").strip()
                        for item in qdrant_source_stats()
                        if item.get("source_kind") == "user"
                        and (not normalized_source_file or item.get("source_file") == normalized_source_file)
                        and str(item.get("embedding_model") or "").strip()
                    }
                )
                models_hint = ", ".join(user_models) if user_models else "otro modelo"
                raise RagError(
                    "Tus documentos subidos están indexados con otro modelo de embeddings "
                    f"({models_hint}) distinto al seleccionado ({resolved_embedding_model}). "
                    "Selecciona el mismo modelo en Opciones avanzadas o vuelve a subir el archivo."
                )
    else:
        resolved_embedding_model = resolve_embedding_model(
            embedding_model,
            db_path=db_path,
            prefer_indexed=True,
        )
        ensure_embedding_model_matches_index(resolved_embedding_model, db_path)

    vector_search_question = build_vector_search_query(retrieval_question)
    question_embedding = embed_retrieval_query(
        vector_search_question,
        model=resolved_embedding_model,
    )
    hybrid_fts_candidates = []
    if enable_hybrid_retrieval and fts_candidates > 0:
        if source_preference == "user":
            hybrid_fts_candidates = search_user_chunks_fts(
                retrieval_question,
                limit=fts_candidates,
                source_file=normalized_source_file,
                db_path=db_path,
            )
        else:
            hybrid_fts_candidates = search_chunks_fts(
                retrieval_question,
                limit=fts_candidates,
                source_preference=source_preference,
                db_path=db_path,
            )
    if resolved_backend == "qdrant":
        candidates = qdrant_search_candidates(
            question_embedding=question_embedding,
            limit=max(top_k, preselect_candidates),
            source_preference=source_preference,
            embedding_model=resolved_embedding_model,
            source_file=normalized_source_file,
        )
        if hybrid_fts_candidates:
            candidates = reciprocal_rank_fusion(
                [candidates, hybrid_fts_candidates],
                rrf_k=rrf_k,
            )
        total_chunks = qdrant_count(
            embedding_model=resolved_embedding_model,
            source_preference=source_preference,
            source_file=normalized_source_file,
        )
        selected = rank_chunks(
            question=retrieval_question,
            question_embedding=question_embedding,
            chunks=candidates,
            top_k=selection_k,
            source_preference=source_preference,
            use_mmr=use_mmr,
            mmr_lambda=mmr_lambda,
            preselect_candidates=min(preselect_candidates, len(candidates)) or 1,
        )
    else:
        chunks = fetch_query_chunks(db_path) if use_cache else fetch_all_chunks(db_path)
        if not chunks:
            raise RagError("No hay chunks indexados. Ejecuta primero scripts/ingest_docs.py.")
        total_chunks = len(chunks)
        candidates = reciprocal_rank_fusion(
            [
                rank_chunks(
                    question=retrieval_question,
                    question_embedding=question_embedding,
                    chunks=chunks,
                    top_k=min(max(preselect_candidates, top_k), len(chunks)),
                    source_preference=source_preference,
                    use_mmr=False,
                    preselect_candidates=max(preselect_candidates, top_k),
                ),
                hybrid_fts_candidates,
            ],
            rrf_k=rrf_k,
        ) if hybrid_fts_candidates else chunks
        selected = rank_chunks(
            question=retrieval_question,
            question_embedding=question_embedding,
            chunks=candidates,
            top_k=selection_k,
            source_preference=source_preference,
            use_mmr=use_mmr,
            mmr_lambda=mmr_lambda,
            preselect_candidates=preselect_candidates,
        )

    if specialized_reranker_model and selected:
        selected = rerank_chunks_with_specialized_model(
            question=question,
            chunks=selected,
            max_chunk_chars=max_chunk_chars,
            model=specialized_reranker_model,
            candidate_limit=min(specialized_reranker_candidates, len(selected)),
        )

    if enable_llm_rerank and selected and not (definition_context and is_glossary_context(definition_context)):
        selected = rerank_chunks_with_llm(
            question=question,
            retrieval_question=retrieval_question,
            chunks=selected,
            max_chunk_chars=max_chunk_chars,
            model=rerank_model or DEFAULT_CHAT_MODEL,
            candidate_limit=min(rerank_candidates, len(selected)),
        )

    if definition_context and not is_glossary_context(definition_context):
        selected = [definition_context, *selected]
    elif (
        definition_context
        and is_glossary_context(definition_context)
        and not any(chunk_mentions_any_variant(chunk, target_variants) for chunk in selected)
    ):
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
        total_chunks=total_chunks,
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


def answer_with_context(
    question: str,
    contexts: list[ChunkRecord],
    model: str = DEFAULT_CHAT_MODEL,
    max_chunk_chars: int = 450,
    retrieval_question: str | None = None,
    generation_overrides: dict | None = None,
    api_context: str = "",
    response_profile: str = "normal",
    conversation_context: str = "",
    document_scope: str | None = None,
) -> str:
    context_blocks = []
    for idx, chunk in enumerate(contexts, start=1):
        context_blocks.append(
            f"[Fuente {idx}] ({chunk.source_file}, paginas {chunk.page_start}-{chunk.page_end})\n"
            f"{compress_chunk_for_question(question, chunk.content, max_chunk_chars)}"
        )

    prompt = build_answer_prompt(
        question,
        context_blocks,
        retrieval_question,
        api_context=api_context,
        response_profile=response_profile,
        conversation_context=conversation_context,
        document_scope=document_scope or context_scope_for_answer(contexts),
    )
    answer = generate_validated_answer(
        prompt,
        model=model,
        generation_overrides=generation_overrides,
        source_count=len(contexts),
        api_source_count=count_source_labels(api_context, "NBA API"),
        evidence_text="\n".join(context_blocks) + "\n" + api_context,
        response_profile=response_profile,
    )
    return finalize_answer_citations(
        answer,
        source_count=len(contexts),
        api_source_count=count_source_labels(api_context, "NBA API"),
    )


def answer_with_context_stream(
    question: str,
    contexts: list[ChunkRecord],
    model: str = DEFAULT_CHAT_MODEL,
    max_chunk_chars: int = 450,
    retrieval_question: str | None = None,
    generation_overrides: dict | None = None,
    api_context: str = "",
    response_profile: str = "normal",
    conversation_context: str = "",
    document_scope: str | None = None,
) -> Iterator[str]:
    context_blocks = []
    for idx, chunk in enumerate(contexts, start=1):
        context_blocks.append(
            f"[Fuente {idx}] ({chunk.source_file}, paginas {chunk.page_start}-{chunk.page_end})\n"
            f"{compress_chunk_for_question(question, chunk.content, max_chunk_chars)}"
        )

    prompt = build_answer_prompt(
        question,
        context_blocks,
        retrieval_question,
        api_context=api_context,
        response_profile=response_profile,
        conversation_context=conversation_context,
        document_scope=document_scope or context_scope_for_answer(contexts),
    )
    answer_parts = []
    for payload in ollama_stream(
        "/api/generate",
        {
            "model": model,
            "prompt": prompt,
            "stream": True,
            "options": generation_options(
                generation_overrides,
                response_profile=response_profile,
            ),
        },
    ):
        token = payload.get("response", "")
        if token:
            answer_parts.append(token)
            yield token

    full_answer = "".join(answer_parts).strip()
    if full_answer:
        suffix = citation_suffix_if_missing(full_answer, len(contexts))
        if suffix:
            yield suffix
        api_suffix = api_citation_suffix_if_missing(
            full_answer,
            count_source_labels(api_context, "NBA API") > 0,
        )
        if api_suffix:
            yield api_suffix


def ensure_source_citations(answer: str, source_count: int) -> str:
    suffix = citation_suffix_if_missing(answer, source_count)
    if not suffix:
        return answer
    return f"{answer}{suffix}".strip()


def count_source_labels(text: str, label: str) -> int:
    matches = re.findall(rf"\[{re.escape(label)}\s+(\d+)\]", text, flags=re.IGNORECASE)
    return max((int(value) for value in matches), default=0)


def normalize_citation_brackets(text: str) -> str:
    """Normaliza variantes como (Fuente 1), (Fuentes 1 y 2) o [Fuentes 1, 2] a [Fuente 1] [Fuente 2]."""
    def repl_doc(match: re.Match) -> str:
        nums = re.findall(r"\d+", match.group(0))
        return " ".join(f"[Fuente {num}]" for num in nums)

    def repl_api(match: re.Match) -> str:
        nums = re.findall(r"\d+", match.group(0))
        return " ".join(f"[NBA API {num}]" for num in nums)

    normalized = re.sub(r"[\(\[]Fuentes?\s+[\d,\sye\-]+[\)\]]", repl_doc, text, flags=re.IGNORECASE)
    normalized = re.sub(r"[\(\[]NBA API\s+[\d,\sye\-]+[\)\]]", repl_api, normalized, flags=re.IGNORECASE)
    return normalized


def finalize_answer_citations(
    answer: str,
    source_count: int,
    api_source_count: int = 0,
) -> str:
    """Elimina referencias imposibles y garantiza una cita valida de respaldo."""
    normalized_input = normalize_citation_brackets(answer.strip())

    def keep_document(match: re.Match) -> str:
        return match.group(0) if 1 <= int(match.group(1)) <= source_count else ""

    def keep_api(match: re.Match) -> str:
        return match.group(0) if 1 <= int(match.group(1)) <= api_source_count else ""

    finalized = re.sub(
        r"\[Fuente\s+(\d+)\]",
        keep_document,
        normalized_input,
        flags=re.IGNORECASE,
    )
    finalized = re.sub(
        r"\[NBA API\s+(\d+)\]",
        keep_api,
        finalized,
        flags=re.IGNORECASE,
    )
    finalized = re.sub(r"[ \t]{2,}", " ", finalized).strip()
    finalized = ensure_source_citations(finalized, source_count)
    api_suffix = api_citation_suffix_if_missing(finalized, api_source_count > 0)
    if api_suffix:
        finalized = f"{finalized}{api_suffix}".strip()
    return finalized


def validate_generated_answer(
    answer: str,
    source_count: int,
    api_source_count: int = 0,
    evidence_text: str = "",
) -> list[str]:
    """Valida propiedades verificables antes de publicar una respuesta del LLM."""
    errors: list[str] = []
    stripped = normalize_citation_brackets(answer.strip())
    if not stripped:
        return ["La respuesta esta vacia."]

    document_citations = [
        int(value)
        for value in re.findall(r"\[Fuente\s+(\d+)\]", stripped, flags=re.IGNORECASE)
    ]
    api_citations = [
        int(value)
        for value in re.findall(r"\[NBA API\s+(\d+)\]", stripped, flags=re.IGNORECASE)
    ]
    if source_count > 0 and not document_citations:
        errors.append("Falta al menos una cita documental [Fuente N].")
    invalid_documents = [value for value in document_citations if not 1 <= value <= source_count]
    if invalid_documents:
        errors.append(f"Hay citas documentales fuera de rango: {invalid_documents}.")
    invalid_api = [value for value in api_citations if not 1 <= value <= api_source_count]
    if invalid_api:
        errors.append(f"Hay citas NBA API fuera de rango: {invalid_api}.")
    if api_source_count > 0 and not api_citations and source_count == 0:
        errors.append("Falta al menos una cita de datos vivos [NBA API N].")
    if stripped.endswith((":", ";", ",", "(", "[", "-")):
        errors.append("La respuesta parece truncada.")
    if evidence_text.strip():
        answer_without_citations = re.sub(
            r"\[(?:Fuente|NBA API)\s+\d+\]",
            "",
            stripped,
            flags=re.IGNORECASE,
        )
        answer_numbers = set(re.findall(r"(?<!\w)\d{2,}(?:[.,]\d+)?%?", answer_without_citations))
        normalized_evidence = evidence_text.replace(",", ".")
        unsupported_numbers = sorted(
            value
            for value in answer_numbers
            if value.replace(",", ".") not in normalized_evidence
        )
        if unsupported_numbers:
            errors.append(
                "Hay cifras que no aparecen en el contexto: "
                f"{', '.join(unsupported_numbers)}."
            )
    return errors


def build_correction_prompt(prompt: str, answer: str, errors: list[str]) -> str:
    issues = "\n".join(f"- {error}" for error in errors)
    return (
        f"{prompt}\n\n"
        "La respuesta anterior no paso la validacion:\n"
        f"{issues}\n\n"
        f"Respuesta anterior:\n{answer or '(vacia)'}\n\n"
        "Genera de nuevo la respuesta completa. Corrige todos los problemas, "
        "usa solo las etiquetas de fuente disponibles y no expliques la correccion."
    )


def generate_validated_answer(
    prompt: str,
    model: str,
    generation_overrides: dict | None,
    source_count: int,
    api_source_count: int = 0,
    attempts: int | None = None,
    evidence_text: str = "",
    response_profile: str | None = None,
) -> str:
    remaining = ANSWER_REGENERATION_ATTEMPTS if attempts is None else max(0, attempts)
    current_prompt = prompt
    answer = ""
    while True:
        data = ollama_request(
            "/api/generate",
            {
                "model": model,
                "prompt": current_prompt,
                "stream": False,
                "options": generation_options(
                    generation_overrides,
                    response_profile=response_profile,
                ),
            },
        )
        answer = str(data.get("response") or "").strip()
        errors = validate_generated_answer(
            answer,
            source_count,
            api_source_count,
            evidence_text=evidence_text,
        )
        if not errors or remaining <= 0:
            return answer
        remaining -= 1
        current_prompt = build_correction_prompt(prompt, answer, errors)


def citation_suffix_if_missing(answer: str, source_count: int) -> str:
    if source_count <= 0 or re.search(r"[\(\[]Fuentes?\s+\d+", answer, flags=re.IGNORECASE):
        return ""
    return " [Fuente 1]"


def api_citation_suffix_if_missing(answer: str, has_api_context: bool) -> str:
    if not has_api_context or re.search(r"[\(\[]NBA API\s+\d+", answer, flags=re.IGNORECASE):
        return ""
    return " [NBA API 1]"


def build_answer_prompt(
    question: str,
    context_blocks: list[str],
    retrieval_question: str | None = None,
    api_context: str = "",
    response_profile: str = "normal",
    conversation_context: str = "",
    document_scope: str = "nba",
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
    equivalence_note = "" if document_scope == "user" else build_equivalence_note(question)
    context_prefix = ""
    if equivalence_note:
        context_prefix = f"Nota de normalizacion: {equivalence_note.strip()}\n\n"
    static_context = "\n\n".join(context_blocks)
    live_context = api_context.strip()
    live_context_block = ""
    if live_context:
        live_context_block = (
            "\n\nDatos vivos de NBA Stats API:\n\n"
            f"{live_context}\n\n"
            "Usa estos datos para preguntas sobre resultados, clasificaciones, plantillas "
            "o estadísticas actuales. No los cites como PDF; si los mencionas, usa la etiqueta "
            "[NBA API N]."
        )
    recent_conversation = conversation_context.strip()
    conversation_block = ""
    if recent_conversation:
        evidence_rule = (
            "las afirmaciones deben apoyarse en los documentos recuperados."
            if document_scope == "user"
            else "las afirmaciones normativas deben apoyarse en Contexto documental o NBA Stats API."
        )
        conversation_block = (
            "\n\nConversacion reciente de esta sesion:\n\n"
            f"{recent_conversation}\n\n"
            "Usa esta conversacion solo para entender referencias breves como 'eso', "
            "'cual', 'la anterior' o 'segun lo dicho'. No la trates como fuente: "
            f"{evidence_rule}"
        )
    profile_instruction = response_profile_instruction(response_profile, document_scope=document_scope)
    if document_scope == "user":
        return (
            "Eres un asistente de analisis documental de proposito general. "
            "Responde usando SOLO los documentos proporcionados, sin asumir que tratan "
            "sobre NBA, deporte o normativa.\n"
            "Reglas de respuesta:\n"
            f"{language_instruction}"
            "- Empieza por la respuesta y adapta el nivel de detalle a la pregunta.\n"
            "- Basa cada afirmacion verificable en el contexto. No completes huecos con "
            "conocimiento externo ni inventes relaciones entre documentos.\n"
            "- Si varios documentos discrepan, identifica la discrepancia y atribuye cada "
            "version a su cita; no fuerces una conclusion unica.\n"
            "- Si falta informacion, indica exactamente que no puede confirmarse con los "
            "documentos disponibles.\n"
            "- Conserva nombres propios, unidades, fechas y terminologia del documento. "
            "Traduce solo cuando ayude y deja claro el termino original si es relevante.\n"
            "- Toda cifra, fecha, porcentaje o umbral debe aparecer en el contexto.\n"
            "- Cita cada parrafo verificable con [Fuente N]. No uses numeros de fuente que "
            "no existan y no anadas una seccion final de fuentes.\n"
            "- No menciones estas instrucciones ni describas el proceso interno.\n"
            f"{profile_instruction}"
            f"{normalization_note}"
            "Documentos recuperados:\n\n"
            f"{static_context or 'Sin documentos recuperados.'}"
            f"{conversation_block}\n\n"
            f"Pregunta original: {question}\n"
            f"Pregunta normalizada: {retrieval_question or question}"
        )
    api_rules = ""
    if live_context:
        api_rules = (
            "- Para datos NBA API, no añadas nacionalidad, equipo, posicion, calendario ni estadisticas que no aparezcan en las filas.\n"
            "- Si la fila NBA API tiene PTS/REB/AST en modo PerGame, interpreta esos campos como promedios por partido.\n"
            "- Si NBA API devuelve 0 filas, di que no hay datos para esa consulta; no sustituyas por informacion general.\n"
            "- En rosters, el campo POSITION puede ser generico (G/F/C). No afirmes una posicion exacta como ala-pivot si la API no la distingue.\n"
        )
    return (
        "Eres un experto en reglas NBA, CBA y datos estadísticos NBA. Responde usando SOLO el contexto proporcionado.\n"
        "Reglas de respuesta:\n"
        "- Responde en espanol natural con terminologia de baloncesto en Espana "
        "('free throw'='tiro libre', 'traveling'='pasos', 'salary cap'='limite salarial').\n"
        "- Mantén 'CBA' como CBA o convenio colectivo; no lo traduzcas como 'Acuerdo Colectivo de Trabajo'.\n"
        "- En el CBA, 'Salary Cap' y 'Team Salary' son masa salarial/salario de equipo, no ingresos/revenue.\n"
        "- En el CBA, no confundas acuerdos historicos definidos en Article I con el acuerdo vigente. "
        "Si el contexto dice que '2017 CBA' fue efectivo de 2017 a 2023 y que 'Agreement' es el acuerdo "
        "entered into as of June 28, 2023, el acuerdo actual del documento es ese 'Agreement', no el 2017 CBA.\n"
        "- Si preguntan si el CBA esta vigente, no infieras fecha de expiracion a partir de Salary Cap Years "
        "u otros importes. Di solo lo que aparece en el contexto sobre el 2017 CBA y el Agreement de June 28, 2023.\n"
        "- Empieza por la respuesta, no por una lista de fuentes.\n"
        "- No escribas frases del tipo '[Fuente 1] define...' o '[Fuente 2] especifica...'. "
        "Explica la idea directamente y coloca la cita al final de la frase o parrafo.\n"
        "- Si la pregunta pide 'a que se refiere X con Y' o 'que significa Y', responde Y directamente; "
        "no cambies el foco al documento completo.\n"
        "- Si la pregunta de seguimiento pide 'cual es' o 'cual conducta', identifica el concepto o conducta concreta "
        "si aparece en las fuentes; no contestes solo con un numero de articulo, seccion o pagina.\n"
        "- Responde solo al concepto preguntado; menciona conceptos vecinos solo si son necesarios para definirlo o compararlo.\n"
        "- Adapta la longitud a la pregunta: responde de forma breve si es directa y desarrolla condiciones o excepciones cuando cambien la respuesta.\n"
        "- En comparaciones, usa vinetas o una tabla compacta solo si hacen la diferencia mas clara.\n"
        "- Toda cifra, fecha, porcentaje, umbral o excepcion debe aparecer literalmente en el contexto; si no aparece, indica que no se puede confirmar.\n"
        "- Distingue con claridad entre regla general, excepcion y ejemplo. No presentes un ejemplo como si fuera la regla.\n"
        "- Si las fuentes recuperadas discrepan o no bastan, explica la limitacion en una frase concreta.\n"
        "- No repitas ideas, no rellenes, no inventes. Si el contexto no lo dice claramente, dilo.\n"
        "- Si el usuario pregunta con tono informal, mantén una respuesta clara y natural, sin sonar a informe.\n"
        f"{api_rules}"
        "- Cita con moderacion y precision: cita cada parrafo que contenga afirmaciones verificables; "
        "normalmente basta una cita al final del parrafo. "
        "No cites cada frase si el mismo parrafo usa la misma evidencia.\n"
        "- Cita solo con etiquetas [Fuente N]"
        + ("; para datos vivos usa [NBA API N]" if live_context else "")
        + ". No copies nombres de PDF ni paginas en el cuerpo. "
        "No añadas una seccion final llamada 'Fuentes'; la interfaz ya muestra las fuentes.\n"
        f"{profile_instruction}"
        f"{language_instruction}"
        "Trata equivalentes espanol/ingles como el mismo concepto. Prioriza PDFs sobre glosario cuando se pregunte por documentos.\n\n"
        f"{normalization_note}{equivalence_note}"
        f"Contexto documental:\n\n{context_prefix}{static_context or 'Sin fuentes documentales recuperadas.'}"
        f"{live_context_block}"
        f"{conversation_block}\n\n"
        f"Pregunta original: {question}\n"
        f"Pregunta normalizada: {retrieval_question or question}"
    )


def context_scope_for_answer(contexts: list[ChunkRecord]) -> str:
    if contexts and all(source_kind_for_file(chunk.source_file) == "user" for chunk in contexts):
        return "user"
    return "nba"


def response_profile_instruction(response_profile: str, document_scope: str = "nba") -> str:
    normalized = (response_profile or "normal").strip().lower()
    if normalized == "fast":
        return (
            "- Perfil Rapida: prioriza respuesta directa, una idea principal y cero contexto accesorio.\n"
        )
    if normalized == "precise":
        return (
            "- Perfil Precisa: incluye condiciones, excepciones relevantes y una comparacion compacta cuando ayude.\n"
        )
    if normalized == "expert":
        if document_scope == "user":
            return (
                "- Perfil Tecnica: utiliza la terminologia exacta de los documentos recuperados, "
                "separa regla base, excepciones o condiciones y efecto practico cuando el texto lo permita. "
                "Si falta una cifra, requisito o condicion exacta, indicalo sin inferirlo.\n"
            )
        return (
            "- Perfil Tecnica: responde para alguien que ya entiende la NBA. Usa terminologia tecnica "
            "sin simplificar en exceso: cap hold, apron, exception, Team Salary, Tax Level, Bird rights, "
            "restricted/free agency, Rule/Section o Article/Section si aparecen en el contexto.\n"
            "- En modo tecnico, separa regla base, excepciones/condiciones y efecto practico si el contexto lo permite. "
            "Si falta una cifra, threshold o condicion exacta, dilo en vez de inferirla.\n"
        )
    if normalized == "gemma4":
        return (
            "- Perfil Gemma 4 E2B: da una respuesta clara y bien estructurada, con detalle suficiente "
            "pero sin alargar si el contexto ya responde la pregunta. No anadas datos externos si no aparecen en las fuentes o en NBA Stats.\n"
        )
    if normalized == "phi4":
        return (
            "- Perfil Phi-4 Mini: da una respuesta rigurosa, clara y fiel al contexto documental. "
            "Cita fielmente cada afirmacion con [Fuente N] y responde sin especular ni introducir datos no verificados.\n"
        )
    return (
        "- Perfil Normal: equilibra claridad y detalle, con una respuesta suficiente para uso diario.\n"
    )


def looks_like_spanish(text: str) -> bool:
    lowered = text.lower()
    markers = (
        "¿",
        "¡",
        "qué",
        "que ",
        "cuál",
        "cual ",
        "quién",
        "quien ",
        "cuándo",
        "cuando ",
        "dónde",
        "donde ",
        "cómo",
        "como ",
        "regla",
        "pasos",
        "falta",
        "salario",
        "vigente",
        "actual",
        "documento",
        "archivo",
        "resume",
        "explica",
        "según",
        "segun ",
        "sobre ",
        "el ",
        "la ",
        "los ",
        "las ",
        "del ",
    )
    return any(marker in lowered for marker in markers)


def build_vector_search_query(text: str) -> str:
    if not ENABLE_QUERY_TRANSLATION:
        return text
    return translate_to_english_for_retrieval(text)


def translate_to_english_for_retrieval(text: str, model: str = DEFAULT_CHAT_MODEL) -> str:
    if not looks_like_spanish(text):
        return text
    prompt = (
        "Translate the following basketball-related text to English. "
        "Return ONLY the English translation, without any explanations, quotes, or additional text. "
        f"Text to translate: {text}"
    )
    try:
        data = ollama_request(
            "/api/generate",
            {"model": model, "prompt": prompt, "stream": False, "options": TRANSLATION_GENERATION_OPTIONS},
        )
        translated = data.get("response", "").strip()
        if translated:
            return translated
    except Exception:
        pass
    return text


def build_equivalence_note(question: str) -> str:
    source_preference = detect_source_preference(question)
    target = extract_definition_target(question)
    lowered = question.lower()
    extra_notes = []
    if "luxury tax" in lowered or "impuesto de lujo" in lowered:
        extra_notes.append(
            "En el CBA, interpreta 'luxury tax' como el sistema descrito mediante "
            "'Tax Level', 'tax' y la obligacion de pagar tax cuando Team Salary "
            "exceeds the Tax Level."
        )
    if "bargain" in lowered or "bargaining" in lowered or "negociacion colectiva" in lowered or "negociación colectiva" in lowered:
        extra_notes.append(
            "En el CBA, interpreta 'bargain'/'bargaining' como collective bargaining: "
            "negociacion colectiva entre la NBA y la Players Association. "
            "No lo traduzcas como ganga ni centres la respuesta en explicar todo el CBA."
        )
    if not target:
        if not extra_notes:
            return ""
        return "Equivalencia terminologica obligatoria para esta pregunta: " + " ".join(extra_notes) + "\n\n"
    variants = definition_target_variants(target, source_preference)
    normalized_target = sanitize_definition_target(target)
    alternate_variants = [variant for variant in variants if variant.lower() != normalized_target.lower()]
    if not alternate_variants and not extra_notes:
        return ""
    joined = ", ".join(alternate_variants[:4])
    note_parts = []
    if joined:
        note_parts.append(
            f"trata '{normalized_target}' y {joined} como el mismo concepto en el documento. "
            f"Si el contexto habla de {joined}, responde la pregunta sobre '{normalized_target}'."
        )
    note_parts.extend(extra_notes)
    return "Equivalencia terminologica obligatoria para esta pregunta: " + " ".join(note_parts) + "\n\n"


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def normalize_embedding(vec: list[float]) -> list[float]:
    """Normaliza un embedding a norma L2=1 para dot-product ~ cosine."""
    if not vec:
        return vec
    norm = math.sqrt(sum(value * value for value in vec))
    if norm == 0.0:
        return vec
    return [value / norm for value in vec]


def dot_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Similitud por producto escalar; asume vectores ya normalizados."""
    if not vec_a or not vec_b:
        return 0.0
    return sum(a * b for a, b in zip(vec_a, vec_b))


def fold_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def fold_for_search_preserve_len(text: str) -> str:
    """Devuelve texto en minusculas sin tildes manteniendo 1:1 los indices sobre NFC."""
    folded_chars: list[str] = []
    for ch in text:
        base = "".join(
            part for part in unicodedata.normalize("NFKD", ch) if not unicodedata.combining(part)
        )
        folded_chars.append(base[0].lower() if len(base) == 1 else ch.lower())
    return "".join(folded_chars)


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", fold_accents(text.lower()))


def informative_tokens(text: str) -> set[str]:
    return {token for token in tokenize(text) if token not in STOPWORDS and len(token) > 2}


def compress_chunk_for_question(question: str, content: str, max_chars: int) -> str:
    compact = unicodedata.normalize("NFC", content.replace("\n", " ").strip())
    if len(compact) <= max_chars:
        return compact

    lowered_content = fold_for_search_preserve_len(compact)
    is_user_doc = lowered_content.startswith("document:") and "nba collective bargaining" not in lowered_content[:80] and "official nba playing rules" not in lowered_content[:80]
    target = None if is_user_doc else extract_definition_target(question)
    if target:
        definition_patterns = definition_patterns_for_question(
            question, detect_source_preference(question)
        )
        for pattern in definition_patterns:
            position = lowered_content.find(fold_for_search_preserve_len(pattern))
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
    if question_tokens:
        # Encuentra la ventana con mayor densidad de tokens distintos de la pregunta
        match_positions: list[tuple[int, str]] = []
        for token in question_tokens:
            for m in re.finditer(rf"(?<![a-z0-9]){re.escape(token)}(?![a-z0-9])", lowered_content):
                match_positions.append((m.start(), token))
        if match_positions:
            match_positions.sort()
            best_pos = match_positions[0][0]
            best_score: tuple[int, int] = (-1, -1)
            for pos, _ in match_positions:
                win_start = max(0, pos - (max_chars // 3))
                win_end = min(len(compact), win_start + max_chars)
                in_window = [tok for p, tok in match_positions if win_start <= p < win_end]
                candidate_score = (len(set(in_window)), len(in_window))
                if candidate_score > best_score:
                    best_score = candidate_score
                    best_pos = pos
            start = max(0, best_pos - (max_chars // 3))
            if start > 0:
                space = compact.rfind(" ", max(0, start - 24), start + 1)
                if space != -1:
                    start = space + 1
            end = min(len(compact), start + max_chars)
            if end < len(compact):
                space = compact.rfind(" ", max(start + max_chars // 2, end - 30), end)
                if space != -1:
                    end = space
            snippet = compact[start:end].strip()
            if start > 0:
                snippet = "..." + snippet
            if end < len(compact):
                snippet = snippet + "..."
            return snippet

        for token in question_tokens:
            position = lowered_content.find(token)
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
    if source_preference is None:
        glossary_context = glossary_definition_context(target_variants)
        if glossary_context:
            return glossary_context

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
            if not window_text or score < 5.0:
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
        return glossary_definition_context(target_variants)
    return best_match[1]


def glossary_definition_context(target_variants: list[str]) -> ChunkRecord | None:
    for variant in target_variants:
        normalized = variant.lower().strip()
        content = DOMAIN_GLOSSARY.get(normalized)
        if content:
            return ChunkRecord(
                source_file="Glosario del asistente",
                page_start=1,
                page_end=1,
                chunk_index=-1,
                content=content,
                embedding=[],
            )
    return None


def is_glossary_context(chunk: ChunkRecord) -> bool:
    return chunk.source_file == "Glosario del asistente"


def chunk_mentions_any_variant(chunk: ChunkRecord, variants: list[str]) -> bool:
    lowered = chunk.content.lower()
    return any(variant.lower() in lowered for variant in variants if variant.strip())


def should_answer_from_glossary_only(question: str) -> bool:
    lowered = question.lower().strip()
    document_intent_terms = (
        "que dice",
        "qué dice",
        "segun",
        "según",
        "cba",
        "documento",
        "documentos",
        "regla",
        "reglas",
        "aplica",
        "aplican",
        "oficial",
        "official",
        "rules",
        "under",
        "according",
        "aparece",
    )
    if any(term in lowered for term in document_intent_terms):
        return False
    definition_starts = (
        "que es ",
        "qué es ",
        "que significa ",
        "qué significa ",
        "what is ",
        "what does ",
        "define ",
        "defineme ",
        "defíneme ",
    )
    return any(lowered.startswith(prefix) for prefix in definition_starts)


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
            escaped_variant = re.escape(variant.lower())
            if re.search(rf"\bmeans\s+(?:the\s+|this\s+|an?\s+)?{escaped_variant}", vicinity):
                score += 2.5
            if "following meanings" in vicinity and "means" in vicinity:
                score += 0.8
            if (
                "collective bargaining" in variant.lower()
                and "between the nba and the players association" in vicinity
            ):
                score += 2.0
            if variant.lower() in {"luxury tax", "tax", "tax level"} and "required to pay a tax" in vicinity:
                score += 4.0
            if variant.lower() in {"luxury tax", "tax", "tax level"} and "exceeds the tax level" in vicinity:
                score += 2.0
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
    if source_preference == "user":
        # Los documentos subidos son de dominio abierto: no introducimos
        # sinonimos ni glosarios especificos de NBA/CBA en su consulta.
        return question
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
    if source_preference == "user":
        lowered = chunk.source_file.lower()
        return lowered.startswith("user/") or lowered.startswith("uploads/")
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
        "tax level",
        "first apron",
        "second apron",
        "tax apron",
        "required to pay a tax",
        "team salary exceeds the tax level",
        "maximum allowable team salary",
        "minimum team salary",
        "free agent amount",
        "traded player exception",
        "coach's challenge",
        "instant replay review",
        "qualifying offer",
        "right of first refusal",
        "restricted free agent",
        "qualifying veteran free agent exception",
        "collective bargaining agreement",
        "collective bargaining",
        "nba and the players association",
        "players association",
        "play-in",
        "in-season tournament",
        "nba cup",
    ):
        if phrase in lowered_question and phrase in lowered_content:
            exact_phrase_bonus += 1.0

    term_bonus = 0.0
    folded_content = fold_accents(lowered_content)
    for term in question_tokens:
        if term in folded_content:
            term_bonus += 0.2

    return (len(shared) / len(question_tokens)) + exact_phrase_bonus + term_bonus


def topic_focus_score(question: str, content: str, source_preference: str | None = None) -> float:
    if source_preference == "user":
        return 0.0
    target = extract_definition_target(question)
    variants = definition_target_variants(target, source_preference or detect_source_preference(question)) if target else []
    lowered_content = content.lower()
    score = 0.0

    for variant in variants:
        lowered_variant = variant.lower().strip()
        if lowered_variant and lowered_variant in lowered_content:
            score += 0.7
        for pattern in definition_patterns_for_target(lowered_variant):
            if pattern.lower() in lowered_content:
                score += 1.4

    lowered_question = question.lower()
    legal_patterns = (
        "means",
        "shall",
        "maximum allowable team salary",
        "minimum team salary",
        "required to pay a tax",
        "exceeds the tax level",
        "tax level",
        "apron",
        "first apron",
        "second apron",
        "free agent amount",
        "right of first refusal",
        "traded player exception",
        "exception",
        "section",
        "rule no.",
    )
    if any(token in lowered_question for token in ("que dice", "qué dice", "according", "define", "what is")):
        score += sum(0.12 for pattern in legal_patterns if pattern in lowered_content)
    return score


def extract_definition_target(question: str) -> str | None:
    patterns = [
        r"¿?\s*what are (?:the )?(.+?)\??$",
        r"¿?\s*what is (?:the )?(.+?)\??$",
        r"¿?\s*what is (?:an?|the )?(.+?)\??$",
        r"¿?\s*what does (?:the )?(.+?) mean\??$",
        r"¿?\s*a\s+qu[eé]\s+se\s+refiere\s+.+?\s+con\s+(.+?)\??$",
        r"¿?\s*qu[eé]\s+quiere\s+decir\s+.+?\s+con\s+(.+?)\??$",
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
        r"a que se refiere .+? con (.+?)\??$",
        r"que quiere decir .+? con (.+?)\??$",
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
    # "Que dice el CBA sobre el salary cap?" or "Hablame del draft".
    explicit_terms: set[str] = (
        set(CBA_DEFINITION_ALIASES)
        | set(RULES_DEFINITION_ALIASES)
        | set(DOMAIN_GLOSSARY)
        | set(DOMAIN_GLOSSARY_ALIASES)
    )
    for aliases in CBA_DEFINITION_ALIASES.values():
        explicit_terms.update(alias.lower() for alias in aliases)
    for aliases in RULES_DEFINITION_ALIASES.values():
        explicit_terms.update(alias.lower() for alias in aliases)
    for aliases in DOMAIN_GLOSSARY_ALIASES.values():
        explicit_terms.update(alias.lower() for alias in aliases)

    matched_terms = [
        term for term in explicit_terms
        if term and term not in FALLBACK_DEFINITION_EXCLUDED_TERMS and term in lowered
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
        f"referred to as a “{normalized_target}”",
        f"referred to as a \"{normalized_target}\"",
        f"referred to as \"{normalized_target}\"",
        f"referred to as “{normalized_target}”",
        f"referred to as a ‘{normalized_target}’",
        f"referred to as ‘{normalized_target}’",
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
    for alias in DOMAIN_GLOSSARY_ALIASES.get(normalized, []):
        if alias.lower() not in variants:
            variants.append(alias.lower())
    return variants


def chunk_identity(chunk: ChunkRecord) -> tuple[str, int, int, int]:
    return (
        chunk.source_file,
        chunk.page_start,
        chunk.page_end,
        chunk.chunk_index,
    )


def merge_chunk_records(left: ChunkRecord, right: ChunkRecord) -> ChunkRecord:
    embedding = left.embedding or right.embedding
    content = left.content if len(left.content) >= len(right.content) else right.content
    return ChunkRecord(
        source_file=left.source_file,
        page_start=left.page_start,
        page_end=left.page_end,
        chunk_index=left.chunk_index,
        content=content,
        embedding=embedding,
        score=max(left.score, right.score),
    )


def reciprocal_rank_fusion(
    rankings: list[list[ChunkRecord]],
    rrf_k: int = RRF_K,
) -> list[ChunkRecord]:
    fused_scores: dict[tuple[str, int, int, int], float] = {}
    merged_records: dict[tuple[str, int, int, int], ChunkRecord] = {}

    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            key = chunk_identity(chunk)
            fused_scores[key] = fused_scores.get(key, 0.0) + (1.0 / (rrf_k + rank))
            if key in merged_records:
                merged_records[key] = merge_chunk_records(merged_records[key], chunk)
            else:
                merged_records[key] = chunk

    ordered_keys = sorted(fused_scores, key=lambda key: fused_scores[key], reverse=True)
    return [merged_records[key] for key in ordered_keys]


def document_structural_priority_score(question: str, content: str) -> float:
    """Prioriza secciones sustantivas sobre listas procedimentales/administrativas."""
    lowered_q = question.lower()
    lowered_c = content.lower()
    score = 0.0

    # Reglamento NBA (Playing Rules)
    if "official nba playing rules" in lowered_c or "rule no." in lowered_c:
        asks_replay = any(
            term in lowered_q
            for term in (
                "instant replay",
                "replay",
                "repeticion",
                "repetición",
                "challenge",
                "desafio",
                "desafío",
                "revision",
                "revisión",
                "revisar",
                "monitor",
                "impugnar",
            )
        )
        is_replay_section = (
            "rule no. 13—instant replay" in lowered_c
            or "rule no. 14—coach’s challenge" in lowered_c
            or "rule no. 14—coach" in lowered_c
        )
        if not asks_replay and is_replay_section:
            # Las reglas 13 y 14 citan todas las violaciones de pasada; penalizar en consultas de juego directo
            score -= 0.30
        elif not asks_replay and any(
            sec in lowered_c
            for sec in ("rule no. 4", "rule no. 10", "rule no. 11", "rule no. 12")
        ):
            score += 0.20
        elif asks_replay and is_replay_section:
            score += 0.25

    # Convenio colectivo NBA (CBA)
    if "collective bargaining agreement" in lowered_c or "article vii" in lowered_c:
        asks_exception = any(
            term in lowered_q
            for term in (
                "exception",
                "excepcion",
                "excepción",
                "mid-level",
                "mid level",
                "mle",
                "bi-annual",
                "trade exception",
                "traded player",
            )
        )
        if asks_exception:
            if "section 6. exceptions to the salary cap" in lowered_c or "section 6" in lowered_c:
                score += 0.25
                if any(t in lowered_q for t in ("luxury tax", "tax", "impuesto")):
                    if "taxpayer mid-level" in lowered_c:
                        score += 0.20
            elif "section 2. salary cap" in lowered_c or "section 2." in lowered_c:
                score -= 0.15

    return score


def rank_chunks(
    question: str,
    question_embedding: list[float],
    chunks: list[ChunkRecord],
    top_k: int,
    source_preference: str | None = None,
    use_mmr: bool = DEFAULT_USE_MMR,
    mmr_lambda: float = DEFAULT_MMR_LAMBDA,
    preselect_candidates: int = DEFAULT_PRESELECT_CANDIDATES,
) -> list[ChunkRecord]:
    filtered_chunks = [
        chunk for chunk in chunks if source_matches(chunk, source_preference)
    ]
    candidate_chunks = filtered_chunks or chunks

    def base_score(chunk: ChunkRecord) -> float:
        # Coseno es robusto aunque el indice venga sin normalizar.
        semantic = chunk.score if chunk.score else cosine_similarity(question_embedding, chunk.embedding)
        lexical = lexical_overlap_score(question, chunk.content)
        is_user_chunk = source_preference == "user" or source_kind_for_file(chunk.source_file) == "user"
        if is_user_chunk:
            source_bonus = 0.15 if source_preference == "user" and source_matches(chunk, "user") else 0.0
            return semantic + (0.65 * lexical) + source_bonus
        definition = definition_pattern_score(question, chunk.content)
        focus = topic_focus_score(question, chunk.content, source_preference=source_preference)
        source_bonus = (
            0.15 if source_matches(chunk, source_preference) and source_preference else 0.0
        )
        struct_score = document_structural_priority_score(question, chunk.content)
        # Señal híbrida: semántica para amplitud, foco léxico para documentos legales.
        return semantic + (0.65 * lexical) + definition + (0.45 * focus) + source_bonus + struct_score

    ranked = sorted(candidate_chunks, key=base_score, reverse=True)
    preselected = ranked[: min(preselect_candidates, len(ranked))]
    if not use_mmr or top_k <= 1:
        selected: list[ChunkRecord] = []
        for candidate in preselected:
            if any(chunks_too_similar(candidate, existing) for existing in selected):
                continue
            selected.append(candidate)
            if len(selected) >= top_k:
                break
        return selected

    # MMR: maximiza relevancia a la query y diversidad entre chunks.
    selected: list[ChunkRecord] = []
    pool = list(preselected)
    while pool and len(selected) < top_k:
        best_idx = 0
        best_value = -1e9
        for idx, candidate in enumerate(pool):
            rel = base_score(candidate)
            if not selected:
                value = rel
            else:
                similarities = [
                    cosine_similarity(candidate.embedding, chosen.embedding)
                    for chosen in selected
                    if candidate.embedding and chosen.embedding
                ]
                diversity = max(similarities) if similarities else 0.0
                value = (mmr_lambda * rel) - ((1.0 - mmr_lambda) * diversity)
            if value > best_value:
                best_value = value
                best_idx = idx
        best = pool.pop(best_idx)
        if any(chunks_too_similar(best, existing) for existing in selected):
            continue
        selected.append(best)
    return selected


@lru_cache(maxsize=2)
def load_specialized_reranker(model: str):
    try:
        from sentence_transformers import CrossEncoder  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise RagError(
            "Falta sentence-transformers para usar RAG_SPECIALIZED_RERANKER_MODEL. "
            "Instala la dependencia o deja la variable vacia."
        ) from exc
    return CrossEncoder(model)


def rerank_chunks_with_specialized_model(
    question: str,
    chunks: list[ChunkRecord],
    max_chunk_chars: int,
    model: str,
    candidate_limit: int = 12,
) -> list[ChunkRecord]:
    if not chunks or not model.strip():
        return chunks
    limit = max(1, min(candidate_limit, len(chunks)))
    candidates = chunks[:limit]
    try:
        reranker = load_specialized_reranker(model.strip())
        pairs = [
            (question, compress_chunk_for_question(question, chunk.content, max_chunk_chars))
            for chunk in candidates
        ]
        scores = [float(score) for score in reranker.predict(pairs)]
    except Exception:
        return chunks

    ordered = [
        chunk
        for _, chunk in sorted(
            zip(scores, candidates),
            key=lambda item: item[0],
            reverse=True,
        )
    ]
    return [*ordered, *chunks[limit:]]


def rerank_chunks_with_llm(
    question: str,
    retrieval_question: str,
    chunks: list[ChunkRecord],
    max_chunk_chars: int,
    model: str,
    candidate_limit: int = 12,
) -> list[ChunkRecord]:
    """Re-ranking ligero (opcional) usando el modelo chat como juez.

    Diseñado para ser robusto: si falla el parseo, devuelve el orden original.
    """
    if not chunks:
        return chunks
    limit = max(1, min(candidate_limit, len(chunks)))
    candidates = chunks[:limit]
    items = []
    for idx, chunk in enumerate(candidates, start=1):
        preview = compress_chunk_for_question(question, chunk.content, max_chunk_chars)
        items.append(
            {
                "id": idx,
                "source_file": chunk.source_file,
                "pages": f"{chunk.page_start}-{chunk.page_end}",
                "text": preview,
            }
        )

    judge_prompt = (
        "Eres un reranker para un sistema RAG. "
        "Devuelve SOLO JSON valido con esta forma exacta:\n"
        '{"order":[1,2,3]}\n\n'
        "Reglas:\n"
        "- 'order' debe contener EXACTAMENTE los ids disponibles, sin repetir.\n"
        "- Ordena por mayor utilidad para responder la pregunta con evidencia.\n"
        "- Prioriza definiciones explícitas (\"means\", \"referred to as\") y reglas/cifras.\n\n"
        f"Pregunta: {question}\n"
        f"Consulta de recuperacion: {retrieval_question}\n\n"
        f"Candidatos (JSON): {json.dumps(items, ensure_ascii=False)}"
    )
    try:
        data = ollama_request(
            "/api/generate",
            {
                "model": model,
                "prompt": judge_prompt,
                "stream": False,
                "options": {
                    **FAST_GENERATION_OPTIONS,
                    "temperature": 0.0,
                    "num_predict": 140,
                },
            },
        )
        raw = str(data.get("response", "")).strip()
        match = re.search(r"\{[\s\S]*\}", raw)
        payload = json.loads(match.group(0) if match else raw)
        order = payload.get("order")
        if not isinstance(order, list):
            return chunks
        normalized = [int(value) for value in order]
        expected = set(range(1, limit + 1))
        if set(normalized) != expected:
            return chunks
        reranked = [candidates[i - 1] for i in normalized]
        return [*reranked, *chunks[limit:]]
    except Exception:
        return chunks


def chunks_too_similar(left: ChunkRecord, right: ChunkRecord) -> bool:
    if left.source_file != right.source_file:
        return False
    left_tokens = informative_tokens(left.content)
    right_tokens = informative_tokens(right.content)
    if not left_tokens or not right_tokens:
        return False
    jaccard = len(left_tokens & right_tokens) / max(
        1, len(left_tokens | right_tokens)
    )
    return jaccard >= 0.85
