#!/usr/bin/env python3
"""UI web local tipo chatbot para consultar el RAG NBA."""

from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
WEB_DIR = PROJECT_ROOT / "web"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rag_core import (  # noqa: E402
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBED_MODEL,
    QDRANT_COLLECTION,
    QDRANT_URL,
    RagError,
    answer_with_context_stream,
    compress_chunk_for_question,
    index_stats,
    estimate_query_impact,
    impact_assumptions,
    local_acceleration_status,
    model_catalog,
    ollama_runtime_config,
    qdrant_count,
    qdrant_ensure_payload_indexes,
    qdrant_is_available,
    qdrant_source_stats,
    retrieve_context,
    resolve_vector_backend,
    response_profile_catalog,
)
from ragcore.nba_tools import (  # noqa: E402
    deterministic_api_answer,
    maybe_fetch_nba_api,
    nba_api_results_to_dict,
    nba_api_results_to_prompt,
)
from ragcore.qdrant_runtime import ManagedQdrant, QDRANT_LOG, QDRANT_STORAGE  # noqa: E402

STATUS_CACHE_SECONDS = 3.0
_STATUS_CACHE: tuple[float, dict] | None = None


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
            "La web seguira usando SQLite si existe indice local."
        )
    return managed_qdrant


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
    )
    return any(term in lowered for term in document_terms)


class RagWebHandler(BaseHTTPRequestHandler):
    server_version = "NbaRagWeb/1.0"

    def do_GET(self) -> None:  # noqa: N802
        if self.path == "/api/status":
            self.write_json(runtime_status())
            return
        if self.path == "/api/models":
            self.write_json(model_catalog())
            return
        if self.path in {"/", "/index.html"}:
            self.serve_file(WEB_DIR / "index.html")
            return
        if self.path.startswith("/static/"):
            relative = self.path.removeprefix("/static/")
            target = (WEB_DIR / "static" / relative).resolve()
            static_root = (WEB_DIR / "static").resolve()
            if static_root not in target.parents:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            self.serve_file(target)
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self) -> None:  # noqa: N802
        if self.path == "/api/ask-stream":
            self.handle_ask_stream()
            return
        self.send_error(HTTPStatus.NOT_FOUND)

    def handle_ask_stream(self) -> None:
        started_at = time.perf_counter()
        payload = self.read_json_body()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

        try:
            question = str(payload.get("question", "")).strip()
            if not question:
                raise RagError("Escribe una pregunta antes de consultar.")

            mode = str(payload.get("mode", "answer"))
            response_profile = str(payload.get("responseProfile", "normal")).strip() or "normal"
            profile_catalog = response_profile_catalog()
            if response_profile not in profile_catalog:
                response_profile = "normal"
            profile_config = profile_catalog.get(response_profile, profile_catalog["normal"])
            source = str(payload.get("source", "auto"))
            top_k = bounded_int(payload.get("topK"), int(profile_config["top_k"]), 1, 10)
            max_chunk_chars = bounded_int(
                payload.get("maxChunkChars"),
                int(profile_config["max_chunk_chars"]),
                160,
                1600,
            )
            max_predict = bounded_int(payload.get("maxPredict"), int(profile_config["num_predict"]), 64, 2048)
            num_ctx = bounded_int(payload.get("numCtx"), int(profile_config["num_ctx"]), 512, 8192)
            temperature = bounded_float(
                payload.get("temperature"),
                float(profile_config.get("temperature", 0.1)),
                0.0,
                1.0,
            )
            model = str(payload.get("model") or profile_config.get("model") or DEFAULT_CHAT_MODEL).strip()
            embedding_model = str(
                payload.get("embeddingModel") or DEFAULT_EMBED_MODEL
            ).strip()
            use_mmr = bool(payload.get("useMMR", True))
            enable_rerank = bool(payload.get("enableRerank", profile_config.get("enable_rerank", False)))
            if mode == "context":
                enable_rerank = False
            mmr_lambda_raw = payload.get("mmrLambda")
            rerank_model = str(payload.get("rerankModel") or model).strip()
            extra_kwargs: dict = {
                "use_mmr": use_mmr,
                "enable_llm_rerank": enable_rerank,
                "rerank_model": rerank_model,
            }
            generation_overrides = {
                "num_ctx": num_ctx,
                "num_predict": max_predict,
                "temperature": temperature,
            }
            if mmr_lambda_raw is not None:
                try:
                    mmr_lambda = float(mmr_lambda_raw)
                except (TypeError, ValueError):
                    raise RagError("mmrLambda debe ser un numero entre 0 y 1.")
                extra_kwargs["mmr_lambda"] = mmr_lambda

            api_started_at = time.perf_counter()
            api_results = maybe_fetch_nba_api(question)
            api_elapsed = time.perf_counter() - api_started_at
            api_context = nba_api_results_to_prompt(api_results)
            api_payload = nba_api_results_to_dict(api_results)
            use_document_retrieval = should_retrieve_documents(
                question,
                mode,
                bool(api_results),
            )

            retrieval_started_at = time.perf_counter()
            if not use_document_retrieval:
                contexts = []
                source_preference = "nba-api"
                retrieval_question = question
                total_chunks = 0
            elif mode == "compare":
                first = retrieve_context(
                    question,
                    top_k=max(1, min(2, top_k)),
                    source="rules",
                    embedding_model=embedding_model,
                    max_chunk_chars=max_chunk_chars,
                    **extra_kwargs,
                )
                second = retrieve_context(
                    question,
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
                    question,
                    top_k=top_k,
                    source=source,
                    embedding_model=embedding_model,
                    max_chunk_chars=max_chunk_chars,
                    **extra_kwargs,
                )
                contexts = result.contexts
                source_preference = result.source_preference
                retrieval_question = result.retrieval_question
                total_chunks = result.total_chunks
            retrieval_elapsed = time.perf_counter() - retrieval_started_at

            self.write_event(
                {
                    "type": "meta",
                    "mode": mode,
                    "response_profile": response_profile,
                    "source_preference": source_preference,
                    "retrieval_question": retrieval_question,
                    "total_chunks": total_chunks,
                    "retrieval_seconds": retrieval_elapsed,
                    "api_seconds": api_elapsed,
                    "model": model,
                    "generation": generation_overrides,
                    "api_results": api_payload,
                    "contexts": [
                        chunk_to_dict(index, question, chunk, max_chunk_chars)
                        for index, chunk in enumerate(contexts, start=1)
                    ],
                }
            )

            if mode == "context":
                elapsed_seconds = time.perf_counter() - started_at
                self.write_event(
                    {
                        "type": "done",
                        "elapsed_seconds": elapsed_seconds,
                        "retrieval_seconds": retrieval_elapsed,
                        "api_seconds": api_elapsed,
                        "generation_seconds": 0.0,
                        "impact": estimate_query_impact(
                            elapsed_seconds=elapsed_seconds,
                            retrieval_seconds=retrieval_elapsed,
                            generation_seconds=0.0,
                            embedding_model=embedding_model,
                            used_api=bool(api_results),
                        ),
                    }
                )
                return

            direct_api_answer = deterministic_api_answer(question, api_results)
            if direct_api_answer and not contexts:
                generation_started_at = time.perf_counter()
                self.write_event({"type": "token", "token": direct_api_answer})
                generation_seconds = time.perf_counter() - generation_started_at
                elapsed_seconds = time.perf_counter() - started_at
                self.write_event(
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
                            used_api=bool(api_results),
                        ),
                    }
                )
                return

            generation_started_at = time.perf_counter()
            for token in answer_with_context_stream(
                question,
                contexts=contexts,
                model=model,
                max_chunk_chars=max_chunk_chars,
                retrieval_question=retrieval_question,
                generation_overrides=generation_overrides,
                api_context=api_context,
                response_profile=response_profile,
            ):
                self.write_event({"type": "token", "token": token})
            generation_seconds = time.perf_counter() - generation_started_at
            elapsed_seconds = time.perf_counter() - started_at
            self.write_event(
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
                        used_api=bool(api_results),
                    ),
                }
            )
        except Exception as exc:  # noqa: BLE001
            self.write_event(
                {
                    "type": "error",
                    "message": str(exc),
                    "elapsed_seconds": time.perf_counter() - started_at,
                }
            )

    def read_json_body(self) -> dict:
        length = bounded_int(self.headers.get("Content-Length"), 0, 0, 64_000)
        if length == 0:
            return {}
        body = self.rfile.read(length)
        try:
            data = json.loads(body.decode("utf-8"))
        except json.JSONDecodeError as exc:
            raise RagError("La peticion no contiene JSON valido.") from exc
        if not isinstance(data, dict):
            raise RagError("La peticion debe ser un objeto JSON.")
        return data

    def write_event(self, event: dict) -> None:
        self.wfile.write(json.dumps(event).encode("utf-8") + b"\n")
        self.wfile.flush()

    def write_json(self, payload: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def serve_file(self, path: Path) -> None:
        if not path.exists() or not path.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        body = path.read_bytes()
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args) -> None:  # noqa: A002
        print(f"{self.address_string()} - {format % args}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Lanza la UI web del RAG NBA.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    managed_qdrant = start_qdrant_for_web()
    server = ThreadingHTTPServer((args.host, args.port), RagWebHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"UI RAG disponible en {url} (backend={resolve_vector_backend()})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nCerrando servidor.")
    finally:
        server.server_close()
        managed_qdrant.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
