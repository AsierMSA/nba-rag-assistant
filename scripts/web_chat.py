#!/usr/bin/env python3
"""UI web local tipo chatbot para consultar el RAG NBA."""

from __future__ import annotations

import argparse
import json
import mimetypes
import os
import subprocess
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
    model_catalog,
    qdrant_count,
    qdrant_ensure_payload_indexes,
    qdrant_is_available,
    retrieve_context,
    resolve_vector_backend,
)


QDRANT_BIN = PROJECT_ROOT / "tools" / "qdrant" / "bin" / "qdrant"
QDRANT_STORAGE = PROJECT_ROOT / "data" / "qdrant"
QDRANT_LOG = PROJECT_ROOT / "data" / "qdrant-web.log"


class ManagedQdrant:
    def __init__(self) -> None:
        self.process: subprocess.Popen | None = None
        self.log_file = None

    @property
    def started_here(self) -> bool:
        return self.process is not None

    def start(self) -> None:
        if qdrant_is_available(timeout=0.2):
            print(f"Qdrant disponible en {QDRANT_URL}")
            self.ensure_fast_filters()
            return
        if not self.should_autostart():
            print(
                f"Qdrant no esta disponible en {QDRANT_URL}. "
                "La web seguira usando SQLite si existe indice local."
            )
            return

        QDRANT_STORAGE.mkdir(parents=True, exist_ok=True)
        QDRANT_LOG.parent.mkdir(parents=True, exist_ok=True)
        env = os.environ.copy()
        env.setdefault("QDRANT__STORAGE__STORAGE_PATH", str(QDRANT_STORAGE))
        self.log_file = QDRANT_LOG.open("ab")
        self.process = subprocess.Popen(
            [str(QDRANT_BIN), "--disable-telemetry"],
            cwd=PROJECT_ROOT,
            env=env,
            stdout=self.log_file,
            stderr=subprocess.STDOUT,
        )
        for _ in range(40):
            if qdrant_is_available(timeout=0.25):
                print(
                    f"Qdrant arrancado en {QDRANT_URL} "
                    f"(storage={QDRANT_STORAGE}, log={QDRANT_LOG})"
                )
                self.ensure_fast_filters()
                return
            if self.process.poll() is not None:
                break
            time.sleep(0.25)
        print(
            "No se pudo arrancar Qdrant automaticamente. "
            f"Revisa el log: {QDRANT_LOG}"
        )

    def should_autostart(self) -> bool:
        if not QDRANT_BIN.exists():
            return False
        normalized_url = QDRANT_URL.rstrip("/")
        return normalized_url in {
            "http://127.0.0.1:6333",
            "http://localhost:6333",
        }

    def ensure_fast_filters(self) -> None:
        try:
            qdrant_ensure_payload_indexes(collection=QDRANT_COLLECTION)
        except Exception as exc:  # noqa: BLE001
            print(f"No se pudieron preparar indices Qdrant: {exc}")

    def stop(self) -> None:
        if self.process and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        if self.log_file:
            self.log_file.close()


def runtime_status() -> dict:
    status = index_stats()
    qdrant_available = qdrant_is_available(timeout=0.2)
    status.update(
        {
            "vector_backend": resolve_vector_backend("auto"),
            "qdrant_available": qdrant_available,
            "qdrant_url": QDRANT_URL,
            "qdrant_collection": QDRANT_COLLECTION,
            "qdrant_count": None,
        }
    )
    if qdrant_available:
        try:
            status["qdrant_count"] = qdrant_count(collection=QDRANT_COLLECTION)
        except Exception:
            status["qdrant_count"] = None
    return status


def bounded_int(value: object, default: int, minimum: int, maximum: int) -> int:
    try:
        parsed = int(value)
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
            source = str(payload.get("source", "auto"))
            top_k = bounded_int(payload.get("topK"), 5, 1, 10)
            max_chunk_chars = bounded_int(payload.get("maxChunkChars"), 450, 160, 1400)
            model = str(payload.get("model") or DEFAULT_CHAT_MODEL).strip()
            embedding_model = str(
                payload.get("embeddingModel") or DEFAULT_EMBED_MODEL
            ).strip()
            use_mmr = bool(payload.get("useMMR", True))
            enable_rerank = bool(payload.get("enableRerank", False))
            if mode == "context":
                enable_rerank = False
            mmr_lambda_raw = payload.get("mmrLambda")
            rerank_model = str(payload.get("rerankModel") or model).strip()
            extra_kwargs: dict = {
                "use_mmr": use_mmr,
                "enable_llm_rerank": enable_rerank,
                "rerank_model": rerank_model,
            }
            if mmr_lambda_raw is not None:
                try:
                    mmr_lambda = float(mmr_lambda_raw)
                except (TypeError, ValueError):
                    raise RagError("mmrLambda debe ser un numero entre 0 y 1.")
                extra_kwargs["mmr_lambda"] = mmr_lambda

            if mode == "compare":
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

            self.write_event(
                {
                    "type": "meta",
                    "mode": mode,
                    "source_preference": source_preference,
                    "retrieval_question": retrieval_question,
                    "total_chunks": total_chunks,
                    "contexts": [
                        chunk_to_dict(index, question, chunk, max_chunk_chars)
                        for index, chunk in enumerate(contexts, start=1)
                    ],
                }
            )

            if mode == "context":
                self.write_event(
                    {"type": "done", "elapsed_seconds": time.perf_counter() - started_at}
                )
                return

            for token in answer_with_context_stream(
                question,
                contexts=contexts,
                model=model,
                max_chunk_chars=max_chunk_chars,
                retrieval_question=retrieval_question,
            ):
                self.write_event({"type": "token", "token": token})
            self.write_event(
                {"type": "done", "elapsed_seconds": time.perf_counter() - started_at}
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
    managed_qdrant = ManagedQdrant()
    managed_qdrant.start()
    server = ThreadingHTTPServer((args.host, args.port), RagWebHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"UI RAG disponible en {url} (backend={resolve_vector_backend('auto')})")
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
