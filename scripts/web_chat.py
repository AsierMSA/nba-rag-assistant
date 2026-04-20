#!/usr/bin/env python3
"""UI web local tipo chatbot para consultar el RAG NBA."""

from __future__ import annotations

import argparse
import json
import mimetypes
import sys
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
    RagError,
    answer_with_context_stream,
    compress_chunk_for_question,
    index_stats,
    model_catalog,
    retrieve_context,
)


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
            self.write_json(index_stats())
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
            top_k = bounded_int(payload.get("topK"), 4, 1, 8)
            max_chunk_chars = bounded_int(payload.get("maxChunkChars"), 450, 160, 1400)
            model = str(payload.get("model") or DEFAULT_CHAT_MODEL).strip()
            embedding_model = str(
                payload.get("embeddingModel") or DEFAULT_EMBED_MODEL
            ).strip()

            if mode == "compare":
                first = retrieve_context(
                    question,
                    top_k=max(1, min(2, top_k)),
                    source="rules",
                    embedding_model=embedding_model,
                    max_chunk_chars=max_chunk_chars,
                )
                second = retrieve_context(
                    question,
                    top_k=max(1, min(2, top_k)),
                    source="cba",
                    embedding_model=embedding_model,
                    max_chunk_chars=max_chunk_chars,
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
                self.write_event({"type": "done"})
                return

            for token in answer_with_context_stream(
                question,
                contexts=contexts,
                model=model,
                max_chunk_chars=max_chunk_chars,
                retrieval_question=retrieval_question,
            ):
                self.write_event({"type": "token", "token": token})
            self.write_event({"type": "done"})
        except Exception as exc:  # noqa: BLE001
            self.write_event({"type": "error", "message": str(exc)})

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
    server = ThreadingHTTPServer((args.host, args.port), RagWebHandler)
    url = f"http://{args.host}:{args.port}"
    print(f"UI RAG disponible en {url}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nCerrando servidor.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
