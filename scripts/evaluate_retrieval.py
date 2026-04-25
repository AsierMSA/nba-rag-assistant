#!/usr/bin/env python3
"""Evalua recuperacion RAG con casos pequeños y repetibles."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rag_core import (  # noqa: E402
    DEFAULT_EMBED_MODEL,
    DEFAULT_VECTOR_BACKEND,
    QDRANT_URL,
    RagError,
    qdrant_is_available,
    retrieve_context,
)
from ragcore.qdrant_runtime import ManagedQdrant, QDRANT_LOG  # noqa: E402

DEFAULT_CASES = PROJECT_ROOT / "config" / "retrieval_eval.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evalua si la recuperacion devuelve fuentes y terminos esperados."
    )
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBED_MODEL)
    parser.add_argument(
        "--vector-backend",
        choices=["auto", "sqlite", "qdrant"],
        default=DEFAULT_VECTOR_BACKEND,
        help=f"Backend vectorial. Por defecto: {DEFAULT_VECTOR_BACKEND}",
    )
    parser.add_argument("--max-chunk-chars", type=int, default=700)
    parser.add_argument("--no-qdrant-autostart", action="store_true")
    parser.add_argument(
        "--request-delay",
        type=float,
        default=1.0,
        help="Pausa entre casos para no quemar cuota de embeddings. Por defecto: 1.0",
    )
    return parser.parse_args()


def load_cases(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise RagError("El archivo de evaluacion debe ser una lista JSON.")
    return [case for case in data if isinstance(case, dict)]


def case_passed(case: dict, contexts) -> tuple[bool, list[str]]:
    joined = "\n\n".join(chunk.content for chunk in contexts).lower()
    source_files = {chunk.source_file for chunk in contexts}
    failures = []

    must_source = str(case.get("must_source") or "").strip()
    if must_source and must_source not in source_files:
        failures.append(f"falta fuente {must_source}")

    for term in case.get("must_terms") or []:
        term_text = str(term).strip()
        if term_text and term_text.lower() not in joined:
            failures.append(f"falta termino '{term_text}'")

    return not failures, failures


def main() -> int:
    args = parse_args()
    managed_qdrant: ManagedQdrant | None = None
    if args.vector_backend == "qdrant" and not args.no_qdrant_autostart:
        managed_qdrant = ManagedQdrant(qdrant_is_available)
        if not managed_qdrant.start():
            print(
                f"Qdrant no esta disponible en {QDRANT_URL}. "
                f"Revisa {QDRANT_LOG} o usa --vector-backend sqlite.",
                file=sys.stderr,
            )
            return 2

    cases = load_cases(args.cases)
    passed = 0
    started_at = time.perf_counter()
    try:
        for case in cases:
            case_started = time.perf_counter()
            try:
                result = retrieve_context(
                    str(case["question"]),
                    top_k=int(case.get("top_k") or 3),
                    source=str(case.get("source") or "auto"),
                    embedding_model=args.embedding_model,
                    max_chunk_chars=args.max_chunk_chars,
                    vector_backend=args.vector_backend,
                )
            except RagError as exc:
                elapsed = time.perf_counter() - case_started
                print(f"ERROR {case.get('id', case['question'])} ({elapsed:.2f}s) {exc}")
                continue
            ok, failures = case_passed(case, result.contexts)
            passed += int(ok)
            status = "OK" if ok else "FAIL"
            elapsed = time.perf_counter() - case_started
            sources = ", ".join(
                f"{chunk.source_file}:{chunk.page_start}-{chunk.page_end}"
                for chunk in result.contexts
            )
            print(f"{status} {case.get('id', case['question'])} ({elapsed:.2f}s) {sources}")
            if failures:
                print("  " + "; ".join(failures))
            if args.request_delay > 0:
                time.sleep(args.request_delay)
    finally:
        if managed_qdrant and managed_qdrant.started_here:
            managed_qdrant.stop()

    total = len(cases)
    elapsed_total = time.perf_counter() - started_at
    print(f"\nResultado: {passed}/{total} casos OK en {elapsed_total:.2f}s")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
