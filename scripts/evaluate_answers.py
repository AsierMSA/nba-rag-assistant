#!/usr/bin/env python3
"""Evalua recuperacion y respuestas generadas con casos QA repetibles."""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rag_core import (  # noqa: E402
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBED_MODEL,
    DEFAULT_VECTOR_BACKEND,
    QDRANT_URL,
    RagError,
    answer_with_context,
    qdrant_is_available,
    retrieve_context,
)
from ragcore.qdrant_runtime import ManagedQdrant, QDRANT_LOG  # noqa: E402

DEFAULT_CASES = PROJECT_ROOT / "config" / "qa_eval.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evalua preguntas QA: fuente, paginas, citas y terminos de respuesta."
    )
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--model", default=DEFAULT_CHAT_MODEL)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBED_MODEL)
    parser.add_argument(
        "--vector-backend",
        choices=["auto", "sqlite", "qdrant"],
        default=DEFAULT_VECTOR_BACKEND,
    )
    parser.add_argument("--max-chunk-chars", type=int, default=700)
    parser.add_argument("--profile", default="precise")
    parser.add_argument("--no-qdrant-autostart", action="store_true")
    parser.add_argument("--request-delay", type=float, default=1.0)
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="No llama al modelo generativo; evalua solo fuente y paginas.",
    )
    return parser.parse_args()


def load_cases(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise RagError("El archivo QA debe ser una lista JSON.")
    return [case for case in data if isinstance(case, dict)]


def pages_overlap(actual_start: int, actual_end: int, expected_pages: list[int]) -> bool:
    if not expected_pages:
        return True
    actual_pages = set(range(actual_start, actual_end + 1))
    return bool(actual_pages & set(expected_pages))


def retrieval_failures(case: dict, contexts) -> list[str]:
    failures = []
    expected_source = str(case.get("expected_source") or "").strip()
    expected_pages = [
        int(page)
        for page in case.get("expected_pages") or []
        if isinstance(page, int) or str(page).isdigit()
    ]
    if expected_source:
        matching = [
            chunk
            for chunk in contexts
            if chunk.source_file == expected_source
            and pages_overlap(chunk.page_start, chunk.page_end, expected_pages)
        ]
        if not matching:
            page_label = f" paginas {expected_pages}" if expected_pages else ""
            failures.append(f"no aparece {expected_source}{page_label}")
    return failures


def answer_failures(answer: str, case: dict, source_count: int) -> list[str]:
    failures = []
    lowered = answer.lower()
    for term in case.get("must_answer_terms") or []:
        term_text = str(term).strip()
        if term_text and term_text.lower() not in lowered:
            failures.append(f"respuesta sin termino esperado '{term_text}'")
    for group in case.get("must_answer_any_terms") or []:
        options = [str(term).strip() for term in group if str(term).strip()]
        if options and not any(option.lower() in lowered for option in options):
            failures.append(
                "respuesta sin ninguno de los terminos esperados "
                f"{options}"
            )
    for term in case.get("forbidden_answer_terms") or []:
        term_text = str(term).strip()
        if term_text and term_text.lower() in lowered:
            failures.append(f"respuesta contiene termino prohibido '{term_text}'")

    citations = [int(value) for value in re.findall(r"\[Fuente\s+(\d+)\]", answer)]
    if source_count and not citations:
        failures.append("respuesta sin citas [Fuente N]")
    invalid = [value for value in citations if value < 1 or value > source_count]
    if invalid:
        failures.append(f"citas fuera de rango {invalid}")
    return failures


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
            case_id = str(case.get("id") or case.get("question") or "case")
            contexts = []
            try:
                result = retrieve_context(
                    str(case["question"]),
                    top_k=int(case.get("top_k") or 3),
                    source=str(case.get("source") or "auto"),
                    embedding_model=args.embedding_model,
                    max_chunk_chars=args.max_chunk_chars,
                    vector_backend=args.vector_backend,
                )
                contexts = result.contexts
                failures = retrieval_failures(case, contexts)
                answer = ""
                if not args.retrieval_only:
                    answer = answer_with_context(
                        str(case["question"]),
                        contexts=contexts,
                        model=args.model,
                        max_chunk_chars=args.max_chunk_chars,
                        retrieval_question=result.retrieval_question,
                        response_profile=args.profile,
                    )
                    failures.extend(answer_failures(answer, case, len(contexts)))
            except RagError as exc:
                failures = [str(exc)]
                answer = ""

            elapsed = time.perf_counter() - case_started
            ok = not failures
            passed += int(ok)
            status = "OK" if ok else "FAIL"
            sources = ", ".join(
                f"{chunk.source_file}:{chunk.page_start}-{chunk.page_end}"
                for chunk in contexts
            )
            print(f"{status} {case_id} ({elapsed:.2f}s) {sources}")
            if failures:
                print("  " + "; ".join(failures))
            if answer:
                print("  respuesta: " + answer.replace("\n", " ")[:280])
            if args.request_delay > 0:
                time.sleep(args.request_delay)
    finally:
        if managed_qdrant and managed_qdrant.started_here:
            managed_qdrant.stop()

    total = len(cases)
    elapsed_total = time.perf_counter() - started_at
    print(f"\nResultado QA: {passed}/{total} casos OK en {elapsed_total:.2f}s")
    return 0 if passed == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
