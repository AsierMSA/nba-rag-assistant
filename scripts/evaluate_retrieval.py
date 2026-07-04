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
    build_retrieval_query,
    detect_source_preference,
    qdrant_is_available,
    retrieve_context,
    search_chunks_fts,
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
    parser.add_argument(
        "--fts-only",
        action="store_true",
        help="Evalua una linea base lexical SQLite FTS5/BM25 sin embeddings.",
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


def chunk_is_relevant(case: dict, chunk) -> bool:
    expected_source = str(case.get("must_source") or case.get("expected_source") or "").strip()
    if expected_source and chunk.source_file != expected_source:
        return False
    terms = [str(term).strip().lower() for term in case.get("must_terms") or [] if str(term).strip()]
    if not terms:
        return bool(expected_source)
    content = chunk.content.lower()
    return any(term in content for term in terms)


def dcg(binary_relevance: list[int]) -> float:
    import math

    return sum(rel / math.log2(rank + 1) for rank, rel in enumerate(binary_relevance, start=1))


def ranking_metrics(case: dict, contexts) -> dict[str, float]:
    k = len(contexts)
    relevance = [1 if chunk_is_relevant(case, chunk) else 0 for chunk in contexts]
    relevant_count = sum(relevance)
    first_rank = next((idx for idx, rel in enumerate(relevance, start=1) if rel), 0)

    must_terms = [str(term).strip().lower() for term in case.get("must_terms") or [] if str(term).strip()]
    joined = "\n\n".join(chunk.content for chunk in contexts).lower()
    found_terms = sum(1 for term in must_terms if term in joined)
    term_recall = found_terms / len(must_terms) if must_terms else 1.0

    ideal_relevance = sorted(relevance, reverse=True)
    ideal_dcg = dcg(ideal_relevance)
    ndcg = dcg(relevance) / ideal_dcg if ideal_dcg else 0.0

    return {
        "hit": 1.0 if relevant_count else 0.0,
        "precision_at_k": relevant_count / k if k else 0.0,
        "context_recall": term_recall,
        "mrr": 1.0 / first_rank if first_rank else 0.0,
        "ndcg": ndcg,
    }


def retrieve_fts_only(case: dict, max_chunk_chars: int, db_path: Path = PROJECT_ROOT / "data" / "rag_index.db"):
    source = str(case.get("source") or "auto")
    source_preference = detect_source_preference(str(case["question"])) if source == "auto" else source
    retrieval_question = build_retrieval_query(str(case["question"]), source_preference)
    chunks = search_chunks_fts(
        retrieval_question,
        limit=int(case.get("top_k") or 3),
        source_preference=source_preference,
        db_path=db_path,
    )
    if max_chunk_chars:
        for chunk in chunks:
            if len(chunk.content) > max_chunk_chars:
                chunk.content = chunk.content[:max_chunk_chars].rstrip()
    return chunks


def main() -> int:
    args = parse_args()
    managed_qdrant: ManagedQdrant | None = None
    if args.vector_backend == "qdrant" and not args.no_qdrant_autostart and not args.fts_only:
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
    errors = 0
    metric_rows: list[dict[str, float]] = []
    latencies: list[float] = []
    started_at = time.perf_counter()
    try:
        for case in cases:
            case_started = time.perf_counter()
            try:
                if args.fts_only:
                    contexts = retrieve_fts_only(case, args.max_chunk_chars)
                else:
                    result = retrieve_context(
                        str(case["question"]),
                        top_k=int(case.get("top_k") or 3),
                        source=str(case.get("source") or "auto"),
                        embedding_model=args.embedding_model,
                        max_chunk_chars=args.max_chunk_chars,
                        vector_backend=args.vector_backend,
                    )
                    contexts = result.contexts
            except RagError as exc:
                elapsed = time.perf_counter() - case_started
                errors += 1
                print(f"ERROR {case.get('id', case['question'])} ({elapsed:.2f}s) {exc}")
                continue
            ok, failures = case_passed(case, contexts)
            passed += int(ok)
            status = "OK" if ok else "FAIL"
            elapsed = time.perf_counter() - case_started
            latencies.append(elapsed)
            metric_rows.append(ranking_metrics(case, contexts))
            sources = ", ".join(
                f"{chunk.source_file}:{chunk.page_start}-{chunk.page_end}"
                for chunk in contexts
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
    if metric_rows:
        def avg(name: str) -> float:
            return sum(row[name] for row in metric_rows) / len(metric_rows)

        print("Metricas retrieval:")
        print(f"- Hit@k: {avg('hit'):.3f}")
        print(f"- Precision@k: {avg('precision_at_k'):.3f}")
        print(f"- Context Recall: {avg('context_recall'):.3f}")
        print(f"- MRR: {avg('mrr'):.3f}")
        print(f"- nDCG: {avg('ndcg'):.3f}")
        print(f"- Latencia media: {(sum(latencies) / len(latencies)):.3f}s")
    if errors:
        print(f"Errores de ejecucion: {errors}/{total}")
    return 0 if passed == total and errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
