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
from ragcore import evaluation as eval_metrics  # noqa: E402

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
    parser.add_argument(
        "--no-hybrid", action="store_true", help="Ablation: desactiva FTS+RRF."
    )
    parser.add_argument(
        "--no-mmr", action="store_true", help="Ablation: desactiva diversidad MMR."
    )
    parser.add_argument("--mmr-lambda", type=float, default=0.72)
    parser.add_argument("--fts-candidates", type=int, default=40)
    parser.add_argument("--rrf-k", type=int, default=60)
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
    parser.add_argument(
        "--compare-fts",
        action="store_true",
        help="Ejecuta tambien FTS5 y calcula deltas pareados frente al RAG.",
    )
    parser.add_argument(
        "--json-out", type=Path, help="Guarda un informe reproducible JSON."
    )
    parser.add_argument(
        "--markdown-out", type=Path, help="Guarda un resumen Markdown."
    )
    parser.add_argument("--bootstrap-samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_cases(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise RagError("El archivo de evaluacion debe ser una lista JSON.")
    cases = [case for case in data if isinstance(case, dict)]
    try:
        eval_metrics.validate_retrieval_cases(cases)
    except ValueError as exc:
        raise RagError(str(exc)) from exc
    return cases


def report_payload(
    *,
    args: argparse.Namespace,
    cases: list[dict],
    evaluated_cases: list[dict],
    case_results: list[dict],
    metric_rows: list[dict[str, float]],
    latencies: list[float],
    passed: int,
    errors: int,
    baseline_rows: list[dict[str, float]],
) -> dict:
    aggregate = eval_metrics.aggregate_metrics(metric_rows)
    confidence_intervals = {}
    for offset, name in enumerate(eval_metrics.METRIC_NAMES):
        low, high = eval_metrics.bootstrap_interval(
            [row[name] for row in metric_rows],
            samples=args.bootstrap_samples,
            seed=args.seed + offset,
        )
        confidence_intervals[name] = {"low": low, "high": high}
    payload = {
        "schema_version": 1,
        "configuration": {
            "cases": str(args.cases),
            "vector_backend": args.vector_backend,
            "embedding_model": args.embedding_model,
            "fts_only": args.fts_only,
            "compare_fts": args.compare_fts,
            "hybrid": not args.no_hybrid,
            "mmr": not args.no_mmr,
            "mmr_lambda": args.mmr_lambda,
            "fts_candidates": args.fts_candidates,
            "rrf_k": args.rrf_k,
            "bootstrap_samples": args.bootstrap_samples,
            "seed": args.seed,
        },
        "summary": {
            "total": len(cases),
            "evaluated": len(metric_rows),
            "passed": passed,
            "errors": errors,
            "pass_rate": passed / len(cases) if cases else 0.0,
            "metrics": aggregate,
            "confidence_intervals_95": confidence_intervals,
            "latency_seconds": {
                "mean": sum(latencies) / len(latencies) if latencies else 0.0,
                "p50": eval_metrics.percentile(latencies, 0.50),
                "p95": eval_metrics.percentile(latencies, 0.95),
                "max": max(latencies, default=0.0),
            },
            "slices": eval_metrics.slice_metrics(evaluated_cases, metric_rows),
        },
        "cases": case_results,
    }
    if baseline_rows:
        baseline = eval_metrics.aggregate_metrics(baseline_rows)
        payload["comparison_fts"] = {
            "baseline_metrics": baseline,
            "delta": {
                name: aggregate[name] - baseline[name]
                for name in eval_metrics.METRIC_NAMES
            },
            "paired_context_recall": eval_metrics.paired_outcomes(
                [row["context_recall"] for row in metric_rows],
                [row["context_recall"] for row in baseline_rows],
            ),
        }
    return payload


def markdown_report(payload: dict) -> str:
    summary = payload["summary"]
    metrics = summary["metrics"]
    latency = summary["latency_seconds"]
    lines = [
        "# Informe de benchmark de retrieval",
        "",
        f"- Casos superados: {summary['passed']}/{summary['total']} ({summary['pass_rate']:.1%})",
        f"- Errores de ejecucion: {summary['errors']}",
        f"- Hit@k: {metrics['hit']:.3f}",
        f"- Precision@k: {metrics['precision_at_k']:.3f}",
        f"- Context Recall: {metrics['context_recall']:.3f}",
        f"- MRR: {metrics['mrr']:.3f}",
        f"- nDCG: {metrics['ndcg']:.3f}",
        f"- Latencia p50/p95: {latency['p50']:.3f}s / {latency['p95']:.3f}s",
    ]
    comparison = payload.get("comparison_fts")
    if comparison:
        outcomes = comparison["paired_context_recall"]
        lines.extend(
            [
                "",
                "## Comparacion pareada frente a FTS5",
                "",
                f"- Delta Context Recall: {comparison['delta']['context_recall']:+.3f}",
                f"- Delta MRR: {comparison['delta']['mrr']:+.3f}",
                f"- Victorias/empates/derrotas: {outcomes['wins']}/{outcomes['ties']}/{outcomes['losses']}",
            ]
        )
    lines.extend(["", "## Resultados por caso", ""])
    for result in payload["cases"]:
        lines.append(
            f"- **{result['id']}**: {'OK' if result['passed'] else 'FAIL'} "
            f"({result['latency_seconds']:.3f}s)"
        )
    return "\n".join(lines) + "\n"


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


def retrieve_fts_only(
    case: dict,
    max_chunk_chars: int,
    db_path: Path = PROJECT_ROOT / "data" / "rag_index.db",
):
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
    if args.fts_only and args.compare_fts:
        print("--fts-only y --compare-fts no se pueden combinar.", file=sys.stderr)
        return 2
    if args.bootstrap_samples < 0:
        print("--bootstrap-samples no puede ser negativo.", file=sys.stderr)
        return 2
    if not 0.0 <= args.mmr_lambda <= 1.0:
        print("--mmr-lambda debe estar entre 0 y 1.", file=sys.stderr)
        return 2
    if args.fts_candidates < 0 or args.rrf_k <= 0:
        print("--fts-candidates debe ser >= 0 y --rrf-k > 0.", file=sys.stderr)
        return 2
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
    baseline_rows: list[dict[str, float]] = []
    evaluated_cases: list[dict] = []
    case_results: list[dict] = []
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
                        use_mmr=not args.no_mmr,
                        mmr_lambda=args.mmr_lambda,
                        enable_hybrid_retrieval=not args.no_hybrid,
                        fts_candidates=args.fts_candidates,
                        rrf_k=args.rrf_k,
                    )
                    contexts = result.contexts
            except RagError as exc:
                elapsed = time.perf_counter() - case_started
                errors += 1
                print(f"ERROR {case.get('id', case['question'])} ({elapsed:.2f}s) {exc}")
                case_results.append(
                    {
                        "id": str(case.get("id") or case["question"]),
                        "passed": False,
                        "latency_seconds": elapsed,
                        "error": str(exc),
                    }
                )
                continue
            ok, failures = case_passed(case, contexts)
            passed += int(ok)
            status = "OK" if ok else "FAIL"
            elapsed = time.perf_counter() - case_started
            latencies.append(elapsed)
            metrics = eval_metrics.ranking_metrics(case, contexts)
            metric_rows.append(metrics)
            evaluated_cases.append(case)
            baseline_metrics = None
            if args.compare_fts:
                baseline_contexts = retrieve_fts_only(case, args.max_chunk_chars)
                baseline_metrics = eval_metrics.ranking_metrics(case, baseline_contexts)
                baseline_rows.append(baseline_metrics)
            sources = ", ".join(
                f"{chunk.source_file}:{chunk.page_start}-{chunk.page_end}"
                for chunk in contexts
            )
            case_result = {
                "id": str(case.get("id") or case["question"]),
                "question": str(case["question"]),
                "passed": ok,
                "failures": failures,
                "latency_seconds": elapsed,
                "metrics": metrics,
                "sources": [
                    {
                        "file": chunk.source_file,
                        "page_start": chunk.page_start,
                        "page_end": chunk.page_end,
                        "score": chunk.score,
                    }
                    for chunk in contexts
                ],
            }
            if baseline_metrics is not None:
                case_result["fts_metrics"] = baseline_metrics
            case_results.append(case_result)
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
        aggregate = eval_metrics.aggregate_metrics(metric_rows)
        print("Metricas retrieval:")
        print(f"- Hit@k: {aggregate['hit']:.3f}")
        print(f"- Precision@k: {aggregate['precision_at_k']:.3f}")
        print(f"- Context Recall: {aggregate['context_recall']:.3f}")
        print(f"- MRR: {aggregate['mrr']:.3f}")
        print(f"- nDCG: {aggregate['ndcg']:.3f}")
        print(f"- Latencia media: {(sum(latencies) / len(latencies)):.3f}s")
        print(f"- Latencia p95: {eval_metrics.percentile(latencies, 0.95):.3f}s")
    payload = report_payload(
        args=args,
        cases=cases,
        evaluated_cases=evaluated_cases,
        case_results=case_results,
        metric_rows=metric_rows,
        latencies=latencies,
        passed=passed,
        errors=errors,
        baseline_rows=baseline_rows,
    )
    if args.compare_fts and baseline_rows:
        comparison = payload["comparison_fts"]
        print("Comparacion pareada frente a FTS5:")
        print(f"- Delta Context Recall: {comparison['delta']['context_recall']:+.3f}")
        print(f"- Delta MRR: {comparison['delta']['mrr']:+.3f}")
        outcomes = comparison["paired_context_recall"]
        print(
            "- Victorias/empates/derrotas: "
            f"{outcomes['wins']}/{outcomes['ties']}/{outcomes['losses']}"
        )
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Informe JSON: {args.json_out}")
    if args.markdown_out:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        args.markdown_out.write_text(markdown_report(payload), encoding="utf-8")
        print(f"Informe Markdown: {args.markdown_out}")
    if errors:
        print(f"Errores de ejecucion: {errors}/{total}")
    return 0 if passed == total and errors == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
