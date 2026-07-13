#!/usr/bin/env python3
"""Mide la repetibilidad observada del RAG al repetir las mismas preguntas."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import re
import statistics
import sys
import time
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
for path in (PROJECT_ROOT, SRC_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from rag_core import (  # noqa: E402
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBED_MODEL,
    DEFAULT_VECTOR_BACKEND,
    QDRANT_URL,
    RagError,
    answer_with_context,
    qdrant_is_available,
    retrieve_context,
    response_profile_catalog,
)
from ragcore.qdrant_runtime import ManagedQdrant, QDRANT_LOG  # noqa: E402
from scripts.evaluate_answers import (  # noqa: E402
    DEFAULT_CASES,
    answer_failures,
    load_cases,
    retrieval_failures,
)


@dataclass
class RunResult:
    ok: bool
    retrieval_ok: bool
    answer: str
    context_signature: str
    answer_signature: str
    failures: list[str]
    elapsed: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Repite preguntas QA en ejecuciones independientes para estimar "
            "estabilidad de retrieval y variabilidad de la generacion."
        )
    )
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--model", default=DEFAULT_CHAT_MODEL)
    parser.add_argument("--embedding-model", default=DEFAULT_EMBED_MODEL)
    parser.add_argument(
        "--vector-backend",
        choices=["auto", "sqlite", "qdrant"],
        default=DEFAULT_VECTOR_BACKEND,
    )
    parser.add_argument("--max-chunk-chars", type=int, default=700)
    parser.add_argument("--profile", default="precise")
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semilla fija enviada a Ollama. Por defecto: 42.",
    )
    parser.add_argument("--no-qdrant-autostart", action="store_true")
    parser.add_argument("--request-delay", type=float, default=0.5)
    parser.add_argument(
        "--retrieval-only",
        action="store_true",
        help="Mide solo la estabilidad de fuentes, sin llamar al LLM.",
    )
    return parser.parse_args()


def normalize_answer(answer: str) -> str:
    lowered = answer.lower()
    lowered = re.sub(r"\s+", " ", lowered)
    return lowered.strip()


def short_hash(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:10]


def context_signature(contexts) -> str:
    rows = [
        f"{chunk.source_file}:{chunk.page_start}-{chunk.page_end}:{chunk.chunk_index}"
        for chunk in contexts
    ]
    return short_hash("|".join(rows))


def answer_similarity(answers: list[str]) -> float:
    normalized = [normalize_answer(answer) for answer in answers if answer.strip()]
    if len(normalized) < 2:
        return 1.0
    scores = [
        SequenceMatcher(None, first, second).ratio()
        for first, second in itertools.combinations(normalized, 2)
    ]
    return min(scores) if scores else 1.0


def profile_generation_overrides(args: argparse.Namespace) -> dict:
    profile = response_profile_catalog().get(args.profile, {})
    overrides = {
        key: profile[key]
        for key in ("num_ctx", "num_predict", "temperature")
        if key in profile
    }
    if args.temperature is not None:
        overrides["temperature"] = args.temperature
    overrides["seed"] = args.seed
    return overrides


def run_case(case: dict, args: argparse.Namespace) -> RunResult:
    started_at = time.perf_counter()
    contexts = []
    failures: list[str] = []
    answer = ""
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
        failures.extend(retrieval_failures(case, contexts))
        retrieval_ok = not failures

        if not args.retrieval_only:
            answer = answer_with_context(
                str(case["question"]),
                contexts=contexts,
                model=args.model,
                max_chunk_chars=args.max_chunk_chars,
                retrieval_question=result.retrieval_question,
                generation_overrides=profile_generation_overrides(args),
                response_profile=args.profile,
            )
            failures.extend(answer_failures(answer, case, len(contexts)))
    except RagError as exc:
        retrieval_ok = False
        failures = [str(exc)]

    elapsed = time.perf_counter() - started_at
    return RunResult(
        ok=not failures,
        retrieval_ok=retrieval_ok,
        answer=answer,
        context_signature=context_signature(contexts),
        answer_signature=short_hash(normalize_answer(answer)),
        failures=failures,
        elapsed=elapsed,
    )


def main() -> int:
    args = parse_args()
    if args.runs <= 1:
        raise SystemExit("--runs debe ser mayor que 1")
    if args.temperature is not None and not (0.0 <= args.temperature <= 2.0):
        raise SystemExit("--temperature debe estar entre 0.0 y 2.0")

    profile = response_profile_catalog().get(args.profile, {})
    effective_temperature = (
        args.temperature
        if args.temperature is not None
        else profile.get("temperature", "opcion por defecto")
    )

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
    total_runs = 0
    passed_runs = 0
    retrieval_stable_cases = 0
    answer_exact_cases = 0
    similarity_scores: list[float] = []
    elapsed_values: list[float] = []

    print(
        "Evaluacion de determinismo observado "
        f"({args.runs} ejecuciones por pregunta, modelo={args.model}, "
        f"perfil={args.profile}, temperature={effective_temperature}, seed={args.seed})"
    )

    try:
        for case in cases:
            case_id = str(case.get("id") or case.get("question") or "case")
            results = []
            print(f"\nCaso {case_id}: {case.get('question')}")
            for run_index in range(1, args.runs + 1):
                result = run_case(case, args)
                results.append(result)
                total_runs += 1
                passed_runs += int(result.ok)
                elapsed_values.append(result.elapsed)
                status = "OK" if result.ok else "FAIL"
                print(
                    f"  {run_index:02d}. {status} "
                    f"context={result.context_signature} "
                    f"answer={result.answer_signature} "
                    f"({result.elapsed:.2f}s)"
                )
                if result.failures:
                    print("      " + "; ".join(result.failures))
                    if result.answer:
                        preview = re.sub(r"\s+", " ", result.answer).strip()[:320]
                        print(f"      respuesta: {preview}")
                if args.request_delay > 0 and run_index < args.runs:
                    time.sleep(args.request_delay)

            context_variants = len({result.context_signature for result in results})
            answer_variants = len({result.answer_signature for result in results})
            retrieval_stable = context_variants == 1
            answer_exact = args.retrieval_only or answer_variants == 1
            retrieval_stable_cases += int(retrieval_stable)
            answer_exact_cases += int(answer_exact)
            similarity = answer_similarity([result.answer for result in results])
            similarity_scores.append(similarity)
            print(
                "  Resumen: "
                f"contextos distintos={context_variants}, "
                f"respuestas distintas={answer_variants}, "
                f"similitud minima={similarity:.3f}, "
                f"OK={sum(result.ok for result in results)}/{args.runs}"
            )
    finally:
        if managed_qdrant and managed_qdrant.started_here:
            managed_qdrant.stop()

    total_cases = len(cases)
    mean_similarity = statistics.mean(similarity_scores) if similarity_scores else 1.0
    mean_elapsed = statistics.mean(elapsed_values) if elapsed_values else 0.0
    print("\nResultado global:")
    print(f"- Ejecuciones OK: {passed_runs}/{total_runs}")
    print(f"- Preguntas con mismo contexto recuperado: {retrieval_stable_cases}/{total_cases}")
    if not args.retrieval_only:
        print(f"- Preguntas con respuesta textual identica: {answer_exact_cases}/{total_cases}")
        print(f"- Similitud textual minima media: {mean_similarity:.3f}")
    print(f"- Latencia media por ejecucion: {mean_elapsed:.2f}s")
    return 0 if passed_runs == total_runs else 1


if __name__ == "__main__":
    raise SystemExit(main())
