#!/usr/bin/env python3
"""
Evaluacion unificada del sistema RAG para el TFM NBA RAG Assistant.

Evalua tres componentes del sistema:
  1. Retrieval documental: recuperacion correcta de fuente (CBA / reglas).
  2. Planner semantico NBA: mapeo correcto de consultas a intents de la API.
  3. Generacion LLM (opcional, con --run-llm): terminos clave y ausencia de alucinaciones.

Uso basico:
  python scripts/evaluate_unified.py --vector-backend sqlite
  python scripts/evaluate_unified.py --vector-backend qdrant --run-llm
  python scripts/evaluate_unified.py --json-out data/eval_report.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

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
    answer_with_context,
    ollama_is_available,
)
from ragcore.qdrant_runtime import ManagedQdrant, QDRANT_LOG  # noqa: E402
from ragcore.nba_tools import build_nba_query_plan  # noqa: E402


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evalua el dataset unificado config/eval.json del NBA RAG Assistant. "
            "Mide retrieval, planner semantico y, opcionalmente, generacion LLM."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--cases",
        type=Path,
        default=PROJECT_ROOT / "config" / "eval.json",
        help="Ruta al dataset de evaluacion. Por defecto: config/eval.json",
    )
    parser.add_argument(
        "--vector-backend",
        choices=["auto", "sqlite", "qdrant"],
        default=DEFAULT_VECTOR_BACKEND,
        help=f"Backend vectorial. Por defecto segun .env: {DEFAULT_VECTOR_BACKEND}",
    )
    parser.add_argument(
        "--no-qdrant-autostart",
        action="store_true",
        help="No intenta arrancar Qdrant automaticamente si no esta activo.",
    )
    parser.add_argument(
        "--embedding-model",
        default=DEFAULT_EMBED_MODEL,
        help=f"Modelo de embeddings para recuperacion. Por defecto: {DEFAULT_EMBED_MODEL}",
    )
    parser.add_argument(
        "--run-llm",
        action="store_true",
        help="Activa la evaluacion generativa: verifica terminos clave en la respuesta del LLM.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=None,
        help="Exporta el informe completo en formato JSON (util para la memoria del TFM).",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Carga de datos
# ---------------------------------------------------------------------------

def load_cases(path: Path) -> list[dict]:
    if not path.exists():
        print(f"[ERROR] No se encuentra el dataset: {path}", file=sys.stderr)
        sys.exit(1)
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        print("[ERROR] El dataset debe ser una lista JSON.", file=sys.stderr)
        sys.exit(1)
    return data


# ---------------------------------------------------------------------------
# Evaluacion de casos individuales
# ---------------------------------------------------------------------------

def evaluate_retrieval(case: dict, args: argparse.Namespace) -> dict:
    """Ejecuta la recuperacion documental y valida fuente y terminos esperados."""
    top_k = int(case.get("retrieval_top_k") or 3)
    t0 = time.perf_counter()
    try:
        result = retrieve_context(
            question=str(case["question"]),
            top_k=top_k,
            source="auto",
            embedding_model=args.embedding_model,
            vector_backend=args.vector_backend,
        )
    except Exception as exc:
        return {
            "ok": False,
            "latency_s": time.perf_counter() - t0,
            "retrieved_sources": [],
            "failures": [f"Error en recuperacion: {exc}"],
            "contexts": None,
            "retrieval_question": None,
        }

    latency = time.perf_counter() - t0
    retrieved_sources = [chunk.source_file for chunk in result.contexts]
    retrieved_content = "\n\n".join(chunk.content for chunk in result.contexts).lower()
    failures = []

    expected_source = case.get("expected_source")
    if expected_source and expected_source not in retrieved_sources:
        failures.append(f"Fuente esperada '{expected_source}' no recuperada")

    for term in case.get("must_retrieval_terms") or []:
        if term.lower() not in retrieved_content:
            failures.append(f"Termino de retrieval ausente: '{term}'")

    return {
        "ok": not failures,
        "latency_s": latency,
        "retrieved_sources": list(set(retrieved_sources)),
        "failures": failures,
        "contexts": result.contexts,
        "retrieval_question": result.retrieval_question,
    }


def evaluate_planner(case: dict) -> dict:
    """Ejecuta el planner semantico y valida el intent detectado."""
    t0 = time.perf_counter()
    try:
        plan = build_nba_query_plan(str(case["question"]))
    except Exception as exc:
        return {
            "ok": False,
            "latency_s": time.perf_counter() - t0,
            "actual_intent": None,
            "confidence": None,
            "failures": [f"Error en planner: {exc}"],
        }

    latency = time.perf_counter() - t0
    actual_intent = plan.intent if plan else None
    confidence = plan.confidence if plan else 0.0
    expected_intent = case.get("expected_intent")
    failures = []

    if expected_intent and actual_intent != expected_intent:
        failures.append(
            f"Intent incorrecto: esperado '{expected_intent}', obtenido '{actual_intent}'"
        )

    return {
        "ok": not failures,
        "latency_s": latency,
        "actual_intent": actual_intent,
        "confidence": confidence,
        "failures": failures,
    }


def evaluate_llm(case: dict, contexts, retrieval_question: str | None) -> dict:
    """Genera la respuesta LLM y valida terminos obligatorios y prohibidos."""
    t0 = time.perf_counter()
    try:
        answer = answer_with_context(
            question=str(case["question"]),
            contexts=contexts,
            retrieval_question=retrieval_question,
        )
    except Exception as exc:
        return {
            "ok": False,
            "latency_s": time.perf_counter() - t0,
            "answer_excerpt": "",
            "failures": [f"Error al generar respuesta: {exc}"],
        }

    latency = time.perf_counter() - t0
    lowered = answer.lower()
    failures = []

    for term in case.get("must_answer_terms") or []:
        if term.lower() not in lowered:
            failures.append(f"Termino obligatorio ausente en respuesta: '{term}'")

    for term in case.get("forbidden_answer_terms") or []:
        if term.lower() in lowered:
            failures.append(f"Termino prohibido presente en respuesta: '{term}'")

    return {
        "ok": not failures,
        "latency_s": latency,
        "answer_excerpt": answer[:200].replace("\n", " "),
        "failures": failures,
    }


# ---------------------------------------------------------------------------
# Salida por pantalla
# ---------------------------------------------------------------------------

SEP_THIN = "-" * 72
SEP_THICK = "=" * 72


def _tag(ok: bool) -> str:
    return "PASS" if ok else "FAIL"


def print_header(args: argparse.Namespace, cases: list[dict]) -> None:
    print(SEP_THICK)
    print("  NBA RAG Assistant -- Evaluacion Unificada")
    print(f"  Fecha        : {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}")
    print(f"  Dataset      : {args.cases.name}  ({len(cases)} casos)")
    print(f"  Backend      : {args.vector_backend.upper()}")
    print(f"  Embeddings   : {args.embedding_model}")
    print(f"  Eval. LLM    : {'activada' if args.run_llm else 'desactivada (usar --run-llm)'}")
    print(SEP_THICK)
    print()


def print_case_result(
    case: dict,
    ret_result: dict | None,
    plan_result: dict | None,
    llm_result: dict | None,
) -> bool:
    case_id = case.get("id", "?")
    category = case.get("category", "?").upper()
    difficulty = case.get("difficulty", "?")
    question = case.get("question", "")

    all_failures: list[str] = []
    if ret_result:
        all_failures.extend(ret_result["failures"])
    if plan_result:
        all_failures.extend(plan_result["failures"])
    if llm_result:
        all_failures.extend(llm_result["failures"])

    case_ok = not all_failures
    status = _tag(case_ok)

    print(SEP_THIN)
    print(f"  [{status}]  [{category}]  {case_id}  (dificultad: {difficulty})")
    print(f"  Pregunta : {question}")

    if ret_result:
        src_str = ", ".join(sorted(ret_result["retrieved_sources"])) or "(ninguna)"
        lat = ret_result["latency_s"] * 1000
        print(f"  Retrieval: {_tag(ret_result['ok'])}  |  fuente={src_str}  |  {lat:.0f} ms")

    if plan_result:
        intent = plan_result["actual_intent"] or "(sin intent)"
        conf = plan_result["confidence"]
        lat = plan_result["latency_s"] * 1000
        conf_str = f"  conf={conf:.2f}" if conf is not None else ""
        print(f"  Planner  : {_tag(plan_result['ok'])}  |  intent={intent}{conf_str}  |  {lat:.0f} ms")

    if llm_result:
        lat = llm_result["latency_s"] * 1000
        print(f"  LLM      : {_tag(llm_result['ok'])}  |  {lat:.0f} ms")
        if llm_result["answer_excerpt"]:
            print(f"             \"{llm_result['answer_excerpt']}...\"")

    if all_failures:
        for fail in all_failures:
            print(f"  >> {fail}")

    print()
    return case_ok


def print_summary(
    results: list[dict],
    total_elapsed: float,
    llm_enabled: bool,
) -> None:
    total = len(results)
    passed = sum(1 for r in results if r["case_ok"])

    # Metricas por categoria
    by_cat: dict[str, dict] = defaultdict(lambda: {"total": 0, "passed": 0})
    by_diff: dict[str, dict] = defaultdict(lambda: {"total": 0, "passed": 0})
    ret_latencies: list[float] = []
    plan_latencies: list[float] = []
    llm_latencies: list[float] = []

    for r in results:
        cat = r["category"]
        diff = r["difficulty"]
        by_cat[cat]["total"] += 1
        by_cat[cat]["passed"] += int(r["case_ok"])
        by_diff[diff]["total"] += 1
        by_diff[diff]["passed"] += int(r["case_ok"])
        if r.get("ret_result"):
            ret_latencies.append(r["ret_result"]["latency_s"] * 1000)
        if r.get("plan_result"):
            plan_latencies.append(r["plan_result"]["latency_s"] * 1000)
        if r.get("llm_result"):
            llm_latencies.append(r["llm_result"]["latency_s"] * 1000)

    pct = (passed / total * 100) if total else 0.0

    print(SEP_THICK)
    print("  RESUMEN DE EVALUACION")
    print(SEP_THICK)
    print(f"  Casos totales   : {total}")
    print(f"  Casos OK        : {passed} / {total}  ({pct:.1f}%)")
    print(f"  Tiempo total    : {total_elapsed:.2f} s")
    print()

    # Tabla por categoria
    print("  Resultados por categoria:")
    print(f"  {'Categoria':<12} {'Pasados':>8} {'Total':>6} {'Precision':>10}")
    print(f"  {'-'*12} {'-'*8} {'-'*6} {'-'*10}")
    cat_order = ["cba", "rules", "nba_api", "hybrid"]
    for cat in cat_order:
        if cat not in by_cat:
            continue
        v = by_cat[cat]
        cat_pct = (v["passed"] / v["total"] * 100) if v["total"] else 0.0
        print(f"  {cat:<12} {v['passed']:>8} {v['total']:>6} {cat_pct:>9.1f}%")
    print()

    # Tabla por dificultad
    print("  Resultados por dificultad:")
    print(f"  {'Dificultad':<12} {'Pasados':>8} {'Total':>6} {'Precision':>10}")
    print(f"  {'-'*12} {'-'*8} {'-'*6} {'-'*10}")
    diff_order = ["easy", "medium", "hard"]
    for diff in diff_order:
        if diff not in by_diff:
            continue
        v = by_diff[diff]
        diff_pct = (v["passed"] / v["total"] * 100) if v["total"] else 0.0
        print(f"  {diff:<12} {v['passed']:>8} {v['total']:>6} {diff_pct:>9.1f}%")
    print()

    # Latencias
    print("  Latencias promedio:")
    if ret_latencies:
        print(f"    Retrieval  : {mean(ret_latencies):.1f} ms  (max {max(ret_latencies):.1f} ms)")
    if plan_latencies:
        print(f"    Planner    : {mean(plan_latencies):.1f} ms  (max {max(plan_latencies):.1f} ms)")
    if llm_latencies and llm_enabled:
        print(f"    LLM        : {mean(llm_latencies):.1f} ms  (max {max(llm_latencies):.1f} ms)")
    print()

    # Casos fallidos
    failed = [r for r in results if not r["case_ok"]]
    if failed:
        print(f"  Casos fallidos ({len(failed)}):")
        for r in failed:
            all_fails = []
            for key in ("ret_result", "plan_result", "llm_result"):
                if r.get(key):
                    all_fails.extend(r[key]["failures"])
            for f in all_fails:
                print(f"    - [{r['id']}] {f}")
        print()
    else:
        print("  Todos los casos pasaron correctamente.")
        print()

    print(SEP_THICK)


# ---------------------------------------------------------------------------
# Exportar informe JSON
# ---------------------------------------------------------------------------

def build_json_report(
    results: list[dict],
    args: argparse.Namespace,
    total_elapsed: float,
    llm_enabled: bool,
) -> dict:
    total = len(results)
    passed = sum(1 for r in results if r["case_ok"])
    by_cat: dict[str, dict] = defaultdict(lambda: {"total": 0, "passed": 0})
    by_diff: dict[str, dict] = defaultdict(lambda: {"total": 0, "passed": 0})

    for r in results:
        by_cat[r["category"]]["total"] += 1
        by_cat[r["category"]]["passed"] += int(r["case_ok"])
        by_diff[r["difficulty"]]["total"] += 1
        by_diff[r["difficulty"]]["passed"] += int(r["case_ok"])

    ret_lats = [r["ret_result"]["latency_s"] * 1000 for r in results if r.get("ret_result")]
    plan_lats = [r["plan_result"]["latency_s"] * 1000 for r in results if r.get("plan_result")]
    llm_lats = [r["llm_result"]["latency_s"] * 1000 for r in results if r.get("llm_result")]

    return {
        "meta": {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "dataset": str(args.cases.name),
            "vector_backend": args.vector_backend,
            "embedding_model": args.embedding_model,
            "llm_evaluation": llm_enabled,
        },
        "summary": {
            "total": total,
            "passed": passed,
            "failed": total - passed,
            "accuracy": round(passed / total, 4) if total else 0.0,
            "total_elapsed_s": round(total_elapsed, 2),
            "by_category": {
                cat: {
                    "total": v["total"],
                    "passed": v["passed"],
                    "accuracy": round(v["passed"] / v["total"], 4) if v["total"] else 0.0,
                }
                for cat, v in by_cat.items()
            },
            "by_difficulty": {
                diff: {
                    "total": v["total"],
                    "passed": v["passed"],
                    "accuracy": round(v["passed"] / v["total"], 4) if v["total"] else 0.0,
                }
                for diff, v in by_diff.items()
            },
            "latency_ms": {
                "retrieval_avg": round(mean(ret_lats), 2) if ret_lats else None,
                "retrieval_max": round(max(ret_lats), 2) if ret_lats else None,
                "planner_avg": round(mean(plan_lats), 2) if plan_lats else None,
                "planner_max": round(max(plan_lats), 2) if plan_lats else None,
                "llm_avg": round(mean(llm_lats), 2) if llm_lats else None,
                "llm_max": round(max(llm_lats), 2) if llm_lats else None,
            },
        },
        "cases": [
            {
                "id": r["id"],
                "category": r["category"],
                "difficulty": r["difficulty"],
                "question": r["question"],
                "ok": r["case_ok"],
                "retrieval": {
                    "ok": r["ret_result"]["ok"],
                    "latency_ms": round(r["ret_result"]["latency_s"] * 1000, 2),
                    "retrieved_sources": r["ret_result"]["retrieved_sources"],
                    "failures": r["ret_result"]["failures"],
                } if r.get("ret_result") else None,
                "planner": {
                    "ok": r["plan_result"]["ok"],
                    "latency_ms": round(r["plan_result"]["latency_s"] * 1000, 2),
                    "actual_intent": r["plan_result"]["actual_intent"],
                    "confidence": r["plan_result"]["confidence"],
                    "failures": r["plan_result"]["failures"],
                } if r.get("plan_result") else None,
                "llm": {
                    "ok": r["llm_result"]["ok"],
                    "latency_ms": round(r["llm_result"]["latency_s"] * 1000, 2),
                    "answer_excerpt": r["llm_result"]["answer_excerpt"],
                    "failures": r["llm_result"]["failures"],
                } if r.get("llm_result") else None,
            }
            for r in results
        ],
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    args = parse_args()
    cases = load_cases(args.cases)

    # Autostart de Qdrant si aplica
    managed_qdrant: ManagedQdrant | None = None
    if args.vector_backend == "qdrant" and not args.no_qdrant_autostart:
        managed_qdrant = ManagedQdrant(qdrant_is_available)
        if not managed_qdrant.start():
            print(
                f"[WARN] Qdrant no esta disponible en {QDRANT_URL}. "
                "Los casos documentales pueden fallar.",
                file=sys.stderr,
            )

    llm_enabled = args.run_llm and ollama_is_available()
    if args.run_llm and not llm_enabled:
        print("[WARN] Ollama no responde. Evaluacion LLM desactivada.\n", file=sys.stderr)

    print_header(args, cases)

    results: list[dict] = []
    global_start = time.perf_counter()

    for case in cases:
        category = case.get("category", "cba")
        ret_result: dict | None = None
        plan_result: dict | None = None
        llm_result: dict | None = None

        # Retrieval documental
        if category in {"cba", "rules", "hybrid"}:
            ret_result = evaluate_retrieval(case, args)

        # Planner semantico NBA
        if category in {"nba_api", "hybrid"}:
            plan_result = evaluate_planner(case)

        # Generacion LLM (solo si se solicita y hay contexto)
        if llm_enabled and ret_result and ret_result["contexts"] and not ret_result["failures"]:
            llm_result = evaluate_llm(
                case,
                ret_result["contexts"],
                ret_result["retrieval_question"],
            )

        case_ok = print_case_result(case, ret_result, plan_result, llm_result)

        results.append({
            "id": case.get("id", "?"),
            "category": category,
            "difficulty": case.get("difficulty", "?"),
            "question": case.get("question", ""),
            "case_ok": case_ok,
            "ret_result": ret_result,
            "plan_result": plan_result,
            "llm_result": llm_result,
        })

    total_elapsed = time.perf_counter() - global_start

    if managed_qdrant and managed_qdrant.started_here:
        managed_qdrant.stop()

    print_summary(results, total_elapsed, llm_enabled)

    # Exportar JSON si se solicita
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        report = build_json_report(results, args, total_elapsed, llm_enabled)
        args.json_out.write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"  Informe JSON guardado en: {args.json_out}")
        print()

    passed = sum(1 for r in results if r["case_ok"])
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
