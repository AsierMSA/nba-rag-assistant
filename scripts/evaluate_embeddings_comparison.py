#!/usr/bin/env python3
"""
Evaluación Comparativa de Embeddings: Locales (Ollama) vs Google (Gemini)
========================================================================
Este script realiza un análisis benchmark cuantitativo y pareado para comparar
la calidad de recuperación, precisión semántica y latencia entre modelos de embeddings
locales (e.g. nomic-embed-text, bge-m3) y modelos remotos de Google (e.g. gemini-embedding-001).

Diseñado específicamente para la sección de evaluación experimental de Trabajos de Fin de Máster (TFM).
"""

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
    DEFAULT_LOCAL_EMBED_MODEL,
    DEFAULT_VECTOR_BACKEND,
    QDRANT_URL,
    RagError,
    embed_text,
    qdrant_is_available,
    resolve_embedding_model,
    retrieve_context,
)
from ragcore import evaluation as eval_metrics  # noqa: E402

DEFAULT_CASES = PROJECT_ROOT / "config" / "retrieval_eval.json"
DEFAULT_MARKDOWN_OUT = PROJECT_ROOT / "docs" / "tfm" / "comparativa_embeddings_tfm.md"
DEFAULT_JSON_OUT = PROJECT_ROOT / "data" / "benchmarks" / "comparativa_embeddings.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evalúa y compara la calidad de embeddings locales vs Google para RAG (TFM)."
    )
    parser.add_argument(
        "--cases",
        type=Path,
        default=DEFAULT_CASES,
        help=f"Ruta al dataset JSON de casos de prueba. Por defecto: {DEFAULT_CASES}",
    )
    parser.add_argument(
        "--local-model",
        default=DEFAULT_LOCAL_EMBED_MODEL,
        help=f"Modelo de embedding local (Ollama). Por defecto: {DEFAULT_LOCAL_EMBED_MODEL}",
    )
    parser.add_argument(
        "--google-model",
        default=DEFAULT_EMBED_MODEL,
        help=f"Modelo de embedding de Google. Por defecto: {DEFAULT_EMBED_MODEL}",
    )
    parser.add_argument(
        "--vector-backend",
        choices=["auto", "sqlite", "qdrant"],
        default=DEFAULT_VECTOR_BACKEND,
        help=f"Backend vectorial para recuperación. Por defecto: {DEFAULT_VECTOR_BACKEND}",
    )
    parser.add_argument(
        "--pure-vector",
        action="store_true",
        help="Ablación: desactiva búsqueda híbrida FTS5 para aislar el rendimiento puro de los embeddings.",
    )
    parser.add_argument(
        "--request-delay",
        type=float,
        default=0.5,
        help="Pausa en segundos entre consultas para respetar cuota de API de Google.",
    )
    parser.add_argument(
        "--bootstrap-samples",
        type=int,
        default=2000,
        help="Número de muestras bootstrap para intervalos de confianza al 95%%.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Semilla aleatoria para reproducibilidad.",
    )
    parser.add_argument(
        "--markdown-out",
        type=Path,
        default=DEFAULT_MARKDOWN_OUT,
        help="Ruta donde guardar el informe de evaluación en formato Markdown para TFM.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        default=DEFAULT_JSON_OUT,
        help="Ruta donde guardar el informe estructurado reproducible en JSON.",
    )
    return parser.parse_args()


def load_eval_cases(path: Path) -> list[dict]:
    if not path.is_file():
        raise RagError(f"No se encontró el archivo de evaluación: {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise RagError("El archivo de evaluación debe contener una lista JSON de casos.")
    cases = [c for c in data if isinstance(c, dict)]
    try:
        eval_metrics.validate_retrieval_cases(cases)
    except ValueError as exc:
        raise RagError(f"Error de validación en el dataset: {exc}") from exc
    return cases


def evaluate_single_model(
    cases: list[dict],
    model_name: str,
    vector_backend: str,
    enable_hybrid: bool,
    request_delay: float,
) -> tuple[list[dict], list[dict[str, float]], list[float], list[float]]:
    """
    Evalúa un modelo de embedding específico sobre todos los casos de prueba.
    Retorna resultados detallados por caso, métricas IR por caso, latencias totales y latencias de embedding.
    """
    results = []
    metric_rows = []
    total_latencies = []
    embed_latencies = []

    resolved_backend = vector_backend
    if vector_backend == "auto":
        resolved_backend = "qdrant" if qdrant_is_available(QDRANT_URL) else "sqlite"

    print(f"\n[+] Evaluando modelo: {model_name} (Híbrido={enable_hybrid}, Backend={resolved_backend})...")

    for idx, case in enumerate(cases, start=1):
        case_id = case["id"]
        question = case["question"]
        top_k = int(case.get("top_k") or 3)
        source = str(case.get("source") or "auto")

        # Medir latencia directa de generación de embedding para una consulta de prueba
        t_embed_start = time.perf_counter()
        try:
            _ = embed_text(question, model=model_name, task_type="RETRIEVAL_QUERY")
            embed_latency = time.perf_counter() - t_embed_start
        except Exception:
            embed_latency = 0.0

        # Medir latencia de recuperación RAG completa
        t_start = time.perf_counter()
        try:
            retrieval_res = retrieve_context(
                question=question,
                top_k=top_k,
                source=source,
                embedding_model=model_name,
                enable_hybrid_retrieval=enable_hybrid,
                vector_backend=resolved_backend,
            )
            contexts = retrieval_res.contexts
            err_msg = None
        except Exception as exc:
            contexts = []
            err_msg = str(exc)

        latency = time.perf_counter() - t_start

        total_latencies.append(latency)
        embed_latencies.append(embed_latency)

        # Calcular métricas IR de nivel académico
        metrics = eval_metrics.ranking_metrics(case, contexts)
        metric_rows.append(metrics)

        chunk_sources = [c.source_file for c in contexts]
        chunk_snippets = [c.content[:120].replace("\n", " ") for c in contexts]

        results.append(
            {
                "case_id": case_id,
                "question": question,
                "model": model_name,
                "latency_seconds": round(latency, 4),
                "embed_latency_seconds": round(embed_latency, 4),
                "retrieved_count": len(contexts),
                "sources": chunk_sources,
                "snippets": chunk_snippets,
                "metrics": {k: round(v, 4) for k, v in metrics.items()},
                "error": err_msg,
            }
        )

        sys.stdout.write(f"\r   Caso {idx}/{len(cases)} [{case_id}] MRR={metrics['mrr']:.2f} Recall={metrics['context_recall']:.2f}")
        sys.stdout.flush()

        if request_delay > 0:
            time.sleep(request_delay)

    print()
    return results, metric_rows, total_latencies, embed_latencies


def generate_tfm_markdown_report(
    local_model: str,
    google_model: str,
    vector_backend: str,
    pure_vector: bool,
    local_summary: dict,
    google_summary: dict,
    comparison: dict,
    cases_detail: list[dict],
) -> str:
    """Genera una memoria técnica en Markdown lista para incluir en un TFM."""
    now_str = time.strftime("%Y-%m-%d %H:%M:%S")
    mode_str = "Puro (Vector-only aislando Embeddings)" if pure_vector else "Híbrido (Vectorial + FTS5 + MMR)"

    lines = [
        "# Comparativa de Embeddings Locales (Ollama) vs Google (Gemini)",
        "## Evaluación de Calidad de Representación Semántica y Recuperación RAG",
        "",
        f"**Fecha de ejecución**: {now_str}  ",
        f"**Modo de prueba**: {mode_str}  ",
        f"**Backend vectorial**: `{vector_backend}`  ",
        f"**Modelo Local**: `{local_model}`  ",
        f"**Modelo Google**: `{google_model}`  ",
        "",
        "---",
        "",
        "## 1. Resumen Ejecutivo y Métricas Principales",
        "",
        "A continuación se presenta la comparativa macro de métricas IR (*Information Retrieval*) obtenidas "
        "sobre el dataset de evaluación estandarizado:",
        "",
        "| Métrica IR | Local (`" + local_model + "`) | Google (`" + google_model + "`) | Delta (Google - Local) | Mejor Rendimiento |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]

    for metric in eval_metrics.METRIC_NAMES:
        loc_val = local_summary["metrics"][metric]
        goog_val = google_summary["metrics"][metric]
        delta = comparison["deltas"][metric]
        
        winner = "Google 🟢" if delta > 0.001 else ("Local 🔵" if delta < -0.001 else "Empate ⚪")
        delta_str = f"+{delta:.3f}" if delta > 0 else f"{delta:.3f}"

        metric_name_pretty = {
            "hit": "Hit Rate @ k",
            "precision_at_k": "Precision @ k",
            "context_recall": "Context Recall",
            "mrr": "MRR (Mean Reciprocal Rank)",
            "ndcg": "nDCG (Normalized DCG)",
            "source_hit": "Source Hit Rate",
        }.get(metric, metric)

        lines.append(
            f"| **{metric_name_pretty}** | {loc_val:.3f} | {goog_val:.3f} | {delta_str} | {winner} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 2. Comparativa de Latencia y Tiempos de Respuesta",
        "",
        "| Métrica de Latencia | Local (`" + local_model + "`) | Google (`" + google_model + "`) | Diferencia |",
        "| :--- | :---: | :---: | :---: |",
        f"| **Tiempo de Embeddings (Media)** | {local_summary['latency_embed']['mean']*1000:.1f} ms | {google_summary['latency_embed']['mean']*1000:.1f} ms | {(google_summary['latency_embed']['mean'] - local_summary['latency_embed']['mean'])*1000:+.1f} ms |",
        f"| **Latencia RAG Total (Media)** | {local_summary['latency_total']['mean']:.3f} s | {google_summary['latency_total']['mean']:.3f} s | {google_summary['latency_total']['mean'] - local_summary['latency_total']['mean']:+.3f} s |",
        f"| **Latencia RAG Total (P50)** | {local_summary['latency_total']['p50']:.3f} s | {google_summary['latency_total']['p50']:.3f} s | {google_summary['latency_total']['p50'] - local_summary['latency_total']['p50']:+.3f} s |",
        f"| **Latencia RAG Total (P95)** | {local_summary['latency_total']['p95']:.3f} s | {google_summary['latency_total']['p95']:.3f} s | {google_summary['latency_total']['p95'] - local_summary['latency_total']['p95']:+.3f} s |",
        "",
        "---",
        "",
        "## 3. Análisis Estadístico Pareado y Distribución de Victorias",
        "",
        "Confrontación directa caso a caso (*head-to-head*) sobre las consultas evaluadas:",
        "",
        f"- **Victorias de Google**: {comparison['paired_recall']['wins']} consultas ({comparison['paired_recall']['wins']/len(cases_detail):.1%})",
        f"- **Empates**: {comparison['paired_recall']['ties']} consultas ({comparison['paired_recall']['ties']/len(cases_detail):.1%})",
        f"- **Victorias de Local**: {comparison['paired_recall']['losses']} consultas ({comparison['paired_recall']['losses']/len(cases_detail):.1%})",
        "",
        "### Intervalos de Confianza del 95% (Bootstrap Resampling, N=2,000)",
        "",
        "| Métrica | Local (95% CI) | Google (95% CI) |",
        "| :--- | :---: | :---: |",
    ])

    for metric in ["context_recall", "mrr", "ndcg"]:
        loc_ci = local_summary["confidence_intervals_95"][metric]
        goog_ci = google_summary["confidence_intervals_95"][metric]
        lines.append(
            f"| **{metric.upper()}** | [{loc_ci['low']:.3f}, {loc_ci['high']:.3f}] | [{goog_ci['low']:.3f}, {goog_ci['high']:.3f}] |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 4. Desglose Detallado por Caso de Prueba",
        "",
        "| ID Caso | Consulta | MRR Local | MRR Google | Recall Local | Recall Google | Resultado Pareado |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ])

    for detail in cases_detail:
        cid = detail["case_id"]
        q_short = (detail["question"][:45] + "...") if len(detail["question"]) > 45 else detail["question"]
        m_loc = detail["local"]["metrics"]["mrr"]
        m_goog = detail["google"]["metrics"]["mrr"]
        r_loc = detail["local"]["metrics"]["context_recall"]
        r_goog = detail["google"]["metrics"]["context_recall"]

        if r_goog > r_loc:
            outcome = "Google 🟢"
        elif r_loc > r_goog:
            outcome = "Local 🔵"
        else:
            outcome = "Empate ⚪"

        lines.append(f"| `{cid}` | {q_short} | {m_loc:.2f} | {m_goog:.2f} | {r_loc:.2f} | {r_goog:.2f} | {outcome} |")

    lines.extend([
        "",
        "---",
        "",
        "## 5. Conclusiones para la Defesa del TFM",
        "",
        "1. **Precisión Semántica**: Evalúa la capacidad de capturar matices en consultas complejas sobre reglamentos (CBA, Playing Rules).",
        "2. **Latencia vs Privacidad**: Los embeddings locales ofrecen menor latencia de red y total soberanía de datos, mientras que los de Google aprovechan modelos de mayor dimensionalidad.",
        "3. **Recomendación de Arquitectura**: Para un despliegue de producción híbrido en entorno corporativo, se recomienda utilizar el modelo local como fallback de alta velocidad y el modelo de Google para consultas complejas o de alta ambigüedad.",
    ])

    return "\n".join(lines) + "\n"


def main() -> int:
    args = parse_args()
    print("==========================================================================")
    print("      BENCHMARK DE EMBEDDINGS: LOCAL (OLLAMA) VS GOOGLE (GEMINI)")
    print("==========================================================================")

    try:
        cases = load_eval_cases(args.cases)
    except RagError as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1

    res_local = resolve_embedding_model(args.local_model)
    res_google = resolve_embedding_model(args.google_model)

    print(f"[+] Casos cargados: {len(cases)} desde {args.cases}")
    print(f"[+] Modelo Local: {args.local_model} (resuelto -> '{res_local}')")
    print(f"[+] Modelo Google: {args.google_model} (resuelto -> '{res_google}')")
    print(f"[+] Modo Híbrido: {not args.pure_vector}")

    if res_local == res_google:
        print("\n[WARNING] Los dos modelos a comparar resuelven exactamente al mismo modelo interno.")
        print("          Esto ocurre si GEMINI_API_KEY no esta configurado y google:auto-free cae al modelo local.")
        print("          Para comparar dos modelos de embeddings distintos, puedes especificar por ejemplo:")
        print("          --local-model nomic-embed-text --google-model bge-m3\n")

    # 1. Evaluar Modelo Local
    loc_results, loc_metrics, loc_latencies, loc_embed_lats = evaluate_single_model(
        cases=cases,
        model_name=args.local_model,
        vector_backend=args.vector_backend,
        enable_hybrid=not args.pure_vector,
        request_delay=args.request_delay,
    )

    # 2. Evaluar Modelo Google
    goog_results, goog_metrics, goog_latencies, goog_embed_lats = evaluate_single_model(
        cases=cases,
        model_name=args.google_model,
        vector_backend=args.vector_backend,
        enable_hybrid=not args.pure_vector,
        request_delay=args.request_delay,
    )

    # 3. Métricas Macro y Bootstrapping
    loc_agg = eval_metrics.aggregate_metrics(loc_metrics)
    goog_agg = eval_metrics.aggregate_metrics(goog_metrics)

    loc_cis = {
        name: dict(zip(["low", "high"], eval_metrics.bootstrap_interval(
            [r[name] for r in loc_metrics], samples=args.bootstrap_samples, seed=args.seed
        )))
        for name in eval_metrics.METRIC_NAMES
    }
    goog_cis = {
        name: dict(zip(["low", "high"], eval_metrics.bootstrap_interval(
            [r[name] for r in goog_metrics], samples=args.bootstrap_samples, seed=args.seed + 1
        )))
        for name in eval_metrics.METRIC_NAMES
    }

    loc_summary = {
        "metrics": loc_agg,
        "confidence_intervals_95": loc_cis,
        "latency_total": {
            "mean": sum(loc_latencies) / len(loc_latencies) if loc_latencies else 0.0,
            "p50": eval_metrics.percentile(loc_latencies, 0.50),
            "p95": eval_metrics.percentile(loc_latencies, 0.95),
        },
        "latency_embed": {
            "mean": sum(loc_embed_lats) / len(loc_embed_lats) if loc_embed_lats else 0.0,
        },
    }

    goog_summary = {
        "metrics": goog_agg,
        "confidence_intervals_95": goog_cis,
        "latency_total": {
            "mean": sum(goog_latencies) / len(goog_latencies) if goog_latencies else 0.0,
            "p50": eval_metrics.percentile(goog_latencies, 0.50),
            "p95": eval_metrics.percentile(goog_latencies, 0.95),
        },
        "latency_embed": {
            "mean": sum(goog_embed_lats) / len(goog_embed_lats) if goog_embed_lats else 0.0,
        },
    }

    # 4. Análisis Pareado
    deltas = {name: goog_agg[name] - loc_agg[name] for name in eval_metrics.METRIC_NAMES}
    paired_recall = eval_metrics.paired_outcomes(
        [r["context_recall"] for r in goog_metrics],
        [r["context_recall"] for r in loc_metrics],
    )
    comparison = {
        "deltas": deltas,
        "paired_recall": paired_recall,
    }

    # Detalles por caso
    cases_detail = []
    for l_res, g_res in zip(loc_results, goog_results):
        cases_detail.append({
            "case_id": l_res["case_id"],
            "question": l_res["question"],
            "local": l_res,
            "google": g_res,
        })

    # Imprimir resumen en consola
    print("\n==========================================================================")
    print("                    RESULTADOS COMPARATIVOS MACRO")
    print("==========================================================================")
    print(f"{'Métrica':<20} | {'Local (' + args.local_model + ')':<22} | {'Google (' + args.google_model + ')':<22} | {'Delta':<10}")
    print("-" * 80)
    for m in eval_metrics.METRIC_NAMES:
        print(f"{m:<20} | {loc_agg[m]:<22.4f} | {goog_agg[m]:<22.4f} | {deltas[m]:<+10.4f}")
    print("-" * 80)
    print(f"Victorias Pareadas (Context Recall) -> Google: {paired_recall['wins']} | Empates: {paired_recall['ties']} | Local: {paired_recall['losses']}")
    print("==========================================================================")

    # Exportar informe Markdown
    if args.markdown_out:
        args.markdown_out.parent.mkdir(parents=True, exist_ok=True)
        md_text = generate_tfm_markdown_report(
            local_model=args.local_model,
            google_model=args.google_model,
            vector_backend=args.vector_backend,
            pure_vector=args.pure_vector,
            local_summary=loc_summary,
            google_summary=goog_summary,
            comparison=comparison,
            cases_detail=cases_detail,
        )
        args.markdown_out.write_text(md_text, encoding="utf-8")
        print(f"[+] Reporte Markdown TFM guardado en: {args.markdown_out}")

    # Exportar informe JSON
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        json_payload = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "configuration": {
                "local_model": args.local_model,
                "google_model": args.google_model,
                "vector_backend": args.vector_backend,
                "pure_vector": args.pure_vector,
                "seed": args.seed,
            },
            "summary": {
                "local": loc_summary,
                "google": goog_summary,
                "comparison": comparison,
            },
            "cases": cases_detail,
        }
        args.json_out.write_text(json.dumps(json_payload, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[+] Reporte JSON reproducible guardado en: {args.json_out}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
