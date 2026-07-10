"""Utilidades puras para evaluar retrieval de forma reproducible."""

from __future__ import annotations

import math
import random
from collections import defaultdict
from collections.abc import Iterable, Sequence
from typing import Any


METRIC_NAMES = (
    "hit",
    "precision_at_k",
    "context_recall",
    "mrr",
    "ndcg",
    "source_hit",
)


def validate_retrieval_cases(cases: Sequence[dict[str, Any]]) -> None:
    """Falla pronto ante datasets ambiguos o imposibles de interpretar."""
    seen_ids: set[str] = set()
    supported_sources = {"auto", "cba", "rules", "user"}
    for index, case in enumerate(cases, start=1):
        case_id = str(case.get("id") or "").strip()
        if not case_id:
            raise ValueError(f"Caso {index}: falta un id estable.")
        if case_id in seen_ids:
            raise ValueError(f"Caso {index}: id duplicado '{case_id}'.")
        seen_ids.add(case_id)
        if not str(case.get("question") or "").strip():
            raise ValueError(f"Caso {case_id}: falta question.")
        source = str(case.get("source") or "auto").strip()
        if source not in supported_sources:
            raise ValueError(f"Caso {case_id}: source no soportado '{source}'.")
        try:
            top_k = int(case.get("top_k") or 3)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Caso {case_id}: top_k debe ser entero.") from exc
        if top_k <= 0:
            raise ValueError(f"Caso {case_id}: top_k debe ser mayor que cero.")
        terms = case.get("must_terms") or []
        if not isinstance(terms, list):
            raise ValueError(f"Caso {case_id}: must_terms debe ser una lista.")
        tags = case.get("tags") or []
        if not isinstance(tags, list):
            raise ValueError(f"Caso {case_id}: tags debe ser una lista.")


def _expected_source(case: dict[str, Any]) -> str:
    return str(case.get("must_source") or case.get("expected_source") or "").strip()


def _expected_terms(case: dict[str, Any]) -> list[str]:
    return [
        str(term).strip().lower()
        for term in case.get("must_terms") or []
        if str(term).strip()
    ]


def chunk_relevance(case: dict[str, Any], chunk: Any) -> float:
    """Relevancia graduada proxy: fuente correcta y cobertura terminologica."""
    expected_source = _expected_source(case)
    if expected_source and chunk.source_file != expected_source:
        return 0.0
    terms = _expected_terms(case)
    if not terms:
        return 1.0 if expected_source else 0.0
    content = chunk.content.lower()
    return sum(term in content for term in terms) / len(terms)


def _dcg(relevance: Sequence[float]) -> float:
    return sum(rel / math.log2(rank + 1) for rank, rel in enumerate(relevance, start=1))


def ranking_metrics(case: dict[str, Any], contexts: Sequence[Any]) -> dict[str, float]:
    """Calcula metricas macro por consulta con relevancia graduada explicable."""
    grades = [chunk_relevance(case, chunk) for chunk in contexts]
    binary = [grade > 0.0 for grade in grades]
    first_rank = next((rank for rank, relevant in enumerate(binary, start=1) if relevant), 0)
    terms = _expected_terms(case)
    joined = "\n\n".join(chunk.content for chunk in contexts).lower()
    found_terms = sum(term in joined for term in terms)
    ideal = sorted(grades, reverse=True)
    ideal_dcg = _dcg(ideal)
    expected_source = _expected_source(case)
    return {
        "hit": float(any(binary)),
        "precision_at_k": sum(binary) / len(contexts) if contexts else 0.0,
        "context_recall": found_terms / len(terms) if terms else 1.0,
        "mrr": 1.0 / first_rank if first_rank else 0.0,
        "ndcg": _dcg(grades) / ideal_dcg if ideal_dcg else 0.0,
        "source_hit": float(
            not expected_source
            or any(chunk.source_file == expected_source for chunk in contexts)
        ),
    }


def aggregate_metrics(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {name: 0.0 for name in METRIC_NAMES}
    return {
        name: sum(float(row.get(name, 0.0)) for row in rows) / len(rows)
        for name in METRIC_NAMES
    }


def percentile(values: Sequence[float], quantile: float) -> float:
    """Percentil interpolado linealmente, sin depender de NumPy."""
    if not values:
        return 0.0
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * min(1.0, max(0.0, quantile))
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def bootstrap_interval(
    values: Sequence[float],
    *,
    samples: int = 2000,
    seed: int = 42,
    confidence: float = 0.95,
) -> tuple[float, float]:
    """IC bootstrap determinista para la media macro entre consultas."""
    if not values:
        return 0.0, 0.0
    if samples <= 0:
        mean = sum(values) / len(values)
        return mean, mean
    rng = random.Random(seed)
    means = [
        sum(rng.choice(values) for _ in values) / len(values)
        for _ in range(samples)
    ]
    alpha = (1.0 - confidence) / 2.0
    return percentile(means, alpha), percentile(means, 1.0 - alpha)


def slice_metrics(
    cases: Sequence[dict[str, Any]],
    rows: Sequence[dict[str, float]],
) -> dict[str, dict[str, float]]:
    """Agrega por dificultad y etiquetas para detectar puntos ciegos."""
    grouped: dict[str, list[dict[str, float]]] = defaultdict(list)
    for case, row in zip(cases, rows):
        difficulty = str(case.get("difficulty") or "unspecified").strip()
        grouped[f"difficulty:{difficulty}"].append(row)
        for tag in case.get("tags") or []:
            tag_text = str(tag).strip()
            if tag_text:
                grouped[f"tag:{tag_text}"].append(row)
    return {name: aggregate_metrics(group_rows) for name, group_rows in sorted(grouped.items())}


def paired_outcomes(candidate: Iterable[float], baseline: Iterable[float]) -> dict[str, int]:
    candidate_values = list(candidate)
    baseline_values = list(baseline)
    if len(candidate_values) != len(baseline_values):
        raise ValueError("La comparacion pareada requiere el mismo numero de casos.")
    outcomes = {"wins": 0, "ties": 0, "losses": 0}
    for candidate_value, baseline_value in zip(candidate_values, baseline_values):
        if candidate_value > baseline_value:
            outcomes["wins"] += 1
        elif candidate_value < baseline_value:
            outcomes["losses"] += 1
        else:
            outcomes["ties"] += 1
    return outcomes
