"""Serializacion de resultados NBA para prompt, UI y evaluacion."""

from __future__ import annotations

from typing import Any

from .nba_models import MAX_ROWS_FOR_PROMPT, NbaApiResult


def nba_api_results_to_prompt(results: list[NbaApiResult]) -> str:
    if not results:
        return ""
    blocks = []
    for index, result in enumerate(results, start=1):
        if result.error:
            blocks.append(f"[NBA API {index}] {result.title}\nError: {result.error}")
            continue
        rows = result.rows[:MAX_ROWS_FOR_PROMPT]
        row_lines = []
        for row in rows:
            values = [f"{field}: {row.get(field, '')}" for field in result.fields if field in row]
            row_lines.append("- " + "; ".join(values))
        if not row_lines:
            row_lines.append("- Sin filas devueltas para esta consulta.")
        blocks.append(
            f"[NBA API {index}] {result.title}\n"
            f"Fuente: {result.source}\n"
            f"Cache: {'sí' if result.cache_hit else 'no'}\n"
            f"Resumen: {result.summary}\n"
            + "\n".join(row_lines)
        )
    return "\n\n".join(blocks)


def nba_api_results_to_dict(results: list[NbaApiResult]) -> list[dict[str, Any]]:
    return [
        {
            "kind": result.kind,
            "title": result.title,
            "summary": result.summary,
            "rows": result.rows,
            "fields": result.fields,
            "source": result.source,
            "error": result.error,
            "cache_hit": result.cache_hit,
        }
        for result in results
    ]
