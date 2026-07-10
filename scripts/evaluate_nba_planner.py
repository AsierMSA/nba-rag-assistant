#!/usr/bin/env python3
"""Evalua el planner semantico de consultas vivas NBA."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ragcore.nba_intents import NBA_INTENT_SPECS  # noqa: E402
from ragcore.nba_tools import build_nba_query_plan, maybe_fetch_nba_api  # noqa: E402

DEFAULT_CASES = PROJECT_ROOT / "config" / "nba_planner_eval.json"
CHECKS = (
    ("expected_intent", "intent", "intent"),
    ("expected_team", "team_name", "team"),
    ("expected_player", "player_name", "player"),
    ("expected_round", "playoff_round", "round"),
    ("expected_conference", "conference", "conference"),
    ("expected_division", "division", "division"),
    ("expected_stat", "stat", "stat"),
    ("expected_season", "season", "season"),
    ("expected_rank", "rank", "rank"),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evalua planner NBA con metricas agregadas, cobertura y matriz de errores."
    )
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument(
        "--include-api",
        action="store_true",
        help="Ejecuta tambien las llamadas NBA API planeadas y mide latencia/errores.",
    )
    parser.add_argument(
        "--json-out",
        type=Path,
        help="Guarda un informe JSON con resultados por caso y metricas agregadas.",
    )
    return parser.parse_args()


def load_cases(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("El archivo de casos debe ser una lista JSON.")
    return [case for case in data if isinstance(case, dict)]


def failures_for_case(case: dict, plan) -> list[str]:
    failures = []
    if case.get("expected_intent") is None:
        return [] if plan is None else [f"se esperaba no enrutar; obtenido {plan.intent!r}"]
    if plan is None:
        return ["sin plan"]

    for key, attr, label in CHECKS:
        expected = case.get(key)
        actual = getattr(plan, attr)
        if expected is not None and actual != expected:
            failures.append(f"{label}: esperado {expected!r}, obtenido {actual!r}")
    return failures


def plan_to_dict(plan) -> dict | None:
    if plan is None:
        return None
    return {
        "intent": plan.intent,
        "confidence": plan.confidence,
        "team": plan.team_name,
        "player": plan.player_name,
        "round": plan.playoff_round,
        "conference": plan.conference,
        "division": plan.division,
        "stat": plan.stat,
        "season": plan.season,
        "rank": plan.rank,
        "reason": plan.reason,
    }


def plan_label(plan) -> str:
    if plan is None:
        return "none"
    return (
        f"{plan.intent} team={plan.team_name} player={plan.player_name} round={plan.playoff_round} "
        f"conf={plan.conference} stat={plan.stat} season={plan.season} rank={plan.rank} "
        f"confidence={plan.confidence:.2f}"
    )


def percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * pct)))
    return ordered[index]


def evaluate_case(case: dict, include_api: bool) -> dict:
    question = str(case["question"])
    started = time.perf_counter()
    plan = build_nba_query_plan(question)
    planner_seconds = time.perf_counter() - started
    failures = failures_for_case(case, plan)
    api_seconds = None
    api_ok = None
    api_errors: list[str] = []
    api_kinds: list[str] = []
    if include_api and plan is not None:
        api_started = time.perf_counter()
        api_results = maybe_fetch_nba_api(question)
        api_seconds = time.perf_counter() - api_started
        api_kinds = [result.kind for result in api_results]
        api_errors = [str(result.error) for result in api_results if result.error]
        api_ok = bool(api_results) and not api_errors

    expected_intent = case.get("expected_intent")
    actual_intent = None if plan is None else plan.intent
    return {
        "id": case.get("id", question),
        "question": question,
        "expected_intent": expected_intent,
        "actual_intent": actual_intent,
        "ok": not failures,
        "failures": failures,
        "planner_seconds": planner_seconds,
        "api_seconds": api_seconds,
        "api_ok": api_ok,
        "api_kinds": api_kinds,
        "api_errors": api_errors,
        "plan": plan_to_dict(plan),
    }


def build_report(results: list[dict], include_api: bool) -> dict:
    total = len(results)
    passed = sum(1 for result in results if result["ok"])
    planner_latencies = [float(result["planner_seconds"]) for result in results]
    api_latencies = [
        float(result["api_seconds"])
        for result in results
        if result["api_seconds"] is not None
    ]
    expected_intents = {
        str(result["expected_intent"])
        for result in results
        if result["expected_intent"] is not None
    }
    registered_intents = set(NBA_INTENT_SPECS)
    confusion = Counter(
        (str(result["expected_intent"]), str(result["actual_intent"]))
        for result in results
    )
    by_intent: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "passed": 0})
    for result in results:
        key = str(result["expected_intent"])
        by_intent[key]["total"] += 1
        by_intent[key]["passed"] += int(result["ok"])

    api_errors = [error for result in results for error in result["api_errors"]]
    api_ok_values = [result["api_ok"] for result in results if result["api_ok"] is not None]
    return {
        "total": total,
        "passed": passed,
        "failed": total - passed,
        "accuracy": passed / total if total else 0.0,
        "planner_latency": {
            "avg_ms": mean(planner_latencies) * 1000 if planner_latencies else 0.0,
            "p95_ms": percentile(planner_latencies, 0.95) * 1000,
            "max_ms": max(planner_latencies) * 1000 if planner_latencies else 0.0,
        },
        "api_latency": {
            "enabled": include_api,
            "avg_ms": mean(api_latencies) * 1000 if api_latencies else 0.0,
            "p95_ms": percentile(api_latencies, 0.95) * 1000,
            "max_ms": max(api_latencies) * 1000 if api_latencies else 0.0,
            "ok": sum(1 for value in api_ok_values if value),
            "failed": sum(1 for value in api_ok_values if value is False),
            "errors": api_errors,
        },
        "intent_coverage": {
            "registered": len(registered_intents),
            "covered": len(expected_intents & registered_intents),
            "missing": sorted(registered_intents - expected_intents),
            "unknown_expected": sorted(expected_intents - registered_intents),
        },
        "by_intent": dict(sorted(by_intent.items())),
        "confusion_matrix": {
            f"{expected}->{actual}": count
            for (expected, actual), count in sorted(confusion.items())
        },
        "failed_cases": [
            {
                "id": result["id"],
                "question": result["question"],
                "expected_intent": result["expected_intent"],
                "actual_intent": result["actual_intent"],
                "failures": result["failures"],
            }
            for result in results
            if not result["ok"]
        ],
    }


def print_report(results: list[dict], report: dict) -> None:
    for result in results:
        status = "OK" if result["ok"] else "FAIL"
        plan = "none" if result["plan"] is None else plan_label_from_dict(result["plan"])
        print(f"{status} {result['id']}: {plan} planner={result['planner_seconds'] * 1000:.1f}ms")
        if result["failures"]:
            print("  " + "; ".join(result["failures"]))
        if result["api_seconds"] is not None:
            api_status = "OK" if result["api_ok"] else "FAIL"
            print(f"  API {api_status}: {result['api_seconds'] * 1000:.1f}ms kinds={result['api_kinds']}")
            if result["api_errors"]:
                print("  API errors: " + " | ".join(result["api_errors"]))

    print(
        f"\nPlanner NBA: {report['passed']}/{report['total']} casos OK "
        f"({report['accuracy'] * 100:.1f}%)"
    )
    latency = report["planner_latency"]
    print(
        "Latencia planner: "
        f"avg={latency['avg_ms']:.1f}ms p95={latency['p95_ms']:.1f}ms max={latency['max_ms']:.1f}ms"
    )
    coverage = report["intent_coverage"]
    print(
        "Cobertura intents: "
        f"{coverage['covered']}/{coverage['registered']} registrados cubiertos"
    )
    if coverage["missing"]:
        print("Intents registrados sin caso: " + ", ".join(coverage["missing"]))
    if coverage["unknown_expected"]:
        print("Intents esperados no registrados: " + ", ".join(coverage["unknown_expected"]))

    print("\nAccuracy por intent:")
    for intent, values in report["by_intent"].items():
        total = values["total"]
        passed = values["passed"]
        print(f"- {intent}: {passed}/{total} ({(passed / total) * 100:.1f}%)")

    print("\nMatriz expected -> actual:")
    for label, count in report["confusion_matrix"].items():
        print(f"- {label}: {count}")

    if report["failed_cases"]:
        print("\nCasos fallidos:")
        for failed in report["failed_cases"]:
            print(f"- {failed['id']}: " + "; ".join(failed["failures"]))

    if report["api_latency"]["enabled"]:
        api = report["api_latency"]
        print(
            "\nNBA API: "
            f"ok={api['ok']} fail={api['failed']} "
            f"avg={api['avg_ms']:.1f}ms p95={api['p95_ms']:.1f}ms max={api['max_ms']:.1f}ms"
        )


def plan_label_from_dict(plan: dict) -> str:
    return (
        f"{plan['intent']} team={plan['team']} player={plan['player']} round={plan['round']} "
        f"conf={plan['conference']} stat={plan['stat']} season={plan['season']} rank={plan['rank']} "
        f"confidence={plan['confidence']:.2f}"
    )


def main() -> int:
    args = parse_args()
    cases = load_cases(args.cases)
    results = [evaluate_case(case, args.include_api) for case in cases]
    report = build_report(results, args.include_api)
    print_report(results, report)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps({"summary": report, "cases": results}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return 0 if report["passed"] == report["total"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
