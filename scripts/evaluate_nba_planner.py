#!/usr/bin/env python3
"""Evalua el planner semantico de consultas vivas NBA."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ragcore.nba_tools import build_nba_query_plan  # noqa: E402

DEFAULT_CASES = PROJECT_ROOT / "config" / "nba_planner_eval.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evalua intent, equipo, conferencia y ronda del planner NBA."
    )
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    return parser.parse_args()


def load_cases(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("El archivo de casos debe ser una lista JSON.")
    return [case for case in data if isinstance(case, dict)]


def failures_for_case(case: dict, plan) -> list[str]:
    failures = []
    if plan is None:
        return ["sin plan"]

    checks = (
        ("expected_intent", plan.intent, "intent"),
        ("expected_team", plan.team_name, "team"),
        ("expected_round", plan.playoff_round, "round"),
        ("expected_conference", plan.conference, "conference"),
        ("expected_stat", plan.stat, "stat"),
    )
    for key, actual, label in checks:
        expected = case.get(key)
        if expected is not None and actual != expected:
            failures.append(f"{label}: esperado {expected!r}, obtenido {actual!r}")
    return failures


def main() -> int:
    args = parse_args()
    cases = load_cases(args.cases)
    passed = 0
    for case in cases:
        plan = build_nba_query_plan(str(case["question"]))
        failures = failures_for_case(case, plan)
        ok = not failures
        passed += int(ok)
        status = "OK" if ok else "FAIL"
        plan_label = "none" if plan is None else (
            f"{plan.intent} team={plan.team_name} round={plan.playoff_round} "
            f"conf={plan.conference} stat={plan.stat} confidence={plan.confidence:.2f}"
        )
        print(f"{status} {case.get('id', case['question'])}: {plan_label}")
        if failures:
            print("  " + "; ".join(failures))

    print(f"\nPlanner NBA: {passed}/{len(cases)} casos OK")
    return 0 if passed == len(cases) else 1


if __name__ == "__main__":
    raise SystemExit(main())
