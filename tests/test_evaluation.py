from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ragcore.evaluation import (  # noqa: E402
    aggregate_metrics,
    bootstrap_interval,
    paired_outcomes,
    percentile,
    ranking_metrics,
    slice_metrics,
    validate_retrieval_cases,
)
from ragcore.models import ChunkRecord  # noqa: E402


def chunk(source: str, content: str) -> ChunkRecord:
    return ChunkRecord(source, 1, 1, 0, content, [])


class EvaluationTests(unittest.TestCase):
    def test_validate_cases_rejects_duplicate_ids(self) -> None:
        cases = [
            {"id": "same", "question": "one"},
            {"id": "same", "question": "two"},
        ]
        with self.assertRaisesRegex(ValueError, "duplicado"):
            validate_retrieval_cases(cases)

    def test_ranking_metrics_reward_coverage_and_order(self) -> None:
        case = {
            "must_source": "cba.pdf",
            "must_terms": ["salary cap", "tax level"],
        }
        contexts = [
            chunk("cba.pdf", "Salary Cap and Tax Level"),
            chunk("rules.pdf", "salary cap"),
        ]
        metrics = ranking_metrics(case, contexts)
        self.assertEqual(metrics["hit"], 1.0)
        self.assertEqual(metrics["context_recall"], 1.0)
        self.assertEqual(metrics["mrr"], 1.0)
        self.assertEqual(metrics["source_hit"], 1.0)
        self.assertEqual(metrics["precision_at_k"], 0.5)

    def test_percentile_interpolates_and_bootstrap_is_reproducible(self) -> None:
        self.assertEqual(percentile([0.0, 10.0], 0.5), 5.0)
        first = bootstrap_interval([0.0, 1.0, 1.0], samples=100, seed=7)
        second = bootstrap_interval([0.0, 1.0, 1.0], samples=100, seed=7)
        self.assertEqual(first, second)

    def test_aggregate_slices_and_paired_outcomes(self) -> None:
        rows = [
            {name: 1.0 for name in ("hit", "precision_at_k", "context_recall", "mrr", "ndcg", "source_hit")},
            {name: 0.0 for name in ("hit", "precision_at_k", "context_recall", "mrr", "ndcg", "source_hit")},
        ]
        aggregate = aggregate_metrics(rows)
        self.assertEqual(aggregate["hit"], 0.5)
        slices = slice_metrics(
            [
                {"difficulty": "easy", "tags": ["cba"]},
                {"difficulty": "hard", "tags": ["cba"]},
            ],
            rows,
        )
        self.assertEqual(slices["tag:cba"]["mrr"], 0.5)
        self.assertEqual(
            paired_outcomes([1.0, 0.5, 0.0], [0.5, 0.5, 1.0]),
            {"wins": 1, "ties": 1, "losses": 1},
        )
        with self.assertRaisesRegex(ValueError, "mismo numero"):
            paired_outcomes([1.0], [])


if __name__ == "__main__":
    unittest.main()
