from __future__ import annotations

import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rag_core import (  # noqa: E402
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_EMBED_MODEL,
    ChunkRecord,
    DocumentState,
    build_retrieval_query,
    chunk_pages,
    detect_source_preference,
    fetch_all_chunks,
    fetch_document_states,
    init_db,
    rank_chunks,
    replace_document_chunks,
)


class RagCoreTests(unittest.TestCase):
    def test_chunk_pages_splits_long_pages_with_overlap(self) -> None:
        page = (
            "Traveling violation and pivot foot. " * 12
            + "\n\n"
            + "Salary cap and tax level. " * 12
        )

        chunks = chunk_pages("sample.pdf", [page], chunk_size=180, overlap=40)

        self.assertGreater(len(chunks), 1)
        self.assertEqual(chunks[0][1], 1)
        self.assertEqual(chunks[0][2], 1)
        self.assertTrue(all(content for _, _, _, content in chunks))

    def test_detect_source_preference_for_rules_and_cba_terms(self) -> None:
        self.assertEqual(
            detect_source_preference("Que dice el reglamento sobre pasos?"),
            "rules",
        )
        self.assertEqual(
            detect_source_preference("What is the salary cap?"),
            "cba",
        )
        self.assertIsNone(detect_source_preference("Resume el contexto principal"))

    def test_retrieval_query_expands_spanish_terms(self) -> None:
        query = build_retrieval_query("Que es el impuesto de lujo?", "cba")

        self.assertIn("luxury tax", query)
        self.assertIn("tax level", query)

    def test_rank_chunks_respects_source_preference(self) -> None:
        chunks = [
            ChunkRecord(
                source_file="Official-2025-26-NBA-Playing-Rules_removed.pdf",
                page_start=1,
                page_end=1,
                chunk_index=0,
                content="traveling violation pivot foot",
                embedding=[1.0, 0.0],
            ),
            ChunkRecord(
                source_file="CBA_removed.pdf",
                page_start=1,
                page_end=1,
                chunk_index=0,
                content="salary cap tax level collective bargaining agreement",
                embedding=[0.0, 1.0],
            ),
        ]

        selected = rank_chunks(
            question="salary cap",
            question_embedding=[1.0, 0.0],
            chunks=chunks,
            top_k=1,
            source_preference="cba",
        )

        self.assertEqual(selected[0].source_file, "CBA_removed.pdf")

    def test_fetch_document_states_handles_legacy_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "legacy.db"
            with sqlite3.connect(db_path) as conn:
                conn.execute(
                    """
                    CREATE TABLE documents (
                        source_file TEXT PRIMARY KEY,
                        file_size INTEGER NOT NULL,
                        modified_time INTEGER NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    INSERT INTO documents (source_file, file_size, modified_time)
                    VALUES ('legacy.pdf', 10, 20)
                    """
                )

            states = fetch_document_states(db_path)

        self.assertEqual(states["legacy.pdf"].embedding_model, DEFAULT_EMBED_MODEL)
        self.assertEqual(states["legacy.pdf"].chunk_size, DEFAULT_CHUNK_SIZE)
        self.assertEqual(states["legacy.pdf"].chunk_overlap, DEFAULT_CHUNK_OVERLAP)

    def test_replace_document_chunks_updates_state_and_records_atomically(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "rag.db"
            init_db(db_path)
            state = DocumentState(
                source_file="doc.pdf",
                file_size=100,
                modified_time=200,
                index_version=3,
                embedding_model="test-embed",
                chunk_size=300,
                chunk_overlap=50,
            )
            chunks = [
                ChunkRecord(
                    source_file="doc.pdf",
                    page_start=1,
                    page_end=2,
                    chunk_index=0,
                    content="content",
                    embedding=[0.1, 0.2],
                )
            ]

            replace_document_chunks(state, chunks, db_path)
            states = fetch_document_states(db_path)
            stored_chunks = fetch_all_chunks(db_path)

        self.assertEqual(states["doc.pdf"], state)
        self.assertEqual(len(stored_chunks), 1)
        self.assertEqual(stored_chunks[0].embedding, [0.1, 0.2])


if __name__ == "__main__":
    unittest.main()
