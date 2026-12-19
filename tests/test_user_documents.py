from __future__ import annotations

import asyncio
import hashlib
import io
import sys
import unittest
import uuid
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import rag_core  # noqa: E402
from ragcore import api, qdrant_store  # noqa: E402
from ragcore.document_processing import document_to_pages  # noqa: E402
from ragcore.models import ChunkRecord  # noqa: E402


def temporary_test_path(suffix: str) -> Path:
    directory = PROJECT_ROOT / "data" / ".test-files"
    directory.mkdir(parents=True, exist_ok=True)
    return directory / f"{uuid.uuid4().hex}{suffix}"


class UserDocumentTests(unittest.TestCase):
    def test_user_retrieval_query_does_not_add_nba_aliases(self) -> None:
        question = "Que dice mi contrato sobre el impuesto aplicable?"
        self.assertEqual(rag_core.build_retrieval_query(question, "user"), question)

    def test_generic_prompt_does_not_assume_nba_domain(self) -> None:
        prompt = rag_core.build_answer_prompt(
            "Resume la politica de vacaciones",
            ["[Fuente 1] politica.md\nLa plantilla dispone de 25 dias."],
            document_scope="user",
        )
        self.assertIn("proposito general", prompt)
        self.assertIn("sin asumir que tratan sobre NBA", prompt)
        self.assertNotIn("Eres un experto en reglas NBA", prompt)

    def test_docx_extraction_works_without_word_dependency(self) -> None:
        path = temporary_test_path(".docx")
        try:
            xml = (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<w:document xmlns:w="http://schemas.openxmlformats.org/'
                'wordprocessingml/2006/main"><w:body>'
                '<w:p><w:r><w:t>Project Aurora</w:t></w:r></w:p>'
                '<w:p><w:r><w:t>Launch date: 2030</w:t></w:r></w:p>'
                '</w:body></w:document>'
            ).encode("utf-8")
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("word/document.xml", xml)

            pages = document_to_pages(path)
        finally:
            path.unlink(missing_ok=True)

        self.assertEqual(len(pages), 1)
        self.assertIn("Project Aurora", pages[0])
        self.assertIn("Launch date: 2030", pages[0])

    def test_index_replaces_old_version_only_after_new_upsert(self) -> None:
        events: list[str] = []
        path = temporary_test_path(".md")
        try:
            path.write_text("# Topic\nUseful content", encoding="utf-8")
            with (
                patch.object(api, "qdrant_is_available", return_value=True),
                patch.object(api, "resolve_embedding_model", return_value="embed-v1"),
                patch.object(api, "qdrant_source_version_exists", return_value=False),
                patch.object(api, "text_pages_from_upload", return_value=["Useful content"]),
                patch.object(
                    api,
                    "chunk_pages",
                    return_value=[(0, 1, 1, "Document: topic\nUseful content")],
                ),
                patch.object(api, "embed_texts", return_value=[[0.1, 0.2]]),
                patch.object(
                    api,
                    "qdrant_upsert_chunks",
                    side_effect=lambda *args, **kwargs: events.append("upsert"),
                ),
                patch.object(
                    api,
                    "qdrant_delete_source_versions",
                    side_effect=lambda *args, **kwargs: events.append("cleanup"),
                ),
            ):
                result = api.index_user_document(
                    path,
                    "auto",
                    filename="topic.md",
                    content_sha256="a" * 64,
                )
        finally:
            path.unlink(missing_ok=True)

        self.assertEqual(events, ["upsert", "cleanup"])
        self.assertFalse(result["unchanged"])
        self.assertEqual(result["source_file"], "user/topic.md")

    def test_unchanged_upload_validates_chunk_count_and_skips_embeddings(self) -> None:
        path = temporary_test_path(".txt")
        try:
            path.write_text("same", encoding="utf-8")
            with (
                patch.object(api, "qdrant_is_available", return_value=True),
                patch.object(api, "resolve_embedding_model", return_value="embed-v1"),
                patch.object(api, "qdrant_source_version_exists", return_value=True),
                patch.object(
                    api, "text_pages_from_upload", return_value=["same"]
                ) as extract,
                patch.object(
                    api,
                    "chunk_pages",
                    return_value=[(0, 1, 1, "Document: same\nsame")],
                ),
                patch.object(api, "embed_texts") as embed,
            ):
                result = api.index_user_document(
                    path,
                    "auto",
                    filename="same.txt",
                    content_sha256="b" * 64,
                )
        finally:
            path.unlink(missing_ok=True)

        self.assertTrue(result["unchanged"])
        extract.assert_called_once_with(path)
        embed.assert_not_called()

    def test_stage_upload_streams_and_hashes_content(self) -> None:
        upload = api.UploadFile(filename="notes.txt", file=io.BytesIO(b"hello world"))
        filename, staged, size, digest = asyncio.run(api.stage_upload(upload))
        try:
            self.assertEqual(filename, "notes.txt")
            self.assertEqual(size, 11)
            self.assertEqual(staged.read_bytes(), b"hello world")
            self.assertEqual(digest, api.file_sha256(staged))
        finally:
            staged.unlink(missing_ok=True)

    def test_stage_upload_rejects_size_limit(self) -> None:
        upload = api.UploadFile(filename="large.txt", file=io.BytesIO(b"123456"))
        with patch.object(api, "MAX_UPLOAD_BYTES", 5):
            with self.assertRaisesRegex(api.RagError, "supera el limite"):
                asyncio.run(api.stage_upload(upload))

    def test_batch_upload_reports_partial_success(self) -> None:
        files = [
            api.UploadFile(filename="ok.txt", file=io.BytesIO(b"ok")),
            api.UploadFile(filename="bad.txt", file=io.BytesIO(b"bad")),
        ]
        process = AsyncMock(
            side_effect=[
                {"filename": "ok.txt", "chunks": 1},
                api.RagError("documento no valido"),
            ]
        )
        with patch.object(api, "persist_and_index_upload", process):
            result = asyncio.run(
                api.api_upload_documents_batch(files, "embed-v1")
            )

        self.assertFalse(result["ok"])
        self.assertEqual(result["indexed"], 1)
        self.assertEqual(result["updated"], 1)
        self.assertEqual(result["unchanged"], 0)
        self.assertEqual(result["failed"], 1)
        self.assertEqual(result["errors"][0]["filename"], "bad.txt")

    def test_batch_upload_rejects_duplicate_safe_names(self) -> None:
        files = [
            api.UploadFile(filename="same name.txt", file=io.BytesIO(b"one")),
            api.UploadFile(filename="same_name.txt", file=io.BytesIO(b"two")),
        ]
        with self.assertRaises(api.HTTPException) as raised:
            asyncio.run(api.api_upload_documents_batch(files, "embed-v1"))
        self.assertEqual(raised.exception.status_code, 400)
        self.assertIn("duplicados", raised.exception.detail)

    def test_qdrant_search_returns_vectors_for_real_mmr(self) -> None:
        class FakeModels:
            FieldCondition = staticmethod(lambda **kwargs: kwargs)
            MatchValue = staticmethod(lambda **kwargs: kwargs)
            Filter = staticmethod(lambda **kwargs: kwargs)

        captured: dict = {}

        class FakeClient:
            def query_points(self, **kwargs):
                captured.update(kwargs)
                return SimpleNamespace(
                    points=[
                        SimpleNamespace(
                            payload={
                                "source_file": "user/notes.txt",
                                "page_start": 1,
                                "page_end": 1,
                                "chunk_index": 0,
                                "content": "Useful content",
                            },
                            vector=[0.2, 0.8],
                            score=0.9,
                        )
                    ]
                )

        with (
            patch.object(
                qdrant_store,
                "_require_qdrant",
                return_value=(object, FakeModels, Exception),
            ),
            patch.object(qdrant_store, "qdrant_client", return_value=FakeClient()),
        ):
            results = qdrant_store.qdrant_search_candidates(
                [0.1, 0.9],
                limit=5,
                source_preference="user",
                embedding_model="embed-v1",
            )

        self.assertTrue(captured["with_vectors"])
        self.assertEqual(results[0].embedding, [0.2, 0.8])

    def test_versioned_ids_preserve_legacy_ids_and_separate_replacements(self) -> None:
        legacy = qdrant_store.stable_chunk_id("user/doc.txt", 0, 1, 1)
        legacy_again = qdrant_store.stable_chunk_id("user/doc.txt", 0, 1, 1)
        version_one = qdrant_store.stable_chunk_id(
            "user/doc.txt", 0, 1, 1, document_version="v1"
        )
        version_two = qdrant_store.stable_chunk_id(
            "user/doc.txt", 0, 1, 1, document_version="v2"
        )
        old_digest = hashlib.blake2b(
            b"user/doc.txt|0|1|1", digest_size=8
        ).digest()
        old_expected = int.from_bytes(old_digest, "big") % (2**63 - 1)
        self.assertEqual(legacy, old_expected)
        self.assertEqual(legacy, legacy_again)
        self.assertNotEqual(version_one, version_two)
        self.assertNotEqual(legacy, version_one)

    def test_versioned_replacement_with_in_memory_qdrant(self) -> None:
        from qdrant_client import QdrantClient

        client = QdrantClient(":memory:")
        collection = "test_user_versions"
        first = [
            ChunkRecord("user/manual.md", 1, 1, 0, "old first", [1.0, 0.0]),
            ChunkRecord("user/manual.md", 2, 2, 1, "old second", [0.9, 0.1]),
        ]
        second = [
            ChunkRecord("user/manual.md", 1, 1, 0, "new content", [0.0, 1.0]),
        ]
        with patch.object(qdrant_store, "qdrant_client", return_value=client):
            qdrant_store.qdrant_upsert_chunks(
                first,
                embedding_model="embed-v1",
                index_version=1,
                chunk_size=800,
                chunk_overlap=100,
                collection=collection,
            )
            qdrant_store.qdrant_upsert_chunks(
                second,
                embedding_model="embed-v1",
                index_version=1,
                chunk_size=800,
                chunk_overlap=100,
                collection=collection,
                document_version="v2",
            )
            self.assertTrue(
                qdrant_store.qdrant_source_version_exists(
                    "user/manual.md",
                    "v2",
                    "embed-v1",
                    collection=collection,
                    index_version=1,
                    chunk_size=800,
                    chunk_overlap=100,
                    expected_chunks=1,
                )
            )
            self.assertFalse(
                qdrant_store.qdrant_source_version_exists(
                    "user/manual.md",
                    "v2",
                    "embed-v1",
                    collection=collection,
                    index_version=1,
                    chunk_size=800,
                    chunk_overlap=100,
                    expected_chunks=2,
                )
            )
            qdrant_store.qdrant_delete_source_versions(
                "user/manual.md", "v2", collection=collection
            )
            results = qdrant_store.qdrant_search_candidates(
                [0.0, 1.0],
                limit=5,
                source_preference="user",
                embedding_model="embed-v1",
                collection=collection,
            )

        self.assertEqual([item.content for item in results], ["new content"])
        self.assertEqual(results[0].embedding, [0.0, 1.0])

    def test_user_document_title_and_headings_ignore_nba_keywords(self) -> None:
        from ragcore.document_processing import (
            classify_structural_heading,
            document_title_for_source,
        )

        self.assertEqual(document_title_for_source("user/house_rules.pdf"), "house rules")
        self.assertEqual(document_title_for_source("user/acuerdo_cba_2026.pdf"), "acuerdo cba 2026")
        self.assertIsNone(classify_structural_heading("user/house_rules.pdf", "A. First clause"))
        self.assertEqual(classify_structural_heading("user/manual.md", "# Overview"), "major")

    def test_docx_extraction_preserves_table_rows(self) -> None:
        path = temporary_test_path(".docx")
        try:
            xml = (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<w:document xmlns:w="http://schemas.openxmlformats.org/'
                'wordprocessingml/2006/main"><w:body>'
                '<w:p><w:r><w:t>Resumen</w:t></w:r></w:p>'
                '<w:tbl><w:tr>'
                '<w:tc><w:p><w:r><w:t>Campo</w:t></w:r></w:p></w:tc>'
                '<w:tc><w:p><w:r><w:t>Valor</w:t></w:r></w:p></w:tc>'
                '</w:tr><w:tr>'
                '<w:tc><w:p><w:r><w:t>Presupuesto</w:t></w:r></w:p></w:tc>'
                '<w:tc><w:p><w:r><w:t>12.500 EUR</w:t></w:r></w:p></w:tc>'
                '</w:tr></w:tbl>'
                '</w:body></w:document>'
            ).encode("utf-8")
            with zipfile.ZipFile(path, "w") as archive:
                archive.writestr("word/document.xml", xml)

            pages = document_to_pages(path)
        finally:
            path.unlink(missing_ok=True)

        self.assertEqual(len(pages), 1)
        self.assertIn("Campo | Valor", pages[0])
        self.assertIn("Presupuesto | 12.500 EUR", pages[0])

    def test_spanish_accents_match_in_tokenization_and_compression(self) -> None:
        content = (
            "Introducción general sobre la empresa y sus sedes operativas en Europa. "
            + ("Texto de relleno sin relación con la consulta. " * 12)
            + "La política de gestión permite solicitar días adicionales de conciliación familiar."
        )
        self.assertIn("politica", rag_core.informative_tokens("¿Cuál es la política de gestión?"))
        snippet = rag_core.compress_chunk_for_question(
            "politica de gestion conciliacion",
            content,
            180,
        )
        self.assertIn("política de gestión", snippet)
        self.assertIn("conciliación", snippet)

    def test_expert_profile_for_user_documents_avoids_nba_jargon(self) -> None:
        prompt = rag_core.build_answer_prompt(
            "Explica la cláusula de penalización",
            ["[Fuente 1] contrato.pdf\nPenalización del 5% por retraso."],
            response_profile="expert",
            document_scope="user",
        )
        self.assertNotIn("cap hold", prompt)
        self.assertNotIn("Bird rights", prompt)
        self.assertIn("terminologia exacta de los documentos recuperados", prompt)

    def test_rank_chunks_isolates_user_documents_from_nba_rules_scoring(self) -> None:
        nba_chunk = ChunkRecord(
            "user/contrato.pdf",
            1,
            1,
            0,
            "Cláusula sobre impuesto de lujo y tax level interno sin relación NBA.",
            [0.8, 0.2],
            score=0.70,
        )
        exact_chunk = ChunkRecord(
            "user/contrato.pdf",
            2,
            2,
            1,
            "El plazo máximo de preaviso para cancelación es de 30 días naturales.",
            [0.9, 0.1],
            score=0.85,
        )
        ranked = rag_core.rank_chunks(
            "¿Cuál es el plazo de cancelación?",
            [1.0, 0.0],
            [nba_chunk, exact_chunk],
            top_k=2,
            source_preference="user",
            use_mmr=False,
        )
        self.assertEqual(ranked[0].chunk_index, 1)

    def test_user_chunks_fts_accent_insensitive_search_and_delete(self) -> None:
        from ragcore.sqlite_store import (
            delete_user_document_fts,
            search_user_chunks_fts,
            upsert_user_chunks_fts,
            user_document_fts_exists,
        )

        db_path = temporary_test_path(".db")
        try:
            chunks = [
                ChunkRecord(
                    "user/politica.md",
                    1,
                    1,
                    0,
                    "Document: politica\n\nLa política de conciliación incluye 3 días de teletrabajo.",
                    [],
                ),
                ChunkRecord(
                    "user/cv_marta.txt",
                    1,
                    1,
                    0,
                    "Document: cv marta\n\nCoordinación logística con SKU-4821 y gestión ágil.",
                    [],
                ),
            ]
            upsert_user_chunks_fts("user/politica.md", [chunks[0]], document_version="v1", db_path=db_path)
            upsert_user_chunks_fts("user/cv_marta.txt", [chunks[1]], document_version="v1", db_path=db_path)
            self.assertTrue(user_document_fts_exists("user/politica.md", document_version="v1", db_path=db_path))

            hits = search_user_chunks_fts("politica conciliacion", limit=5, db_path=db_path)
            self.assertEqual([hit.source_file for hit in hits], ["user/politica.md"])

            scoped = search_user_chunks_fts(
                "SKU-4821 gestion",
                limit=5,
                source_file="user/cv_marta.txt",
                db_path=db_path,
            )
            self.assertEqual([hit.source_file for hit in scoped], ["user/cv_marta.txt"])

            deleted = delete_user_document_fts("user/politica.md", db_path=db_path)
            self.assertEqual(deleted, 1)
            self.assertFalse(user_document_fts_exists("user/politica.md", db_path=db_path))
        finally:
            db_path.unlink(missing_ok=True)

    def test_safe_user_source_file_rejects_traversal_and_non_user_docs(self) -> None:
        self.assertEqual(api.safe_user_source_file("user/informe.pdf"), "user/informe.pdf")
        for invalid in ("CBA_removed.pdf", "user/../secret.txt", "user/sub/doc.pdf", "uploads/a.txt"):
            with self.assertRaises(api.RagError):
                api.safe_user_source_file(invalid)

    def test_delete_user_document_endpoint_cleans_qdrant_fts_and_local_copy(self) -> None:
        target = api.UPLOAD_DIR / "tmp_delete_test.txt"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("hola", encoding="utf-8")
        try:
            with (
                patch.object(api, "qdrant_is_available", return_value=True),
                patch.object(api, "qdrant_delete_sources") as mock_qdrant_delete,
                patch.object(api, "delete_user_document_fts", return_value=2) as mock_fts_delete,
            ):
                result = asyncio.run(api.api_delete_user_document("user/tmp_delete_test.txt"))
        finally:
            target.unlink(missing_ok=True)

        self.assertTrue(result["ok"])
        self.assertEqual(result["fts_deleted"], 2)
        self.assertTrue(result["local_deleted"])
        mock_qdrant_delete.assert_called_once()
        mock_fts_delete.assert_called_once_with("user/tmp_delete_test.txt")

    def test_user_document_requested_handles_general_phrases_without_hijacking_cba(self) -> None:
        self.assertTrue(api.user_document_requested("Resume este PDF"))
        self.assertTrue(api.user_document_requested("Según el archivo adjunto, ¿cuál es el plazo?"))
        self.assertFalse(api.user_document_requested("¿Qué dice el documento del CBA sobre el salary cap?"))

    def test_retrieve_context_user_reports_embedding_model_mismatch(self) -> None:
        def fake_count(collection=None, embedding_model=None, source_preference=None, source_file=None):
            return 0 if embedding_model else 3

        with (
            patch.object(rag_core, "resolve_vector_backend", return_value="qdrant"),
            patch.object(rag_core, "qdrant_is_available", return_value=True),
            patch.object(rag_core, "resolve_embedding_model", return_value="nomic-embed-text"),
            patch.object(rag_core, "qdrant_count", side_effect=fake_count),
            patch.object(
                rag_core,
                "qdrant_source_stats",
                return_value=[
                    {
                        "source_file": "user/doc.pdf",
                        "source_kind": "user",
                        "embedding_model": "google:gemini-embedding-001",
                    }
                ],
            ),
        ):
            with self.assertRaisesRegex(rag_core.RagError, "google:gemini-embedding-001"):
                rag_core.retrieve_context("Resume el documento", source="user")


if __name__ == "__main__":
    unittest.main()
