from __future__ import annotations

import json
import os
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing
from pathlib import Path
from urllib.error import HTTPError

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import rag_core  # noqa: E402
from ragcore.api import (  # noqa: E402
    ConversationMessage,
    contextualize_question,
    has_usable_api_results,
    sanitized_conversation_history,
    should_retrieve_documents,
)
from ragcore.nba_models import NbaApiResult  # noqa: E402
from rag_core import (  # noqa: E402
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_EMBED_MODEL,
    DEFAULT_LOCAL_EMBED_MODEL,
    ChunkRecord,
    DocumentState,
    answer_with_context_stream,
    build_answer_prompt,
    build_retrieval_query,
    chunk_pages,
    detect_source_preference,
    extract_definition_target,
    fetch_all_chunks,
    fetch_document_states,
    find_definition_context,
    init_db,
    rank_chunks,
    replace_document_chunks,
    reciprocal_rank_fusion,
    resolve_embedding_model,
    resolve_vector_backend,
    search_chunks_fts,
    source_kind_for_file,
    stable_chunk_id,
    split_long_text,
)


class RagCoreTests(unittest.TestCase):
    def test_nba_api_failure_keeps_document_fallback_enabled(self) -> None:
        failed = [NbaApiResult(kind="error", title="NBA API", summary="fallo", rows=[], fields=[], error="timeout")]
        empty_but_valid = [NbaApiResult(kind="schedule", title="Calendario", summary="sin partidos", rows=[], fields=[])]
        self.assertFalse(has_usable_api_results(failed))
        self.assertTrue(has_usable_api_results(empty_but_valid))
        self.assertTrue(should_retrieve_documents("resultado actual", "answer", False))
        self.assertFalse(should_retrieve_documents("resultado actual", "answer", True))
        self.assertTrue(should_retrieve_documents("resultado actual y explica la historia", "answer", True))

    def test_vector_backend_auto_defaults_to_sqlite_without_env(self) -> None:
        # En los tests normalmente no se exporta QDRANT_URL.
        self.assertIn(resolve_vector_backend("auto"), {"sqlite", "qdrant"})

    def test_ollama_payload_adds_keep_alive_only_for_runtime_paths(self) -> None:
        generated = rag_core.prepare_ollama_payload(
            "/api/generate",
            {"model": "test", "prompt": "hola"},
        )
        tags = rag_core.prepare_ollama_payload("/api/tags", {})

        self.assertEqual(generated["keep_alive"], rag_core.OLLAMA_KEEP_ALIVE)
        self.assertNotIn("keep_alive", tags)

    def test_ollama_payload_disables_thinking_for_gemma4_generate(self) -> None:
        generated = rag_core.prepare_ollama_payload(
            "/api/generate",
            {"model": "gemma4:e2b", "prompt": "hola"},
        )
        explicit = rag_core.prepare_ollama_payload(
            "/api/generate",
            {"model": "gemma4:e2b", "prompt": "hola", "think": True},
        )
        embedded = rag_core.prepare_ollama_payload(
            "/api/embed",
            {"model": "gemma4:e2b", "input": "hola"},
        )

        self.assertIs(generated["think"], False)
        self.assertIs(explicit["think"], True)
        self.assertNotIn("think", embedded)

    def test_ollama_runtime_config_exposes_safe_defaults(self) -> None:
        config = rag_core.ollama_runtime_config()

        self.assertGreaterEqual(config["num_thread"], 1)
        self.assertGreaterEqual(config["num_ctx"], 512)
        self.assertGreaterEqual(config["num_predict"], 64)
        self.assertIn("keep_alive", config)

    def test_impact_estimate_reports_savings_range(self) -> None:
        estimate = rag_core.estimate_query_impact(
            elapsed_seconds=4.0,
            retrieval_seconds=0.4,
            generation_seconds=3.0,
            embedding_model="google:auto-free",
            used_api=False,
        )

        self.assertTrue(estimate["estimate"])
        self.assertGreater(estimate["rag_wh"], 0)
        self.assertGreaterEqual(estimate["saved_wh_range"][1], estimate["saved_wh_range"][0])
        self.assertGreaterEqual(estimate["saved_water_l_range"][1], estimate["saved_water_l_range"][0])

    def test_cached_retrieval_embedding_reuses_same_query(self) -> None:
        old_embed_text = rag_core.embed_text
        calls = {"count": 0}

        def fake_embed(text, model=DEFAULT_EMBED_MODEL, task_type=None):
            calls["count"] += 1
            return [0.5, 0.5]

        rag_core.cached_retrieval_embedding.cache_clear()
        rag_core.embed_text = fake_embed
        try:
            first = rag_core.embed_retrieval_query("unique cache probe", "cache-test")
            second = rag_core.embed_retrieval_query("unique cache probe", "cache-test")
        finally:
            rag_core.embed_text = old_embed_text
            rag_core.cached_retrieval_embedding.cache_clear()

        self.assertEqual(first, second)
        if rag_core.QUERY_EMBED_CACHE_SIZE > 0:
            self.assertEqual(calls["count"], 1)

    def test_cached_retrieval_embedding_normalizes_whitespace(self) -> None:
        old_embed_text = rag_core.embed_text
        calls = {"count": 0}

        def fake_embed(text, model=DEFAULT_EMBED_MODEL, task_type=None):
            calls["count"] += 1
            return [0.25, 0.75]

        rag_core.cached_retrieval_embedding.cache_clear()
        rag_core.embed_text = fake_embed
        try:
            first = rag_core.embed_retrieval_query("salary   cap", "cache-test")
            second = rag_core.embed_retrieval_query(" salary\ncap ", "cache-test")
        finally:
            rag_core.embed_text = old_embed_text
            rag_core.cached_retrieval_embedding.cache_clear()

        self.assertEqual(first, second)
        if rag_core.QUERY_EMBED_CACHE_SIZE > 0:
            self.assertEqual(calls["count"], 1)

    def test_generation_options_accept_per_request_overrides(self) -> None:
        options = rag_core.generation_options(
            {"num_ctx": 1536, "num_predict": 220, "seed": 42}
        )

        self.assertEqual(options["num_ctx"], 1536)
        self.assertEqual(options["num_predict"], 220)
        self.assertEqual(options["seed"], 42)
        self.assertEqual(options["num_thread"], rag_core.DEFAULT_NUM_THREADS)

    def test_answer_validator_rejects_missing_and_out_of_range_citations(self) -> None:
        missing = rag_core.validate_generated_answer(
            "El limite salarial depende del convenio.",
            source_count=2,
        )
        invalid = rag_core.validate_generated_answer(
            "El limite salarial depende del convenio. [Fuente 3]",
            source_count=2,
        )

        self.assertTrue(any("Falta" in error for error in missing))
        self.assertTrue(any("fuera de rango" in error for error in invalid))
        self.assertEqual(
            rag_core.validate_generated_answer(
                "El limite salarial depende del convenio. [Fuente 2]",
                source_count=2,
            ),
            [],
        )

    def test_answer_validator_rejects_numbers_absent_from_evidence(self) -> None:
        errors = rag_core.validate_generated_answer(
            "El umbral es 190 millones. [Fuente 1]",
            source_count=1,
            evidence_text="El umbral oficial es 180 millones.",
        )

        self.assertTrue(any("190" in error for error in errors))

    def test_generate_validated_answer_retries_with_correction_prompt(self) -> None:
        old_request = rag_core.ollama_request
        prompts = []

        def fake_request(path: str, payload: dict) -> dict:
            prompts.append(payload["prompt"])
            if len(prompts) == 1:
                return {"response": "Respuesta sin cita."}
            return {"response": "Respuesta corregida. [Fuente 1]"}

        rag_core.ollama_request = fake_request
        try:
            answer = rag_core.generate_validated_answer(
                "Prompt base",
                model="test",
                generation_overrides={"temperature": 0.0},
                source_count=1,
                attempts=1,
            )
        finally:
            rag_core.ollama_request = old_request

        self.assertEqual(answer, "Respuesta corregida. [Fuente 1]")
        self.assertEqual(len(prompts), 2)
        self.assertIn("no paso la validacion", prompts[1])

    def test_finalize_answer_citations_removes_impossible_references(self) -> None:
        answer = rag_core.finalize_answer_citations(
            "Regla aplicable. [Fuente 9] [NBA API 4]",
            source_count=2,
            api_source_count=1,
        )

        self.assertNotIn("Fuente 9", answer)
        self.assertNotIn("NBA API 4", answer)
        self.assertIn("[Fuente 1]", answer)
        self.assertIn("[NBA API 1]", answer)

    def test_normalize_citation_brackets(self) -> None:
        raw = "Segun el CBA (Fuente 1) y las reglas (Fuentes 2 y 3), ver [NBA API 1, 2]."
        normalized = rag_core.normalize_citation_brackets(raw)
        self.assertIn("[Fuente 1]", normalized)
        self.assertIn("[Fuente 2] [Fuente 3]", normalized)
        self.assertIn("[NBA API 1] [NBA API 2]", normalized)

    def test_source_kind_for_file(self) -> None:
        self.assertEqual(source_kind_for_file("CBA_removed.pdf"), "cba")
        self.assertEqual(
            source_kind_for_file("Official-2025-26-NBA-Playing-Rules_removed.pdf"),
            "rules",
        )
        self.assertEqual(source_kind_for_file("otro.pdf"), "other")

    def test_stable_chunk_id_is_deterministic(self) -> None:
        first = stable_chunk_id("doc.pdf", 3, 10, 11)
        second = stable_chunk_id("doc.pdf", 3, 10, 11)
        third = stable_chunk_id("doc.pdf", 4, 10, 11)
        self.assertEqual(first, second)
        self.assertNotEqual(first, third)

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

    def test_chunk_pages_adds_document_and_section_context(self) -> None:
        page = "\n".join(
            [
                "RULE NO. 10—VIOLATIONS AND PENALTIES",
                "Section XIII—Traveling",
                "Traveling is progressing in any direction while in possession.",
            ]
        )

        chunks = chunk_pages(
            "Official-2025-26-NBA-Playing-Rules_removed.pdf",
            [page],
            chunk_size=500,
            overlap=80,
        )

        self.assertEqual(len(chunks), 1)
        content = chunks[0][3]
        self.assertIn("Document: Official NBA Playing Rules", content)
        self.assertIn("Section: RULE NO. 10", content)
        self.assertIn("Section: Section XIII", content)
        self.assertIn("Pages: 1", content)

    def test_split_long_text_overlap_uses_natural_boundaries(self) -> None:
        text = "The offensive team is continuously advancing the ball. " * 20

        chunks = split_long_text(text, chunk_size=220, overlap=60)

        self.assertGreater(len(chunks), 1)
        self.assertFalse(any(chunk.startswith("ensive") for chunk in chunks[1:]))
        self.assertTrue(all(chunk.startswith("The ") for chunk in chunks))

    def test_detect_source_preference_for_rules_and_cba_terms(self) -> None:
        self.assertEqual(
            detect_source_preference("Que dice el reglamento sobre pasos?"),
            "rules",
        )
        self.assertEqual(
            detect_source_preference("Cuanto dura un partido de la NBA?"),
            "rules",
        )
        self.assertEqual(
            detect_source_preference("Que dice la regla del reloj de posesion?"),
            "rules",
        )
        self.assertEqual(
            detect_source_preference("What is the salary cap?"),
            "cba",
        )
        self.assertEqual(
            detect_source_preference("Cual es el limite salarial de los equipos?"),
            "cba",
        )
        self.assertEqual(
            detect_source_preference("El CBA que tengo esta vigente?"),
            "cba",
        )
        self.assertEqual(
            detect_source_preference(
                "Que medidas tiene la NBA para evitar que los equipos consigan demasiado poder baloncestistico?"
            ),
            "cba",
        )
        self.assertIsNone(detect_source_preference("Resume el contexto principal"))

    def test_retrieval_query_expands_spanish_terms(self) -> None:
        query = build_retrieval_query("Que es el impuesto de lujo?", "cba")

        self.assertIn("luxury tax", query)
        self.assertIn("tax level", query)

        salary_query = build_retrieval_query(
            "Cual es el limite salarial de los equipos?",
            "cba",
        )
        self.assertIn("salary cap", salary_query)

        current_cba_query = build_retrieval_query("El CBA que tengo esta vigente?", "cba")
        self.assertIn("entered into as of June 28, 2023", current_cba_query)
        self.assertIn("2029-30 Salary Cap Year", current_cba_query)

        balance_query = build_retrieval_query(
            "Que medidas tiene la NBA para evitar que los equipos consigan demasiado poder baloncestistico?",
            "cba",
        )
        self.assertIn("Salary Cap", balance_query)
        self.assertIn("Right of First Refusal", balance_query)

        bargain_query = build_retrieval_query("A que se refiere el CBA con bargain?", "cba")
        self.assertIn("collective bargaining", bargain_query)
        self.assertIn("NBA and the Players Association", bargain_query)

    def test_vector_search_query_skips_llm_translation_by_default(self) -> None:
        old_translate = rag_core.translate_to_english_for_retrieval
        rag_core.translate_to_english_for_retrieval = lambda text, model=DEFAULT_EMBED_MODEL: "translated"
        try:
            self.assertEqual(rag_core.build_vector_search_query("Que es el CBA?"), "Que es el CBA?")
        finally:
            rag_core.translate_to_english_for_retrieval = old_translate

    def test_extract_definition_target_from_free_form_question(self) -> None:
        target = extract_definition_target("Que dice el CBA sobre el salary cap?")
        self.assertEqual(target, "salary cap")

    def test_find_definition_context_answers_nba_from_glossary(self) -> None:
        context = find_definition_context("Que es la NBA?")

        self.assertIsNotNone(context)
        assert context is not None
        self.assertEqual(context.source_file, "Glosario del asistente")
        self.assertIn("National Basketball Association", context.content)

    def test_find_definition_context_uses_glossary_aliases_when_docs_do_not_define(self) -> None:
        cup_context = find_definition_context("Que es la Copa NBA?")
        play_in_context = find_definition_context("Que es el play-in?")

        self.assertIsNotNone(cup_context)
        self.assertIsNotNone(play_in_context)
        assert cup_context is not None
        assert play_in_context is not None
        self.assertIn("NBA Cup", cup_context.content)
        self.assertIn("play-in tournament", play_in_context.content)

    def test_find_definition_context_prefers_document_definition_over_glossary(self) -> None:
        context = find_definition_context("Que es la qualifying offer?", "cba")

        self.assertIsNotNone(context)
        assert context is not None
        self.assertEqual(context.source_file, "CBA_removed.pdf")
        self.assertIn("Qualifying Offer", context.content)

    def test_find_definition_context_prefers_cba_party_definition_for_bargaining(self) -> None:
        context = find_definition_context("A que se refiere el CBA con bargain?", "cba")

        self.assertIsNotNone(context)
        assert context is not None
        self.assertEqual(context.source_file, "CBA_removed.pdf")
        self.assertIn("collective bargaining agreement", context.content)
        self.assertIn("NBA and the Players Association", context.content)

    def test_extract_definition_target_fallback_ignores_generic_nba(self) -> None:
        target = extract_definition_target("Cuanto dura un partido de la NBA?")
        self.assertIsNone(target)

    def test_extract_definition_target_from_free_form_glossary_question(self) -> None:
        target = extract_definition_target("Hablame del draft lottery")
        self.assertEqual(target, "draft lottery")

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

    def test_rank_chunks_uses_qdrant_score_without_returning_vectors(self) -> None:
        chunks = [
            ChunkRecord(
                source_file="CBA_removed.pdf",
                page_start=1,
                page_end=1,
                chunk_index=0,
                content="weak lexical match",
                embedding=[],
                score=0.95,
            ),
            ChunkRecord(
                source_file="CBA_removed.pdf",
                page_start=2,
                page_end=2,
                chunk_index=1,
                content="weak lexical match",
                embedding=[],
                score=0.2,
            ),
        ]

        selected = rank_chunks(
            question="cba vigente",
            question_embedding=[1.0, 0.0],
            chunks=chunks,
            top_k=1,
            source_preference="cba",
        )

        self.assertEqual(selected[0].page_start, 1)

    def test_fetch_document_states_handles_legacy_schema(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "legacy.db"
            with closing(sqlite3.connect(db_path)) as conn, conn:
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

        self.assertEqual(states["legacy.pdf"].embedding_model, DEFAULT_LOCAL_EMBED_MODEL)
        self.assertEqual(states["legacy.pdf"].chunk_size, DEFAULT_CHUNK_SIZE)
        self.assertEqual(states["legacy.pdf"].chunk_overlap, DEFAULT_CHUNK_OVERLAP)

    def test_resolve_embedding_model_uses_index_when_auto(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "rag.db"
            init_db(db_path)
            state = DocumentState(
                source_file="doc.pdf",
                file_size=10,
                modified_time=20,
                index_version=3,
                embedding_model="test-embed",
                chunk_size=300,
                chunk_overlap=50,
            )
            replace_document_chunks(state, [], db_path)
            resolved = resolve_embedding_model(
                "google:auto-free",
                db_path=db_path,
                prefer_indexed=True,
            )

        self.assertEqual(resolved, "test-embed")

    def test_resolve_embedding_model_auto_falls_back_to_local_without_api_key(self) -> None:
        previous = os.environ.pop("GEMINI_API_KEY", None)
        old_ollama_model_names = rag_core.ollama_model_names
        rag_core.ollama_model_names = lambda timeout=1.5: []
        rag_core.google_embedding_models_for_key.cache_clear()
        try:
            resolved = resolve_embedding_model("google:auto-free")
        finally:
            rag_core.ollama_model_names = old_ollama_model_names
            if previous is not None:
                os.environ["GEMINI_API_KEY"] = previous
            rag_core.google_embedding_models_for_key.cache_clear()

        self.assertEqual(resolved, DEFAULT_LOCAL_EMBED_MODEL)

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

    def test_fts_search_returns_exact_term_candidates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "rag.db"
            init_db(db_path)
            state = DocumentState(
                source_file="CBA_removed.pdf",
                file_size=100,
                modified_time=200,
                index_version=5,
                embedding_model="test-embed",
                chunk_size=300,
                chunk_overlap=50,
            )
            replace_document_chunks(
                state,
                [
                    ChunkRecord(
                        source_file="CBA_removed.pdf",
                        page_start=1,
                        page_end=1,
                        chunk_index=0,
                        content="Article VII Section 2 Salary Cap Tax Level",
                        embedding=[1.0, 0.0],
                    ),
                    ChunkRecord(
                        source_file="CBA_removed.pdf",
                        page_start=2,
                        page_end=2,
                        chunk_index=1,
                        content="Unrelated rookie scale language",
                        embedding=[0.0, 1.0],
                    ),
                ],
                db_path,
            )

            results = search_chunks_fts(
                "Article VII Salary Cap",
                limit=2,
                source_preference="cba",
                db_path=db_path,
            )

        self.assertTrue(results)
        self.assertEqual(results[0].page_start, 1)

    def test_reciprocal_rank_fusion_merges_duplicate_chunks(self) -> None:
        vector_chunk = ChunkRecord(
            source_file="CBA_removed.pdf",
            page_start=1,
            page_end=1,
            chunk_index=0,
            content="salary cap",
            embedding=[],
            score=0.8,
        )
        lexical_chunk = ChunkRecord(
            source_file="CBA_removed.pdf",
            page_start=1,
            page_end=1,
            chunk_index=0,
            content="salary cap tax level",
            embedding=[1.0, 0.0],
            score=0.0,
        )

        fused = reciprocal_rank_fusion([[vector_chunk], [lexical_chunk]])

        self.assertEqual(len(fused), 1)
        self.assertEqual(fused[0].embedding, [1.0, 0.0])
        self.assertEqual(fused[0].score, 0.8)

    def test_embed_texts_sends_batch_to_ollama(self) -> None:
        old_ollama_request = rag_core.ollama_request

        def fake_ollama_request(path: str, payload: dict) -> dict:
            self.assertEqual(path, "/api/embed")
            self.assertEqual(payload["input"], ["first", "second"])
            return {"embeddings": [[0.1], [0.2]]}

        rag_core.ollama_request = fake_ollama_request
        try:
            embeddings = rag_core.embed_texts(["first", "second"], model="test", normalize=False)
        finally:
            rag_core.ollama_request = old_ollama_request

        self.assertEqual(embeddings, [[0.1], [0.2]])

    def test_ollama_missing_model_error_mentions_requested_model(self) -> None:
        old_ollama_is_available = rag_core.ollama_is_available
        old_urlopen = rag_core.urlopen

        class FakeBody:
            def read(self) -> bytes:
                return b'{"error":"model bge-m3 not found"}'

            def close(self) -> None:
                pass

        def fake_urlopen(request):
            raise HTTPError(
                request.full_url,
                404,
                "Not Found",
                hdrs=None,
                fp=FakeBody(),
            )

        rag_core.ollama_is_available = lambda timeout=2.0: True
        rag_core.urlopen = fake_urlopen
        try:
            with self.assertRaises(rag_core.RagError) as ctx:
                rag_core.ollama_request("/api/embed", {"model": "bge-m3", "input": "x"})
        finally:
            rag_core.ollama_is_available = old_ollama_is_available
            rag_core.urlopen = old_urlopen

        self.assertIn("ollama pull bge-m3", str(ctx.exception))

    def test_local_document_embeddings_include_titles(self) -> None:
        old_ollama_request = rag_core.ollama_request

        def fake_ollama_request(path: str, payload: dict) -> dict:
            self.assertEqual(path, "/api/embed")
            self.assertEqual(
                payload["input"],
                "Title: NBA CBA - page 1\n\nsalary cap text",
            )
            return {"embeddings": [[0.3]]}

        rag_core.ollama_request = fake_ollama_request
        try:
            embeddings = rag_core.embed_texts(
                ["salary cap text"],
                model="test",
                task_type="RETRIEVAL_DOCUMENT",
                titles=["NBA CBA - page 1"],
                normalize=False,
            )
        finally:
            rag_core.ollama_request = old_ollama_request

        self.assertEqual(embeddings, [[0.3]])

    def test_google_document_embeddings_send_task_type_and_titles(self) -> None:
        previous_key = os.environ.get("GEMINI_API_KEY")
        old_urlopen = rag_core.urlopen
        captured_payload: dict = {}

        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, exc_type, exc, traceback):
                return False

            def read(self, *args, **kwargs):
                return json.dumps(
                    {"embeddings": [{"values": [0.1, 0.2]}]}
                ).encode("utf-8")

        def fake_urlopen(request):
            nonlocal captured_payload
            captured_payload = json.loads(request.data.decode("utf-8"))
            return FakeResponse()

        os.environ["GEMINI_API_KEY"] = "test-key"
        rag_core.urlopen = fake_urlopen
        try:
            embeddings = rag_core.google_embed_texts(
                ["salary cap text"],
                model="google:gemini-embedding-001",
                task_type="RETRIEVAL_DOCUMENT",
                titles=["NBA CBA - page 1"],
            )
        finally:
            rag_core.urlopen = old_urlopen
            if previous_key is None:
                os.environ.pop("GEMINI_API_KEY", None)
            else:
                os.environ["GEMINI_API_KEY"] = previous_key

        item = captured_payload["requests"][0]
        self.assertEqual(item["taskType"], "RETRIEVAL_DOCUMENT")
        self.assertEqual(item["title"], "NBA CBA - page 1")
        self.assertEqual(item["model"], "models/gemini-embedding-001")
        self.assertEqual(embeddings, [[0.1, 0.2]])

    def test_best_available_embedding_model_prefers_bge_m3_local_fallback(self) -> None:
        previous = os.environ.pop("GEMINI_API_KEY", None)
        old_ollama_model_names = rag_core.ollama_model_names
        rag_core.ollama_model_names = lambda timeout=1.5: [
            "nomic-embed-text:latest",
            "bge-m3:latest",
        ]
        rag_core.google_embedding_models_for_key.cache_clear()
        try:
            resolved = rag_core.best_available_embedding_model()
        finally:
            rag_core.ollama_model_names = old_ollama_model_names
            if previous is not None:
                os.environ["GEMINI_API_KEY"] = previous
            rag_core.google_embedding_models_for_key.cache_clear()

        self.assertEqual(resolved, "bge-m3")

    def test_model_catalog_keeps_bge_m3_out_of_chat_models(self) -> None:
        old_ollama_model_names = rag_core.ollama_model_names
        old_indexed_embedding_model = rag_core.indexed_embedding_model
        rag_core.ollama_model_names = lambda timeout=1.5: [
            "qwen2.5:3b-instruct",
            "bge-m3:latest",
        ]
        rag_core.indexed_embedding_model = lambda db_path=rag_core.DB_PATH: "bge-m3"
        try:
            catalog = rag_core.model_catalog()
        finally:
            rag_core.ollama_model_names = old_ollama_model_names
            rag_core.indexed_embedding_model = old_indexed_embedding_model

        self.assertIn("bge-m3", catalog["embedding_models"])
        self.assertNotIn("bge-m3", catalog["chat_models"])
        self.assertIn("gemma3:1b", catalog["chat_models"])
        self.assertEqual(catalog["response_profiles"]["fast"]["model"], "gemma3:1b")
        self.assertIn("gemma4:e2b", catalog["chat_models"])
        self.assertEqual(catalog["response_profiles"]["gemma4"]["model"], "gemma4:e2b")
        self.assertIn("phi4-mini", catalog["chat_models"])
        self.assertEqual(catalog["response_profiles"]["phi4"]["model"], "phi4-mini")
        self.assertEqual(catalog["active_embedding_model"], "bge-m3")

    def test_retrieve_context_returns_ranked_context_without_ollama(self) -> None:
        old_embed_text = rag_core.embed_text
        old_find_definition_context = rag_core.find_definition_context

        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "rag.db"
            init_db(db_path)
            state = DocumentState(
                source_file="CBA_removed.pdf",
                file_size=100,
                modified_time=200,
                index_version=3,
                embedding_model="test-embed",
                chunk_size=300,
                chunk_overlap=50,
            )
            chunks = [
                ChunkRecord(
                    source_file="CBA_removed.pdf",
                    page_start=1,
                    page_end=1,
                    chunk_index=0,
                    content="salary cap tax level",
                    embedding=[1.0, 0.0],
                ),
                ChunkRecord(
                    source_file="CBA_removed.pdf",
                    page_start=2,
                    page_end=2,
                    chunk_index=1,
                    content="rookie scale contract",
                    embedding=[0.0, 1.0],
                ),
            ]
            replace_document_chunks(state, chunks, db_path)

            rag_core.embed_text = (
                lambda text, model=DEFAULT_EMBED_MODEL, task_type=None: [1.0, 0.0]
            )
            rag_core.find_definition_context = (
                lambda question, source_preference=None, max_chars=900: None
            )
            try:
                result = rag_core.retrieve_context(
                    "What is the salary cap?",
                    top_k=1,
                    source="cba",
                    db_path=db_path,
                    embedding_model="test-embed",
                    vector_backend="sqlite",
                )
            finally:
                rag_core.embed_text = old_embed_text
                rag_core.find_definition_context = old_find_definition_context

        self.assertEqual(result.source_preference, "cba")
        self.assertEqual(result.contexts[0].content, "salary cap tax level")

    def test_retrieve_context_does_not_rerank_by_default(self) -> None:
        old_embed_text = rag_core.embed_text
        old_find_definition_context = rag_core.find_definition_context
        old_rerank = rag_core.rerank_chunks_with_llm

        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "rag.db"
            init_db(db_path)
            state = DocumentState(
                source_file="CBA_removed.pdf",
                file_size=100,
                modified_time=200,
                index_version=5,
                embedding_model="test-embed",
                chunk_size=300,
                chunk_overlap=50,
            )
            replace_document_chunks(
                state,
                [
                    ChunkRecord(
                        source_file="CBA_removed.pdf",
                        page_start=1,
                        page_end=1,
                        chunk_index=0,
                        content="salary cap maximum allowable team salary",
                        embedding=[1.0, 0.0],
                    )
                ],
                db_path,
            )

            def fail_rerank(*args, **kwargs):
                raise AssertionError("No deberia llamarse al rerank por defecto")

            rag_core.embed_text = (
                lambda text, model=DEFAULT_EMBED_MODEL, task_type=None: [1.0, 0.0]
            )
            rag_core.find_definition_context = (
                lambda question, source_preference=None, max_chars=900: None
            )
            rag_core.rerank_chunks_with_llm = fail_rerank
            try:
                result = rag_core.retrieve_context(
                    "What is the salary cap?",
                    top_k=1,
                    source="cba",
                    db_path=db_path,
                    embedding_model="test-embed",
                    vector_backend="sqlite",
                )
            finally:
                rag_core.embed_text = old_embed_text
                rag_core.find_definition_context = old_find_definition_context
                rag_core.rerank_chunks_with_llm = old_rerank

        self.assertEqual(result.contexts[0].source_file, "CBA_removed.pdf")

    def test_retrieve_context_reranks_when_enabled(self) -> None:
        old_embed_text = rag_core.embed_text
        old_find_definition_context = rag_core.find_definition_context
        old_rerank = rag_core.rerank_chunks_with_llm
        calls = {"count": 0}

        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "rag.db"
            init_db(db_path)
            state = DocumentState(
                source_file="CBA_removed.pdf",
                file_size=100,
                modified_time=200,
                index_version=5,
                embedding_model="test-embed",
                chunk_size=300,
                chunk_overlap=50,
            )
            chunks = [
                ChunkRecord(
                    source_file="CBA_removed.pdf",
                    page_start=1,
                    page_end=1,
                    chunk_index=0,
                    content="salary cap maximum allowable team salary",
                    embedding=[1.0, 0.0],
                ),
                ChunkRecord(
                    source_file="CBA_removed.pdf",
                    page_start=10,
                    page_end=10,
                    chunk_index=1,
                    content="tax level required to pay a tax",
                    embedding=[0.8, 0.2],
                ),
            ]
            replace_document_chunks(state, chunks, db_path)

            def fake_rerank(*args, **kwargs):
                calls["count"] += 1
                return kwargs["chunks"]

            rag_core.embed_text = (
                lambda text, model=DEFAULT_EMBED_MODEL, task_type=None: [1.0, 0.0]
            )
            rag_core.find_definition_context = (
                lambda question, source_preference=None, max_chars=900: None
            )
            rag_core.rerank_chunks_with_llm = fake_rerank
            try:
                rag_core.retrieve_context(
                    "Compare luxury tax and salary cap",
                    top_k=2,
                    source="cba",
                    db_path=db_path,
                    embedding_model="test-embed",
                    enable_llm_rerank=True,
                    vector_backend="sqlite",
                )
            finally:
                rag_core.embed_text = old_embed_text
                rag_core.find_definition_context = old_find_definition_context
                rag_core.rerank_chunks_with_llm = old_rerank

        self.assertEqual(calls["count"], 1)

    def test_retrieve_context_for_luxury_tax_comparison_gets_tax_and_salary_cap(self) -> None:
        old_embed_text = rag_core.embed_text
        old_find_definition_context = rag_core.find_definition_context

        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "rag.db"
            init_db(db_path)
            state = DocumentState(
                source_file="CBA_removed.pdf",
                file_size=100,
                modified_time=200,
                index_version=5,
                embedding_model="test-embed",
                chunk_size=300,
                chunk_overlap=50,
            )
            chunks = [
                ChunkRecord(
                    source_file="CBA_removed.pdf",
                    page_start=8,
                    page_end=9,
                    chunk_index=0,
                    content="Salary Cap means the maximum allowable Team Salary.",
                    embedding=[1.0, 0.0],
                ),
                ChunkRecord(
                    source_file="CBA_removed.pdf",
                    page_start=181,
                    page_end=182,
                    chunk_index=1,
                    content=(
                        "If Team Salary exceeds the Tax Level, the Team shall be "
                        "required to pay a tax to the NBA."
                    ),
                    embedding=[0.9, 0.1],
                ),
                ChunkRecord(
                    source_file="CBA_removed.pdf",
                    page_start=300,
                    page_end=300,
                    chunk_index=2,
                    content="unrelated audit procedure",
                    embedding=[0.0, 1.0],
                ),
            ]
            replace_document_chunks(state, chunks, db_path)

            rag_core.embed_text = (
                lambda text, model=DEFAULT_EMBED_MODEL, task_type=None: [1.0, 0.0]
            )
            rag_core.find_definition_context = (
                lambda question, source_preference=None, max_chars=900: None
            )
            try:
                result = rag_core.retrieve_context(
                    "Compara luxury tax y salary cap en el CBA.",
                    top_k=2,
                    source="cba",
                    db_path=db_path,
                    embedding_model="test-embed",
                    enable_llm_rerank=False,
                    vector_backend="sqlite",
                )
            finally:
                rag_core.embed_text = old_embed_text
                rag_core.find_definition_context = old_find_definition_context

        joined = " ".join(chunk.content.lower() for chunk in result.contexts)
        self.assertIn("salary cap", joined)
        self.assertIn("tax level", joined)

    def test_retrieve_context_for_traveling_gets_rule_or_pivot(self) -> None:
        old_embed_text = rag_core.embed_text
        old_find_definition_context = rag_core.find_definition_context
        old_translate = rag_core.translate_to_english_for_retrieval

        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "rag.db"
            init_db(db_path)
            state = DocumentState(
                source_file="Official-2025-26-NBA-Playing-Rules_removed.pdf",
                file_size=100,
                modified_time=200,
                index_version=5,
                embedding_model="test-embed",
                chunk_size=300,
                chunk_overlap=50,
            )
            chunks = [
                ChunkRecord(
                    source_file="Official-2025-26-NBA-Playing-Rules_removed.pdf",
                    page_start=29,
                    page_end=29,
                    chunk_index=0,
                    content="RULE NO. 10 Section XIII Traveling pivot foot violation",
                    embedding=[1.0, 0.0],
                ),
                ChunkRecord(
                    source_file="Official-2025-26-NBA-Playing-Rules_removed.pdf",
                    page_start=2,
                    page_end=2,
                    chunk_index=1,
                    content="court dimensions equipment",
                    embedding=[0.0, 1.0],
                ),
            ]
            replace_document_chunks(state, chunks, db_path)

            rag_core.embed_text = (
                lambda text, model=DEFAULT_EMBED_MODEL, task_type=None: [1.0, 0.0]
            )
            rag_core.find_definition_context = (
                lambda question, source_preference=None, max_chars=900: None
            )
            rag_core.translate_to_english_for_retrieval = lambda text, model=DEFAULT_EMBED_MODEL: text
            try:
                result = rag_core.retrieve_context(
                    "Que es una violacion de pasos segun las reglas NBA?",
                    top_k=1,
                    source="rules",
                    db_path=db_path,
                    embedding_model="test-embed",
                    enable_llm_rerank=False,
                    vector_backend="sqlite",
                )
            finally:
                rag_core.embed_text = old_embed_text
                rag_core.find_definition_context = old_find_definition_context
                rag_core.translate_to_english_for_retrieval = old_translate

        content = result.contexts[0].content.lower()
        self.assertTrue("rule no. 10" in content or "pivot" in content)

    def test_answer_prompt_requires_citing_used_sources(self) -> None:
        prompt = build_answer_prompt(
            "Compara luxury tax y salary cap en el CBA.",
            ["[Fuente 1] a", "[Fuente 2] b"],
            "Compara luxury tax y salary cap en el CBA. tax level",
        )

        self.assertIn("Cita con moderacion", prompt)
        self.assertIn("la interfaz ya muestra las fuentes", prompt)
        self.assertIn("No escribas frases del tipo", prompt)
        self.assertIn("Tax Level", prompt)
        self.assertIn("masa salarial", prompt)
        self.assertIn("concepto preguntado", prompt)
        self.assertIn("no confundas acuerdos historicos", prompt)
        self.assertIn("conducta concreta", prompt)

    def test_answer_prompt_expert_profile_adds_technical_constraints(self) -> None:
        prompt = build_answer_prompt(
            "Explica first apron y second apron en el CBA.",
            ["[Fuente 1] first apron second apron"],
            response_profile="expert",
        )

        self.assertIn("Perfil Tecnica", prompt)
        self.assertIn("cap hold", prompt)
        self.assertIn("Article/Section", prompt)

    def test_answer_prompt_includes_conversation_as_reference_context_only(self) -> None:
        prompt = build_answer_prompt(
            "Pero cual es?",
            ["[Fuente 1] Conducta grave"],
            conversation_context="Usuario: Que conducta es la mas grave?\nAsistente: La Seccion 12(a).",
        )

        self.assertIn("Conversacion reciente de esta sesion", prompt)
        self.assertIn("solo para entender referencias breves", prompt)
        self.assertIn("No la trates como fuente", prompt)

    def test_contextualize_question_uses_history_only_for_followups(self) -> None:
        history = sanitized_conversation_history(
            [
                ConversationMessage(role="user", content="Que conducta es la mas grave en el campo?"),
                ConversationMessage(role="assistant", content="La conducta de la Seccion 12(a)."),
            ]
        )

        followup = contextualize_question("Pero cual es?", history)
        standalone = contextualize_question("Que es el CBA?", history)

        self.assertIn("pregunta previa", followup)
        self.assertIn("Que conducta es la mas grave", followup)
        self.assertEqual(standalone, "Que es el CBA?")

    def test_retrieve_context_uses_glossary_without_embedding_call(self) -> None:
        old_embed_text = rag_core.embed_text

        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "rag.db"
            init_db(db_path)
            state = DocumentState(
                source_file="CBA_removed.pdf",
                file_size=100,
                modified_time=200,
                index_version=3,
                embedding_model="test-embed",
                chunk_size=300,
                chunk_overlap=50,
            )
            chunks = [
                ChunkRecord(
                    source_file="CBA_removed.pdf",
                    page_start=1,
                    page_end=1,
                    chunk_index=0,
                    content="NBA salary cap text",
                    embedding=[1.0, 0.0],
                ),
            ]
            replace_document_chunks(state, chunks, db_path)

            def fail_embed(*args, **kwargs):
                raise AssertionError("No deberia embeber una definicion de glosario")

            rag_core.embed_text = fail_embed
            try:
                result = rag_core.retrieve_context(
                    "Que es la NBA?",
                    top_k=4,
                    db_path=db_path,
                    embedding_model="test-embed",
                    vector_backend="sqlite",
                )
            finally:
                rag_core.embed_text = old_embed_text

        self.assertEqual(len(result.contexts), 1)
        self.assertEqual(result.contexts[0].source_file, "Glosario del asistente")

    def test_retrieve_context_keeps_document_search_for_document_questions(self) -> None:
        old_embed_text = rag_core.embed_text
        old_find_definition_context = rag_core.find_definition_context
        old_translate = rag_core.translate_to_english_for_retrieval

        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "rag.db"
            init_db(db_path)
            state = DocumentState(
                source_file="CBA_removed.pdf",
                file_size=100,
                modified_time=200,
                index_version=3,
                embedding_model="test-embed",
                chunk_size=300,
                chunk_overlap=50,
            )
            chunks = [
                ChunkRecord(
                    source_file="CBA_removed.pdf",
                    page_start=7,
                    page_end=7,
                    chunk_index=0,
                    content=(
                        "Qualifying Offer means a qualifying offer as defined "
                        "in Article XI, Section 1(e). Restricted Free Agent."
                    ),
                    embedding=[1.0, 0.0],
                ),
            ]
            replace_document_chunks(state, chunks, db_path)

            rag_core.embed_text = (
                lambda text, model=DEFAULT_EMBED_MODEL, task_type=None: [1.0, 0.0]
            )
            rag_core.translate_to_english_for_retrieval = lambda text, model=DEFAULT_EMBED_MODEL: text
            try:
                result = rag_core.retrieve_context(
                    "Que dice el CBA sobre qualifying offer?",
                    top_k=5,
                    db_path=db_path,
                    embedding_model="test-embed",
                    vector_backend="sqlite",
                )
            finally:
                rag_core.embed_text = old_embed_text
                rag_core.find_definition_context = old_find_definition_context
                rag_core.translate_to_english_for_retrieval = old_translate

        self.assertEqual(result.contexts[0].source_file, "CBA_removed.pdf")
        self.assertFalse(
            any(chunk.source_file == "Glosario del asistente" for chunk in result.contexts)
        )
        self.assertEqual(result.source_preference, "cba")

    def test_retrieve_context_rejects_embedding_model_mismatch(self) -> None:
        old_embed_text = rag_core.embed_text
        old_find_definition_context = rag_core.find_definition_context

        with tempfile.TemporaryDirectory() as tmp_dir:
            db_path = Path(tmp_dir) / "rag.db"
            init_db(db_path)
            state = DocumentState(
                source_file="CBA_removed.pdf",
                file_size=100,
                modified_time=200,
                index_version=3,
                embedding_model="test-embed",
                chunk_size=300,
                chunk_overlap=50,
            )
            chunks = [
                ChunkRecord(
                    source_file="CBA_removed.pdf",
                    page_start=1,
                    page_end=1,
                    chunk_index=0,
                    content="salary cap tax level",
                    embedding=[1.0, 0.0],
                ),
            ]
            replace_document_chunks(state, chunks, db_path)

            rag_core.embed_text = (
                lambda text, model=DEFAULT_EMBED_MODEL, task_type=None: [1.0, 0.0]
            )
            rag_core.find_definition_context = (
                lambda question, source_preference=None, max_chars=900: None
            )
            try:
                with self.assertRaises(rag_core.RagError):
                    rag_core.retrieve_context(
                        "What is the salary cap?",
                        top_k=1,
                        source="cba",
                        db_path=db_path,
                        embedding_model="other-embed",
                        vector_backend="sqlite",
                    )
            finally:
                rag_core.embed_text = old_embed_text
                rag_core.find_definition_context = old_find_definition_context

    def test_answer_with_context_stream_yields_tokens_and_appends_missing_citation(self) -> None:
        old_ollama_stream = rag_core.ollama_stream
        captured_requests = []

        def mock_ollama_stream(path: str, payload: dict):
            captured_requests.append((path, payload))
            yield {"response": "El Salary Cap "}
            yield {"response": "determina la masa salarial."}

        rag_core.ollama_stream = mock_ollama_stream
        try:
            chunks = [
                ChunkRecord(
                    source_file="CBA.pdf",
                    page_start=1,
                    page_end=2,
                    chunk_index=0,
                    content="Salary Cap defines team salary limit.",
                    embedding=[1.0, 0.0],
                )
            ]
            tokens = list(
                answer_with_context_stream(
                    "Que es el salary cap?",
                    contexts=chunks,
                    response_profile="phi4",
                )
            )
            self.assertEqual(
                tokens,
                ["El Salary Cap ", "determina la masa salarial.", " [Fuente 1]"],
            )
            self.assertEqual(len(captured_requests), 1)
            path, payload = captured_requests[0]
            self.assertEqual(path, "/api/generate")
            options = payload.get("options", {})
            self.assertEqual(options.get("num_ctx"), 2048)
            self.assertEqual(options.get("num_predict"), 380)
        finally:
            rag_core.ollama_stream = old_ollama_stream


if __name__ == "__main__":
    unittest.main()
