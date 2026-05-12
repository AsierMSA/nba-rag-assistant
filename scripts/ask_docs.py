#!/usr/bin/env python3
"""Hace preguntas sobre los PDFs indexados usando recuperacion semantica local."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from rag_core import (  # noqa: E402
    DEFAULT_CHAT_MODEL,
    DEFAULT_EMBED_MODEL,
    DEFAULT_VECTOR_BACKEND,
    QDRANT_URL,
    RagError,
    answer_with_context,
    answer_with_context_stream,
    compress_chunk_for_question,
    retrieve_context,
    qdrant_is_available,
    response_profile_catalog,
)
from ragcore.qdrant_runtime import ManagedQdrant, QDRANT_LOG  # noqa: E402


def build_preview(question: str, content: str, width: int = 220) -> str:
    return compress_chunk_for_question(question, content, width)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Pregunta sobre los PDFs indexados en docs/."
    )
    parser.add_argument("question", help="Pregunta en lenguaje natural.")
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Numero de chunks recuperados para el contexto. Por defecto: 5",
    )
    parser.add_argument(
        "--source",
        choices=["auto", "rules", "cba"],
        default="auto",
        help="Fuente preferida para recuperar contexto. Por defecto: auto",
    )
    parser.add_argument(
        "--vector-backend",
        choices=["auto", "sqlite", "qdrant"],
        default=DEFAULT_VECTOR_BACKEND,
        help=f"Backend vectorial. Por defecto: {DEFAULT_VECTOR_BACKEND}",
    )
    parser.add_argument(
        "--no-qdrant-autostart",
        action="store_true",
        help="No arranca Qdrant automaticamente si el backend configurado lo necesita.",
    )
    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="Desactiva el streaming y espera a la respuesta completa.",
    )
    parser.add_argument(
        "--max-chunk-chars",
        type=int,
        default=450,
        help="Numero maximo de caracteres por chunk enviados al modelo. Por defecto: 450",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_CHAT_MODEL,
        help=f"Modelo de Ollama para generar la respuesta. Por defecto: {DEFAULT_CHAT_MODEL}",
    )
    parser.add_argument(
        "--profile",
        choices=sorted(response_profile_catalog()),
        default="normal",
        help="Perfil de respuesta: fast, normal, precise o expert. Por defecto: normal",
    )
    parser.add_argument(
        "--embedding-model",
        default=DEFAULT_EMBED_MODEL,
        help=(
            "Modelo para embeber la pregunta. Usa el mismo modelo con el que "
            "indexaste. "
            f"Por defecto: {DEFAULT_EMBED_MODEL} (si hay indice, reutiliza su modelo)."
        ),
    )
    parser.add_argument(
        "--context-only",
        action="store_true",
        help="Solo muestra el contexto recuperado, sin llamar al modelo generativo.",
    )
    parser.add_argument(
        "--no-mmr",
        action="store_true",
        help="Desactiva MMR (diversidad) y usa ranking simple.",
    )
    parser.add_argument(
        "--mmr-lambda",
        type=float,
        default=None,
        help="Peso de relevancia en MMR (0-1). Por defecto: auto.",
    )
    parser.add_argument(
        "--preselect",
        type=int,
        default=None,
        help="Numero de candidatos iniciales antes de MMR/rerank. Por defecto: auto.",
    )
    parser.add_argument(
        "--rerank",
        action="store_true",
        help="Activa re-ranking con el modelo chat (mas lento, bajo demanda).",
    )
    parser.add_argument(
        "--no-rerank",
        action="store_true",
        help="Compatibilidad: el re-ranking ya esta desactivado por defecto.",
    )
    parser.add_argument(
        "--rerank-model",
        default=None,
        help="Modelo para re-ranking (si se activa). Por defecto: el mismo que --model.",
    )
    parser.add_argument(
        "--no-hybrid",
        action="store_true",
        help="Desactiva retrieval hibrido FTS5 + vectorial para esta consulta.",
    )
    parser.add_argument(
        "--fts-candidates",
        type=int,
        default=None,
        help="Candidatos textuales FTS5 para fusionar con el ranking vectorial. Por defecto: auto.",
    )
    parser.add_argument(
        "--specialized-reranker-model",
        default=None,
        help=(
            "Modelo CrossEncoder opcional para reranking especializado "
            "(requiere sentence-transformers)."
        ),
    )
    args = parser.parse_args()
    if args.top_k <= 0:
        parser.error("--top-k debe ser mayor que cero")
    if args.max_chunk_chars <= 0:
        parser.error("--max-chunk-chars debe ser mayor que cero")
    if args.mmr_lambda is not None and not (0.0 <= args.mmr_lambda <= 1.0):
        parser.error("--mmr-lambda debe estar entre 0.0 y 1.0")
    if args.preselect is not None and args.preselect <= 0:
        parser.error("--preselect debe ser mayor que cero")
    if args.fts_candidates is not None and args.fts_candidates < 0:
        parser.error("--fts-candidates no puede ser negativo")

    managed_qdrant: ManagedQdrant | None = None
    try:
        if args.vector_backend == "qdrant" and not args.no_qdrant_autostart:
            managed_qdrant = ManagedQdrant(qdrant_is_available)
            if not managed_qdrant.start():
                raise RagError(
                    f"Qdrant no esta disponible en {QDRANT_URL}. "
                    f"Revisa el log en {QDRANT_LOG} o usa --vector-backend sqlite."
                )
        extra_kwargs: dict = {
            "use_mmr": not args.no_mmr,
            "enable_llm_rerank": bool(args.rerank and not args.no_rerank),
            "rerank_model": args.rerank_model or args.model,
            "enable_hybrid_retrieval": not args.no_hybrid,
        }
        if args.mmr_lambda is not None:
            extra_kwargs["mmr_lambda"] = args.mmr_lambda
        if args.preselect is not None:
            extra_kwargs["preselect_candidates"] = args.preselect
        if args.fts_candidates is not None:
            extra_kwargs["fts_candidates"] = args.fts_candidates
        if args.specialized_reranker_model is not None:
            extra_kwargs["specialized_reranker_model"] = args.specialized_reranker_model
        result = retrieve_context(
            question=args.question,
            top_k=args.top_k,
            source=args.source,
            embedding_model=args.embedding_model,
            max_chunk_chars=args.max_chunk_chars,
            vector_backend=args.vector_backend,
            **extra_kwargs,
        )
    except RagError as exc:
        print(f"Error al recuperar contexto: {exc}")
        return 1
    finally:
        if managed_qdrant and managed_qdrant.started_here:
            managed_qdrant.stop()

    print("Contexto recuperado:")
    if result.source_preference:
        print(f"(Fuente preferida: {result.source_preference})")
    for index, chunk in enumerate(result.contexts, start=1):
        preview = build_preview(args.question, chunk.content)
        print(
            f"- [Fuente {index}] {chunk.source_file} paginas {chunk.page_start}-{chunk.page_end}: "
            f"{preview}..."
        )

    if args.context_only:
        return 0

    print("\nRespuesta:\n")
    try:
        if args.no_stream:
            answer = answer_with_context(
                args.question,
                contexts=result.contexts,
                model=args.model,
                max_chunk_chars=args.max_chunk_chars,
                retrieval_question=result.retrieval_question,
                response_profile=args.profile,
            )
            print(answer)
        else:
            for token in answer_with_context_stream(
                args.question,
                contexts=result.contexts,
                model=args.model,
                max_chunk_chars=args.max_chunk_chars,
                retrieval_question=result.retrieval_question,
                response_profile=args.profile,
            ):
                print(token, end="", flush=True)
            print()
    except RagError as exc:
        print(f"Error al generar la respuesta: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
