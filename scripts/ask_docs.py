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
    RagError,
    answer_with_context,
    answer_with_context_stream,
    build_retrieval_query,
    chunks_too_similar,
    compress_chunk_for_question,
    detect_source_preference,
    embed_text,
    fetch_all_chunks,
    find_definition_context,
    rank_chunks,
)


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
        default=4,
        help="Numero de chunks recuperados para el contexto. Por defecto: 4",
    )
    parser.add_argument(
        "--source",
        choices=["auto", "rules", "cba"],
        default="auto",
        help="Fuente preferida para recuperar contexto. Por defecto: auto",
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
        "--embedding-model",
        default=DEFAULT_EMBED_MODEL,
        help=f"Modelo de Ollama para embeber la pregunta. Por defecto: {DEFAULT_EMBED_MODEL}",
    )
    parser.add_argument(
        "--context-only",
        action="store_true",
        help="Solo muestra el contexto recuperado, sin llamar al modelo generativo.",
    )
    args = parser.parse_args()
    if args.top_k <= 0:
        parser.error("--top-k debe ser mayor que cero")
    if args.max_chunk_chars <= 0:
        parser.error("--max-chunk-chars debe ser mayor que cero")

    chunks = fetch_all_chunks()
    if not chunks:
        print("No hay chunks indexados. Ejecuta primero: python3 scripts/ingest_docs.py")
        return 1

    source_preference = (
        detect_source_preference(args.question)
        if args.source == "auto"
        else args.source
    )
    retrieval_question = build_retrieval_query(args.question, source_preference)
    try:
        question_embedding = embed_text(retrieval_question, model=args.embedding_model)
    except RagError as exc:
        print(f"Error al generar el embedding de la pregunta: {exc}")
        return 1
    selected = rank_chunks(
        question=retrieval_question,
        question_embedding=question_embedding,
        chunks=chunks,
        top_k=args.top_k,
        source_preference=source_preference,
    )
    definition_context = find_definition_context(
        question=args.question,
        source_preference=source_preference,
        max_chars=max(args.max_chunk_chars * 2, 700),
    )
    if definition_context:
        replaced = False
        for index, chunk in enumerate(selected):
            if chunks_too_similar(definition_context, chunk):
                selected[index] = definition_context
                replaced = True
                break
        if not replaced:
            selected = [definition_context, *selected[: max(0, args.top_k - 1)]]

    deduped_selected = []
    for chunk in selected:
        if any(chunks_too_similar(chunk, existing) for existing in deduped_selected):
            continue
        deduped_selected.append(chunk)
    selected = deduped_selected[: args.top_k]

    print("Contexto recuperado:")
    if source_preference:
        print(f"(Fuente preferida: {source_preference})")
    for index, chunk in enumerate(selected, start=1):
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
                contexts=selected,
                model=args.model,
                max_chunk_chars=args.max_chunk_chars,
                retrieval_question=retrieval_question,
            )
            print(answer)
        else:
            for token in answer_with_context_stream(
                args.question,
                contexts=selected,
                model=args.model,
                max_chunk_chars=args.max_chunk_chars,
                retrieval_question=retrieval_question,
            ):
                print(token, end="", flush=True)
            print()
    except RagError as exc:
        print(f"Error al generar la respuesta: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
