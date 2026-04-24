#!/usr/bin/env python3
"""Utilidades basicas para un MVP de RAG local con Ollama y SQLite."""

from __future__ import annotations

import json
import hashlib
import math
import os
import re
import sqlite3
import subprocess
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterator
from urllib.parse import quote
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_project_env(env_path: Path | None = None) -> None:
    """Carga variables de PROJECT_ROOT/.env sin pisar las ya exportadas."""
    target = env_path or PROJECT_ROOT / ".env"
    if not target.exists():
        return

    for raw_line in target.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key or key in os.environ:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        os.environ[key] = value


load_project_env()

DOCS_DIR = PROJECT_ROOT / "docs"
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "rag_index.db"
OLLAMA_HOST = "http://127.0.0.1:11434"
OLLAMA_BIN = Path("/home/asier/.local/bin/ollama")
OLLAMA_LOG = Path("/home/asier/.local/share/ollama/serve.log")
DEFAULT_LOCAL_EMBED_MODEL = "nomic-embed-text"
DEFAULT_EMBED_MODEL = "google:auto-free"
DEFAULT_CHAT_MODEL = "qwen2.5:3b-instruct"
DEFAULT_VECTOR_BACKEND = "auto"
QDRANT_URL_ENV = os.getenv("QDRANT_URL", "").strip()
QDRANT_URL = QDRANT_URL_ENV or "http://127.0.0.1:6333"
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "").strip() or "nba_chunks"
SUGGESTED_CHAT_MODELS = (
    DEFAULT_CHAT_MODEL,
    "qwen2.5:7b",
    "gemma3:4b",
    "deepseek-r1:8b",
)
SUGGESTED_EMBED_MODELS = (
    DEFAULT_EMBED_MODEL,
    "google:gemini-embedding-001",
    "bge-m3",
    "mxbai-embed-large",
    DEFAULT_LOCAL_EMBED_MODEL,
    "snowflake-arctic-embed",
)
DEFAULT_CHUNK_SIZE = 1200
DEFAULT_CHUNK_OVERLAP = 260
DEFAULT_INGEST_BATCH_SIZE = 25
DEFAULT_NUM_THREADS = min(max((os.cpu_count() or 8) - 2, 4), 12)
INDEX_VERSION = 5
GOOGLE_EMBED_PREFIX = "google:"
GOOGLE_FREE_TIER_EMBEDDING_PRIORITY = (
    "gemini-embedding-001",
)
GOOGLE_EMBEDDING_MODELS = set(GOOGLE_FREE_TIER_EMBEDDING_PRIORITY)
LOCAL_EMBEDDING_PRIORITY = (
    "bge-m3",
    "mxbai-embed-large",
    "snowflake-arctic-embed",
    DEFAULT_LOCAL_EMBED_MODEL,
)
AUTO_EMBEDDING_MODEL_ALIASES = {
    "auto",
    "google:auto",
    "google:auto-free",
    "google:auto-free-tier",
    "google:sota-free",
}
GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
FAST_GENERATION_OPTIONS = {
    "temperature": 0.1,
    "num_ctx": 2048,
    "num_predict": 512,
    "num_thread": DEFAULT_NUM_THREADS,
}

DEFAULT_PRESELECT_CANDIDATES = 60
DEFAULT_USE_MMR = True
DEFAULT_MMR_LAMBDA = 0.65
DEFAULT_ENABLE_LLM_RERANK = False
DEFAULT_RERANK_CANDIDATES = 18


class RagError(RuntimeError):
    """Error funcional del pipeline RAG."""


@dataclass
class ChunkRecord:
    source_file: str
    page_start: int
    page_end: int
    chunk_index: int
    content: str
    embedding: list[float]


@dataclass
class DocumentState:
    source_file: str
    file_size: int
    modified_time: int
    index_version: int
    embedding_model: str = DEFAULT_LOCAL_EMBED_MODEL
    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP


@dataclass
class RetrievalResult:
    source_preference: str | None
    retrieval_question: str
    contexts: list[ChunkRecord]
    total_chunks: int


@dataclass
class ChunkUnit:
    page_start: int
    page_end: int
    context: tuple[str, ...]
    content: str


def resolve_vector_backend(backend: str | None = None) -> str:
    normalized = (backend or DEFAULT_VECTOR_BACKEND).strip().lower()
    if normalized in {"sqlite", "qdrant"}:
        return normalized
    if normalized != "auto":
        raise RagError("vector_backend debe ser auto, sqlite o qdrant.")
    # Auto: preferimos Qdrant si el usuario lo configuro o si el servicio ya esta vivo.
    return "qdrant" if QDRANT_URL_ENV or qdrant_is_available(timeout=0.2) else "sqlite"


def source_kind_for_file(source_file: str) -> str:
    lowered = source_file.lower()
    if "cba" in lowered:
        return "cba"
    if "playing-rules" in lowered or "rules" in lowered:
        return "rules"
    return "other"


def qdrant_is_available(timeout: float = 0.6) -> bool:
    try:
        request = Request(f"{QDRANT_URL}/healthz", method="GET")
        with urlopen(request, timeout=timeout) as response:
            return response.status == 200
    except Exception:
        return False


def _require_qdrant() -> tuple[object, object, object]:
    try:
        from qdrant_client import QdrantClient  # type: ignore
        from qdrant_client.http import models as qmodels  # type: ignore
        from qdrant_client.http.exceptions import UnexpectedResponse  # type: ignore
    except Exception as exc:  # noqa: BLE001
        raise RagError(
            "Falta la dependencia qdrant-client. Instala con: pip install -r requirements.txt"
        ) from exc
    return QdrantClient, qmodels, UnexpectedResponse


@lru_cache(maxsize=2)
def qdrant_client() -> object:
    QdrantClient, _, _ = _require_qdrant()
    return QdrantClient(url=QDRANT_URL, prefer_grpc=False, timeout=8.0)


def qdrant_ensure_collection(
    vector_size: int,
    collection: str = QDRANT_COLLECTION,
) -> None:
    _, qmodels, _ = _require_qdrant()
    client = qdrant_client()
    try:
        info = client.get_collection(collection)  # type: ignore[attr-defined]
    except Exception:
        # No existe o no se pudo leer; intentamos crearla.
        client.create_collection(  # type: ignore[attr-defined]
            collection_name=collection,
            vectors_config=qmodels.VectorParams(
                size=int(vector_size),
                distance=qmodels.Distance.COSINE,
            ),
        )
    else:
        vectors = getattr(info.config.params, "vectors", None)
        existing_size = None
        if hasattr(vectors, "size"):
            existing_size = vectors.size
        if existing_size is not None and int(existing_size) != int(vector_size):
            raise RagError(
                "La colección de Qdrant existe pero el tamaño del vector no coincide "
                f"({existing_size} vs {vector_size}). Crea otra colección o borra la actual."
            )
    qdrant_ensure_payload_indexes(collection=collection)


def qdrant_ensure_payload_indexes(collection: str = QDRANT_COLLECTION) -> None:
    _, qmodels, _ = _require_qdrant()
    client = qdrant_client()
    for field_name in ("source_kind", "source_file", "embedding_model"):
        try:
            client.create_payload_index(  # type: ignore[attr-defined]
                collection_name=collection,
                field_name=field_name,
                field_schema=qmodels.PayloadSchemaType.KEYWORD,
                wait=True,
            )
        except Exception:
            # El indice puede existir ya; Qdrant seguira funcionando igual.
            continue


def qdrant_clear_collection(collection: str = QDRANT_COLLECTION) -> None:
    client = qdrant_client()
    try:
        client.delete_collection(collection)  # type: ignore[attr-defined]
    except Exception:
        return


def qdrant_delete_sources(
    source_files: list[str],
    collection: str = QDRANT_COLLECTION,
) -> None:
    if not source_files:
        return
    _, qmodels, _ = _require_qdrant()
    client = qdrant_client()
    should = [
        qmodels.FieldCondition(
            key="source_file",
            match=qmodels.MatchValue(value=source_file),
        )
        for source_file in source_files
    ]
    client.delete(  # type: ignore[attr-defined]
        collection_name=collection,
        points_selector=qmodels.Filter(should=should),
    )


def stable_chunk_id(source_file: str, chunk_index: int, page_start: int, page_end: int) -> int:
    raw = f"{source_file}|{chunk_index}|{page_start}|{page_end}"
    digest = hashlib.blake2b(raw.encode("utf-8"), digest_size=8).digest()
    value = int.from_bytes(digest, byteorder="big", signed=False)
    # Qdrant acepta uint64; usamos rango int64 positivo para simplicidad.
    return int(value % (2**63 - 1))


def qdrant_upsert_chunks(
    chunks: list[ChunkRecord],
    embedding_model: str,
    index_version: int,
    chunk_size: int,
    chunk_overlap: int,
    collection: str = QDRANT_COLLECTION,
    batch_size: int = 128,
) -> None:
    if not chunks:
        return
    _, qmodels, _ = _require_qdrant()
    client = qdrant_client()
    vector_size = len(chunks[0].embedding)
    qdrant_ensure_collection(vector_size=vector_size, collection=collection)
    embedding_id = normalize_model_identity(embedding_model)

    for start in range(0, len(chunks), batch_size):
        batch = chunks[start : start + batch_size]
        points = []
        for chunk in batch:
            payload = {
                "source_file": chunk.source_file,
                "source_kind": source_kind_for_file(chunk.source_file),
                "page_start": chunk.page_start,
                "page_end": chunk.page_end,
                "chunk_index": chunk.chunk_index,
                "content": chunk.content,
                "embedding_model": embedding_id,
                "index_version": int(index_version),
                "chunk_size": int(chunk_size),
                "chunk_overlap": int(chunk_overlap),
            }
            points.append(
                qmodels.PointStruct(
                    id=stable_chunk_id(
                        chunk.source_file,
                        chunk.chunk_index,
                        chunk.page_start,
                        chunk.page_end,
                    ),
                    vector=chunk.embedding,
                    payload=payload,
                )
            )
        client.upsert(collection_name=collection, points=points)  # type: ignore[attr-defined]


def qdrant_count(
    collection: str = QDRANT_COLLECTION,
    embedding_model: str | None = None,
) -> int:
    _, qmodels, _ = _require_qdrant()
    client = qdrant_client()
    filt = None
    if embedding_model:
        filt = qmodels.Filter(
            must=[
                qmodels.FieldCondition(
                    key="embedding_model",
                    match=qmodels.MatchValue(value=normalize_model_identity(embedding_model)),
                )
            ]
        )
    result = client.count(  # type: ignore[attr-defined]
        collection_name=collection, count_filter=filt, exact=False
    )
    return int(getattr(result, "count", 0) or 0)


def qdrant_search_candidates(
    question_embedding: list[float],
    limit: int,
    source_preference: str | None,
    embedding_model: str,
    collection: str = QDRANT_COLLECTION,
) -> list[ChunkRecord]:
    _, qmodels, _ = _require_qdrant()
    client = qdrant_client()
    must = [
        qmodels.FieldCondition(
            key="embedding_model",
            match=qmodels.MatchValue(value=normalize_model_identity(embedding_model)),
        )
    ]
    if source_preference in {"rules", "cba"}:
        must.append(
            qmodels.FieldCondition(
                key="source_kind",
                match=qmodels.MatchValue(value=source_preference),
            )
        )
    filt = qmodels.Filter(must=must)
    response = client.query_points(  # type: ignore[attr-defined]
        collection_name=collection,
        query=question_embedding,
        limit=int(limit),
        query_filter=filt,
        with_payload=True,
        with_vectors=True,
    )
    hits = getattr(response, "points", response)
    results: list[ChunkRecord] = []
    for hit in hits or []:
        payload = getattr(hit, "payload", {}) or {}
        vector = getattr(hit, "vector", None) or []
        results.append(
            ChunkRecord(
                source_file=str(payload.get("source_file") or ""),
                page_start=int(payload.get("page_start") or 1),
                page_end=int(payload.get("page_end") or 1),
                chunk_index=int(payload.get("chunk_index") or 0),
                content=str(payload.get("content") or ""),
                embedding=list(vector) if isinstance(vector, list) else [],
            )
        )
    return [item for item in results if item.source_file and item.content]


RULES_HINT_TERMS = {
    "duracion",
    "duración",
    "dura un partido",
    "dura el partido",
    "game duration",
    "game length",
    "traveling",
    "travelling",
    "steps",
    "pasos",
    "violation",
    "violacion",
    "foul",
    "faul",
    "double dribble",
    "dribble",
    "goaltending",
    "jump ball",
    "free throw",
    "three seconds",
    "shot clock",
    "coach's challenge",
    "coach challenge",
    "challenge",
    "instant replay",
    "replay review",
    "goaltending",
    "basket interference",
    "backcourt",
    "out of bounds",
    "nba playing rules",
    "playing rules",
    "referee",
    "official rule",
    "periodo",
    "período",
    "period",
    "playing time",
    "tiempo de juego",
}

CBA_HINT_TERMS = {
    "cap salarial",
    "salary cap",
    "limite salarial",
    "límite salarial",
    "luxury tax",
    "bird rights",
    "mid-level exception",
    "trade",
    "waiver",
    "collective bargaining agreement",
    "cba",
    "contract",
    "rookie scale",
    "free agency",
    "moratorium",
    "cap hold",
    "sign-and-trade",
    "qualifying offer",
    "restricted free agent",
    "unrestricted free agent",
    "rookie scale contract",
    "two-way contract",
    "play-in",
    "in-season tournament",
    "nba cup",
}

CBA_DEFINITION_ALIASES = {
    "cap salarial": ["salary cap"],
    "limite salarial": ["salary cap"],
    "límite salarial": ["salary cap"],
    "luxury tax": ["tax level"],
    "tax": ["tax level"],
    "bird rights": ["qualifying veteran free agent exception", "larry bird exception"],
    "mid-level exception": ["mid-level salary exception", "non-taxpayer mid-level salary exception"],
    "sign and trade": ["sign-and-trade", "simultaneous trade and signing"],
    "sign-and-trade": ["simultaneous trade and signing"],
    "cap hold": ["free agent amount", "cap hold"],
    "rookie scale contract": ["rookie scale contract"],
}

RULES_DEFINITION_ALIASES = {
    "steps": ["steps", "pivot foot", "traveling violation", "traveling"],
    "pasos": ["steps", "pivot foot", "traveling violation", "traveling"],
    "traveling": ["traveling violation", "steps", "pivot foot"],
    "travelling": ["travelling violation", "traveling violation"],
    "double dribble": ["dribble"],
    "coach's challenge": ["coach's challenge", "coach’s challenge"],
    "coach’s challenge": ["coach's challenge", "coach’s challenge"],
}

RETRIEVAL_TERM_ALIASES = {
    "cuanto dura": [
        "timing",
        "all periods of regulation play in the nba will be twelve minutes",
        "all overtime periods of play will be five minutes",
    ],
    "cuánto dura": [
        "timing",
        "all periods of regulation play in the nba will be twelve minutes",
        "all overtime periods of play will be five minutes",
    ],
    "duracion": [
        "timing",
        "all periods of regulation play in the nba will be twelve minutes",
        "all overtime periods of play will be five minutes",
    ],
    "duración": [
        "timing",
        "all periods of regulation play in the nba will be twelve minutes",
        "all overtime periods of play will be five minutes",
    ],
    "pasos": ["steps", "pivot foot", "traveling", "traveling violation"],
    "steps": ["steps", "pivot foot", "traveling", "traveling violation"],
    "falta": ["foul", "personal foul"],
    "faltas": ["foul", "personal foul"],
    "doble drible": ["double dribble"],
    "dobles": ["double dribble"],
    "cap salarial": ["salary cap", "maximum allowable team salary"],
    "limite salarial": ["salary cap", "maximum allowable team salary"],
    "límite salarial": ["salary cap", "maximum allowable team salary"],
    "salary cap": [
        "maximum allowable team salary",
        "article vii section 2",
        "salary cap minimum team salary tax level apron",
    ],
    "luxury tax": [
        "tax level",
        "required to pay a tax",
        "team salary exceeds the tax level",
        "article vii section 2",
        "salary cap minimum team salary tax level apron",
    ],
    "tax level": [
        "luxury tax",
        "required to pay a tax",
        "team salary exceeds the tax level",
        "article vii section 2",
    ],
    "impuesto de lujo": [
        "luxury tax",
        "tax level",
        "required to pay a tax",
        "team salary exceeds the tax level",
    ],
    "derechos bird": ["bird rights", "qualifying veteran free agent exception"],
    "coach's challenge": [
        "rule 14",
        "coach's challenge",
        "challenge",
        "instant replay review",
        "personal foul",
        "out-of-bounds violation",
        "goaltending",
        "basket interference",
        "timeout",
    ],
    "coach challenge": [
        "rule 14",
        "coach's challenge",
        "challenge",
        "instant replay review",
        "personal foul",
        "out-of-bounds violation",
        "goaltending",
        "basket interference",
        "timeout",
    ],
    "challenge del entrenador": [
        "rule 14",
        "coach's challenge",
        "challenge",
        "instant replay review",
        "personal foul",
        "out-of-bounds violation",
        "goaltending",
        "basket interference",
        "timeout",
    ],
    "qualifying offer": [
        "qualifying offer",
        "article xi section 1(e)",
        "restricted free agent",
        "right of first refusal",
        "first refusal exercise notice",
    ],
    "oferta cualificada": [
        "qualifying offer",
        "article xi section 1(e)",
        "restricted free agent",
        "right of first refusal",
        "first refusal exercise notice",
    ],
    "play-in": [
        "play-in",
        "play-in game",
        "play-in tournament",
        "regular season",
        "playoffs",
    ],
    "triple": ["three point field goal", "three-point", "three point"],
    "tres puntos": ["three point field goal", "three-point", "three point"],
}

DOMAIN_GLOSSARY = {
    "nba": (
        "NBA significa National Basketball Association. Es la liga profesional "
        "mas importante de baloncesto masculino en Estados Unidos y Canada. "
        "En este asistente, NBA se usa para referirse a esa liga, sus equipos, "
        "sus reglas de juego y su convenio colectivo."
    ),
    "national basketball association": (
        "National Basketball Association es el nombre completo de la NBA, la "
        "liga profesional mas importante de baloncesto masculino en Estados "
        "Unidos y Canada."
    ),
    "triple": (
        "Un triple o three-point field goal es un tiro de campo convertido desde más allá "
        "de la línea de tres puntos. Su valor básico es de 3 puntos. Sin embargo, en una misma jugada, "
        "un equipo puede conseguir un máximo de 4 puntos si el jugador recibe una falta mientras anota el triple y luego convierte el tiro libre adicional."
    ),
    "three-point field goal": (
        "A three-point field goal vale 3 puntos. Si hay falta en el lanzamiento y entra, "
        "se puede lograr una jugada de 4 puntos."
    ),
    "cba": (
        "CBA significa Collective Bargaining Agreement. Es el convenio colectivo "
        "entre la NBA y la asociacion de jugadores, y regula contratos, salarios, "
        "agencia libre, traspasos, disciplina y otras condiciones laborales."
    ),
    "collective bargaining agreement": (
        "Collective Bargaining Agreement es el nombre completo del CBA, el "
        "convenio colectivo que fija muchas reglas laborales y economicas de la NBA."
    ),
    "draft": (
        "El draft de la NBA es el proceso anual por el que los equipos seleccionan "
        "jugadores elegibles, normalmente procedentes de universidad, ligas "
        "internacionales o desarrollo profesional."
    ),
    "draft lottery": (
        "La draft lottery es el sorteo que determina las primeras posiciones del "
        "draft entre equipos que no alcanzaron los playoffs, segun las reglas de la liga."
    ),
    "lottery": (
        "Lottery suele referirse a la draft lottery: el sorteo que asigna los "
        "primeros puestos del draft a ciertos equipos no clasificados para playoffs."
    ),
    "rookie": (
        "Un rookie es un jugador que disputa su primera temporada en la NBA."
    ),
    "rookie scale contract": (
        "Un rookie scale contract es el contrato inicial de muchos jugadores "
        "seleccionados en primera ronda del draft, con importes y condiciones "
        "regulados por el CBA."
    ),
    "g league": (
        "La NBA G League es la liga de desarrollo asociada a la NBA. Sirve para "
        "formar jugadores, entrenadores, arbitros y perfiles tecnicos."
    ),
    "two-way contract": (
        "Un two-way contract permite a un jugador alternar entre un equipo NBA y "
        "su afiliado de la G League, con limites y condiciones definidos por el CBA."
    ),
    "regular season": (
        "La regular season es la fase principal de la temporada NBA en la que los "
        "equipos compiten por posicionarse para playoffs y play-in."
    ),
    "playoffs": (
        "Los playoffs son la fase eliminatoria posterior a la temporada regular en "
        "la que los equipos clasificados compiten por el campeonato."
    ),
    "play-in tournament": (
        "El play-in tournament es una fase previa a los playoffs que decide algunos "
        "puestos finales de clasificacion en cada conferencia."
    ),
    "nba cup": (
        "La NBA Cup es el torneo de media temporada de la NBA. Sus partidos forman "
        "parte del calendario de temporada regular salvo la final."
    ),
    "in-season tournament": (
        "In-Season Tournament es el nombre anterior o descriptivo de la NBA Cup, "
        "el torneo de media temporada de la liga."
    ),
    "conference": (
        "Una conferencia es una de las dos grandes agrupaciones competitivas de la "
        "NBA: Eastern Conference y Western Conference."
    ),
    "division": (
        "Una division es una agrupacion de equipos dentro de cada conferencia. "
        "Ayuda a organizar calendario, clasificaciones y rivalidades historicas."
    ),
    "franchise": (
        "Una franchise es una entidad o equipo miembro de la NBA, con derechos de "
        "participacion en la liga y operaciones deportivas y comerciales propias."
    ),
    "commissioner": (
        "El commissioner es la maxima autoridad ejecutiva de la NBA y representa "
        "a la liga en decisiones disciplinarias, operativas e institucionales."
    ),
    "trade": (
        "Un trade es un traspaso entre equipos. Puede incluir jugadores, rondas de "
        "draft, dinero u otros derechos, sujeto a las reglas del CBA."
    ),
    "waiver": (
        "Un waiver es el procedimiento por el que un equipo corta a un jugador y "
        "otros equipos pueden reclamar ciertos derechos sobre su contrato antes de "
        "que quede libre, segun las reglas aplicables."
    ),
    "buyout": (
        "Un buyout es un acuerdo para terminar o modificar una relacion contractual, "
        "normalmente reduciendo parte del dinero garantizado a cambio de liberar al jugador."
    ),
    "free agency": (
        "La free agency es el periodo o situacion en la que jugadores sin contrato "
        "pueden negociar con equipos, con limites y excepciones reguladas por el CBA."
    ),
    "agencia libre": (
        "Agencia libre es la traduccion habitual de free agency: el marco en el que "
        "jugadores sin contrato pueden negociar con equipos."
    ),
    "unrestricted free agent": (
        "Un unrestricted free agent puede firmar con otro equipo sin que su equipo "
        "anterior tenga derecho automatico a igualar la oferta."
    ),
    "restricted free agent": (
        "Un restricted free agent puede recibir ofertas de otros equipos, pero su "
        "equipo anterior puede conservarlo si iguala una oferta valida."
    ),
    "moratorium": (
        "El moratorium es una ventana del calendario NBA en la que algunas operaciones "
        "pueden negociarse pero aun no formalizarse plenamente."
    ),
    "sign-and-trade": (
        "Un sign-and-trade ocurre cuando un jugador firma con su equipo anterior y "
        "es traspasado como parte de una operacion coordinada."
    ),
    "extension": (
        "Una extension es una ampliacion de contrato acordada antes de que el acuerdo "
        "vigente expire, dentro de los limites del CBA."
    ),
    "player option": (
        "Una player option permite al jugador decidir si mantiene una temporada "
        "adicional de contrato o si sale al mercado."
    ),
    "team option": (
        "Una team option permite al equipo decidir si mantiene una temporada adicional "
        "del contrato de un jugador."
    ),
    "qualifying offer": (
        "Una qualifying offer es una oferta formal que puede permitir a un equipo "
        "mantener ciertos derechos sobre un jugador y convertirlo en restricted free agent."
    ),
    "bird rights": (
        "Bird rights son derechos que permiten a un equipo superar ciertos limites "
        "salariales para renovar a sus propios jugadores si se cumplen requisitos del CBA."
    ),
    "hard cap": (
        "Hard cap es una restriccion que impide a un equipo superar determinado "
        "limite salarial tras activar ciertas operaciones o excepciones."
    ),
    "apron": (
        "Un apron es un umbral salarial por encima del salary cap y relacionado con "
        "restricciones adicionales para equipos con mucho gasto."
    ),
    "tax apron": (
        "Tax apron es un umbral salarial vinculado al impuesto de lujo y a restricciones "
        "de construccion de plantilla."
    ),
    "basketball related income": (
        "Basketball Related Income, o BRI, agrupa ingresos relacionados con el negocio "
        "del baloncesto que el CBA usa para calculos economicos importantes."
    ),
    "bri": (
        "BRI significa Basketball Related Income: ingresos relacionados con el negocio "
        "del baloncesto usados en calculos economicos del CBA."
    ),
    "home court advantage": (
        "Home court advantage es la ventaja de jugar mas partidos de una serie en casa, "
        "normalmente concedida al equipo con mejor clasificacion o balance."
    ),
    "seed": (
        "Seed es la posicion de un equipo en la clasificacion para ordenar cruces de "
        "playoffs o play-in."
    ),
    "back-to-back": (
        "Un back-to-back es una secuencia de partidos jugados en dias consecutivos."
    ),
    "clutch time": (
        "Clutch time suele referirse a los minutos finales de un partido igualado, "
        "cuando las decisiones y posesiones tienen impacto especialmente alto."
    ),
    "challenge": (
        "El coach's challenge permite a un entrenador pedir revision arbitral de "
        "ciertas jugadas, sujeto a limites y condiciones de las reglas NBA."
    ),
    "coach's challenge": (
        "El coach's challenge es el mecanismo por el que un entrenador solicita "
        "revision arbitral de una jugada permitida por las reglas."
    ),
    "flagrant foul": (
        "Una flagrant foul es una falta con contacto innecesario o excesivo, que puede "
        "tener penalizaciones adicionales segun su gravedad."
    ),
    "technical foul": (
        "Una technical foul sanciona conductas o infracciones no necesariamente ligadas "
        "al contacto normal de juego, como protestas, retrasos o conducta antideportiva."
    ),
    "goaltending": (
        "Goaltending es una violacion relacionada con tocar el balon cuando esta en "
        "trayectoria descendente hacia el aro o sobre el cilindro, segun las reglas."
    ),
    "restricted area": (
        "Restricted area es el semicirculo bajo el aro que afecta a ciertas decisiones "
        "de carga/bloqueo en penetraciones."
    ),
    "shot clock": (
        "El shot clock es el reloj de posesion que limita el tiempo que un equipo tiene "
        "para intentar un tiro valido."
    ),
    "defensive three seconds": (
        "Defensive three seconds es una violacion que limita cuanto tiempo puede estar "
        "un defensor en la zona restringida sin defender activamente a un rival."
    ),
    "clear path foul": (
        "Clear path foul es una falta en una situacion de contraataque con camino claro "
        "hacia canasta, penalizada de forma especifica por las reglas NBA."
    ),
}

DOMAIN_GLOSSARY_ALIASES = {
    "convenio colectivo": ["cba", "collective bargaining agreement"],
    "draft nba": ["draft"],
    "sorteo del draft": ["draft lottery", "lottery"],
    "loteria del draft": ["draft lottery", "lottery"],
    "novato": ["rookie"],
    "contrato rookie": ["rookie scale contract"],
    "contrato de novato": ["rookie scale contract"],
    "liga de desarrollo": ["g league"],
    "contrato dual": ["two-way contract"],
    "contrato two-way": ["two-way contract"],
    "temporada regular": ["regular season"],
    "play-in": ["play-in tournament"],
    "torneo play-in": ["play-in tournament"],
    "copa nba": ["nba cup", "in-season tournament"],
    "torneo de media temporada": ["nba cup", "in-season tournament"],
    "conferencia": ["conference"],
    "division": ["division"],
    "franquicia": ["franchise"],
    "comisionado": ["commissioner"],
    "traspaso": ["trade"],
    "waivers": ["waiver"],
    "corte de jugador": ["waiver"],
    "rescisión": ["buyout"],
    "rescision": ["buyout"],
    "agente libre restringido": ["restricted free agent"],
    "agente libre sin restricciones": ["unrestricted free agent"],
    "oferta cualificada": ["qualifying offer"],
    "opcion de jugador": ["player option"],
    "opcion de equipo": ["team option"],
    "extension de contrato": ["extension"],
    "derechos bird": ["bird rights"],
    "tope duro": ["hard cap"],
    "apron salarial": ["apron", "tax apron"],
    "ingresos relacionados con baloncesto": ["basketball related income", "bri"],
    "ventaja de campo": ["home court advantage"],
    "cabeza de serie": ["seed"],
    "partidos consecutivos": ["back-to-back"],
    "tiempo clutch": ["clutch time"],
    "challenge del entrenador": ["coach's challenge", "challenge"],
    "falta flagrante": ["flagrant foul"],
    "falta tecnica": ["technical foul"],
    "interferencia": ["goaltending"],
    "area restringida": ["restricted area"],
    "reloj de posesion": ["shot clock"],
    "tres segundos defensivos": ["defensive three seconds"],
    "falta de camino claro": ["clear path foul"],
}

FALLBACK_DEFINITION_EXCLUDED_TERMS = {
    "nba",
    "national basketball association",
    "cba",
    "collective bargaining agreement",
}

STOPWORDS = {
    "a",
    "an",
    "and",
    "according",
    "about",
    "al",
    "ante",
    "by",
    "con",
    "de",
    "del",
    "do",
    "does",
    "el",
    "en",
    "for",
    "in",
    "is",
    "la",
    "las",
    "los",
    "lo",
    "nba",
    "of",
    "por",
    "que",
    "rules",
    "rule",
    "segun",
    "según",
    "the",
    "to",
    "un",
    "una",
    "what",
}


def ollama_is_available(timeout: float = 2.0) -> bool:
    try:
        with urlopen(f"{OLLAMA_HOST}/api/tags", timeout=timeout) as response:
            return response.status == 200
    except Exception:
        return False


def ollama_model_names(timeout: float = 1.5) -> list[str]:
    try:
        with urlopen(f"{OLLAMA_HOST}/api/tags", timeout=timeout) as response:
            data = json.load(response)
    except Exception:
        return []

    names = []
    for model in data.get("models", []):
        name = model.get("name")
        if isinstance(name, str) and name.strip():
            names.append(name.strip())
    return names


def is_auto_embedding_model(model: str) -> bool:
    return model.strip().lower() in AUTO_EMBEDDING_MODEL_ALIASES


@lru_cache(maxsize=8)
def google_embedding_models_for_key(api_key: str) -> tuple[str, ...]:
    page_token = ""
    discovered: set[str] = set()

    while True:
        page_token_param = f"&pageToken={quote(page_token, safe='')}" if page_token else ""
        request = Request(
            f"{GEMINI_API_BASE}/models?pageSize=1000{page_token_param}",
            headers={"x-goog-api-key": api_key},
            method="GET",
        )
        try:
            with urlopen(request) as response:
                data = json.load(response)
        except Exception:
            return tuple()

        for model in data.get("models", []):
            if not isinstance(model, dict):
                continue
            methods = model.get("supportedGenerationMethods")
            if not isinstance(methods, list):
                continue
            if "batchEmbedContents" not in methods and "embedContent" not in methods:
                continue
            name = model.get("name")
            if not isinstance(name, str):
                continue
            discovered.add(normalize_google_embedding_model(name))

        next_page = data.get("nextPageToken")
        if not isinstance(next_page, str) or not next_page.strip():
            break
        page_token = next_page.strip()

    return tuple(sorted(discovered))


def preferred_google_free_embedding_model() -> str | None:
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        return None

    discovered = set(google_embedding_models_for_key(api_key))
    for model in GOOGLE_FREE_TIER_EMBEDDING_PRIORITY:
        if not discovered or model in discovered:
            return model

    discovered_embedding_models = sorted(
        model for model in discovered if "embedding" in model
    )
    if discovered_embedding_models:
        return discovered_embedding_models[-1]
    return None


def best_available_embedding_model() -> str:
    google_model = preferred_google_free_embedding_model()
    if google_model:
        return f"{GOOGLE_EMBED_PREFIX}{google_model}"
    installed = set(name.removesuffix(":latest") for name in ollama_model_names())
    for candidate in LOCAL_EMBEDDING_PRIORITY:
        if candidate in installed:
            return candidate
    return DEFAULT_LOCAL_EMBED_MODEL


def indexed_embedding_model(db_path: Path = DB_PATH) -> str | None:
    states = fetch_document_states(db_path)
    if not states:
        return None
    indexed_models = {
        normalize_model_identity(state.embedding_model)
        for state in states.values()
        if state.embedding_model.strip()
    }
    if len(indexed_models) == 1:
        return next(iter(indexed_models))
    return None


def resolve_embedding_model(
    model: str,
    db_path: Path = DB_PATH,
    prefer_indexed: bool = False,
) -> str:
    normalized = model.strip() or DEFAULT_EMBED_MODEL
    if is_auto_embedding_model(normalized):
        if prefer_indexed:
            indexed_model = indexed_embedding_model(db_path)
            if indexed_model:
                return indexed_model
        return best_available_embedding_model()
    if is_google_embedding_model(normalized):
        return f"{GOOGLE_EMBED_PREFIX}{normalize_google_embedding_model(normalized)}"
    return normalized.removesuffix(":latest")


def model_catalog() -> dict:
    installed = ollama_model_names()
    installed_embeddings = [
        model for model in installed if is_embedding_model_name(model)
    ]
    installed_chat = [
        model for model in installed if model not in installed_embeddings
    ]
    active_embedding_model = indexed_embedding_model()
    return {
        "installed": installed,
        "chat_models": unique_model_names(
            [*SUGGESTED_CHAT_MODELS, *installed_chat]
        ),
        "embedding_models": unique_model_names(
            [active_embedding_model or "", *SUGGESTED_EMBED_MODELS, *installed_embeddings]
        ),
        "active_embedding_model": active_embedding_model,
    }


def is_embedding_model_name(model: str) -> bool:
    normalized = normalize_model_identity(model).lower()
    if is_google_embedding_model(normalized):
        return True
    embedding_names = {
        normalize_model_identity(candidate).lower()
        for candidate in (*SUGGESTED_EMBED_MODELS, *LOCAL_EMBEDDING_PRIORITY)
    }
    embedding_prefixes = (
        "bge-",
        "bge:",
        "e5-",
        "jina-embeddings",
        "mxbai-",
        "nomic-embed",
        "snowflake-arctic-embed",
    )
    return (
        normalized in embedding_names
        or "embed" in normalized
        or any(normalized.startswith(prefix) for prefix in embedding_prefixes)
    )


def unique_model_names(models: list[str]) -> list[str]:
    names = []
    seen = set()
    for model in models:
        normalized = model.strip()
        key = normalized.removesuffix(":latest")
        if not normalized or key in seen:
            continue
        seen.add(key)
        names.append(normalized)
    return names


def start_ollama_server() -> None:
    if ollama_is_available():
        return
    if not OLLAMA_BIN.exists():
        raise RagError(
            "Ollama no esta instalado en ~/.local/bin/ollama. "
            "Instalalo o ajusta la ruta del binario."
        )

    OLLAMA_LOG.parent.mkdir(parents=True, exist_ok=True)
    with OLLAMA_LOG.open("ab") as log_file:
        subprocess.Popen(  # noqa: S603
            [str(OLLAMA_BIN), "serve"],
            stdout=log_file,
            stderr=log_file,
            start_new_session=True,
        )

    for _ in range(20):
        if ollama_is_available(timeout=1.0):
            return
        time.sleep(0.5)

    raise RagError(
        "No se pudo iniciar Ollama automaticamente. "
        f"Revisa el log en {OLLAMA_LOG}"
    )


def ensure_data_dir() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)


def init_db(db_path: Path = DB_PATH) -> None:
    ensure_data_dir()
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                source_file TEXT PRIMARY KEY,
                file_size INTEGER NOT NULL,
                modified_time INTEGER NOT NULL,
                index_version INTEGER NOT NULL DEFAULT 1
            )
            """
        )
        existing_columns = {
            row[1] for row in conn.execute("PRAGMA table_info(documents)").fetchall()
        }
        document_columns = {
            "index_version": "INTEGER NOT NULL DEFAULT 1",
            "embedding_model": f"TEXT NOT NULL DEFAULT '{DEFAULT_LOCAL_EMBED_MODEL}'",
            "chunk_size": f"INTEGER NOT NULL DEFAULT {DEFAULT_CHUNK_SIZE}",
            "chunk_overlap": f"INTEGER NOT NULL DEFAULT {DEFAULT_CHUNK_OVERLAP}",
        }
        for column_name, column_ddl in document_columns.items():
            if column_name not in existing_columns:
                conn.execute(
                    f"ALTER TABLE documents ADD COLUMN {column_name} {column_ddl}"
                )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_file TEXT NOT NULL,
                page_start INTEGER NOT NULL,
                page_end INTEGER NOT NULL,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL,
                embedding TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_chunks_source
            ON chunks(source_file, chunk_index)
            """
        )


def clear_chunks(db_path: Path = DB_PATH) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM chunks")
        conn.execute("DELETE FROM documents")


def delete_document_chunks(source_file: str, db_path: Path = DB_PATH) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute("DELETE FROM chunks WHERE source_file = ?", (source_file,))
        conn.execute("DELETE FROM documents WHERE source_file = ?", (source_file,))


def delete_documents_not_in(
    active_source_files: set[str], db_path: Path = DB_PATH
) -> list[str]:
    existing_states = fetch_document_states(db_path)
    stale_source_files = sorted(set(existing_states) - active_source_files)
    for source_file in stale_source_files:
        delete_document_chunks(source_file, db_path)
    return stale_source_files


def store_chunks(chunks: list[ChunkRecord], db_path: Path = DB_PATH) -> None:
    rows = [
        (
            chunk.source_file,
            chunk.page_start,
            chunk.page_end,
            chunk.chunk_index,
            chunk.content,
            json.dumps(chunk.embedding),
        )
        for chunk in chunks
    ]
    with sqlite3.connect(db_path) as conn:
        conn.executemany(
            """
            INSERT INTO chunks (
                source_file, page_start, page_end, chunk_index, content, embedding
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )


def replace_document_chunks(
    document: DocumentState,
    chunks: list[ChunkRecord],
    db_path: Path = DB_PATH,
) -> None:
    rows = [
        (
            chunk.source_file,
            chunk.page_start,
            chunk.page_end,
            chunk.chunk_index,
            chunk.content,
            json.dumps(chunk.embedding),
        )
        for chunk in chunks
    ]
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "DELETE FROM chunks WHERE source_file = ?",
            (document.source_file,),
        )
        conn.executemany(
            """
            INSERT INTO chunks (
                source_file, page_start, page_end, chunk_index, content, embedding
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        conn.execute(
            """
            INSERT INTO documents (
                source_file,
                file_size,
                modified_time,
                index_version,
                embedding_model,
                chunk_size,
                chunk_overlap
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(source_file) DO UPDATE SET
                file_size = excluded.file_size,
                modified_time = excluded.modified_time,
                index_version = excluded.index_version,
                embedding_model = excluded.embedding_model,
                chunk_size = excluded.chunk_size,
                chunk_overlap = excluded.chunk_overlap
            """,
            (
                document.source_file,
                document.file_size,
                document.modified_time,
                document.index_version,
                document.embedding_model,
                document.chunk_size,
                document.chunk_overlap,
            ),
        )


def upsert_document_state(document: DocumentState, db_path: Path = DB_PATH) -> None:
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO documents (
                source_file,
                file_size,
                modified_time,
                index_version,
                embedding_model,
                chunk_size,
                chunk_overlap
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(source_file) DO UPDATE SET
                file_size = excluded.file_size,
                modified_time = excluded.modified_time,
                index_version = excluded.index_version,
                embedding_model = excluded.embedding_model,
                chunk_size = excluded.chunk_size,
                chunk_overlap = excluded.chunk_overlap
            """,
            (
                document.source_file,
                document.file_size,
                document.modified_time,
                document.index_version,
                document.embedding_model,
                document.chunk_size,
                document.chunk_overlap,
            ),
        )


def fetch_document_states(db_path: Path = DB_PATH) -> dict[str, DocumentState]:
    with sqlite3.connect(db_path) as conn:
        table_exists = conn.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table' AND name = 'documents'
            """
        ).fetchone()
        if not table_exists:
            return {}

        existing_columns = {
            row[1] for row in conn.execute("PRAGMA table_info(documents)").fetchall()
        }
        optional_columns = {
            "index_version": "1",
            "embedding_model": f"'{DEFAULT_LOCAL_EMBED_MODEL}'",
            "chunk_size": str(DEFAULT_CHUNK_SIZE),
            "chunk_overlap": str(DEFAULT_CHUNK_OVERLAP),
        }
        select_columns = ["source_file", "file_size", "modified_time"]
        for column_name, default_value in optional_columns.items():
            if column_name in existing_columns:
                select_columns.append(column_name)
            else:
                select_columns.append(f"{default_value} AS {column_name}")
        rows = conn.execute(
            f"SELECT {', '.join(select_columns)} FROM documents"
        ).fetchall()
    return {
        row[0]: DocumentState(
            source_file=row[0],
            file_size=row[1],
            modified_time=row[2],
            index_version=row[3],
            embedding_model=row[4],
            chunk_size=row[5],
            chunk_overlap=row[6],
        )
        for row in rows
    }


def fetch_all_chunks(db_path: Path = DB_PATH) -> list[ChunkRecord]:
    if not db_path.exists():
        return []
    with sqlite3.connect(db_path) as conn:
        table_exists = conn.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table' AND name = 'chunks'
            """
        ).fetchone()
        if not table_exists:
            return []
        rows = conn.execute(
            """
            SELECT source_file, page_start, page_end, chunk_index, content, embedding
            FROM chunks
            ORDER BY source_file, chunk_index
            """
        ).fetchall()

    return [
        ChunkRecord(
            source_file=row[0],
            page_start=row[1],
            page_end=row[2],
            chunk_index=row[3],
            content=row[4],
            embedding=json.loads(row[5]),
        )
        for row in rows
    ]


def index_signature(db_path: Path = DB_PATH) -> tuple[str, int, int]:
    if not db_path.exists():
        return str(db_path), 0, 0
    stat = db_path.stat()
    return str(db_path), stat.st_mtime_ns, stat.st_size


@lru_cache(maxsize=4)
def fetch_all_chunks_cached(
    db_path_str: str,
    modified_time_ns: int,
    file_size: int,
) -> tuple[ChunkRecord, ...]:
    del modified_time_ns, file_size
    return tuple(fetch_all_chunks(Path(db_path_str)))


def fetch_query_chunks(db_path: Path = DB_PATH) -> list[ChunkRecord]:
    return list(fetch_all_chunks_cached(*index_signature(db_path)))


def index_stats(db_path: Path = DB_PATH) -> dict:
    if not db_path.exists():
        return {
            "db_exists": False,
            "db_path": str(db_path),
            "document_count": 0,
            "chunk_count": 0,
            "sources": [],
        }

    with sqlite3.connect(db_path) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        if "documents" not in tables or "chunks" not in tables:
            return {
                "db_exists": True,
                "db_path": str(db_path),
                "document_count": 0,
                "chunk_count": 0,
                "sources": [],
            }

        chunk_count = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
        chunk_rows = conn.execute(
            """
            SELECT source_file, COUNT(id)
            FROM chunks
            GROUP BY source_file
            ORDER BY source_file
            """
        ).fetchall()
    states = fetch_document_states(db_path)
    chunk_counts = {row[0]: row[1] for row in chunk_rows}

    return {
        "db_exists": True,
        "db_path": str(db_path),
        "document_count": len(states),
        "chunk_count": chunk_count,
        "sources": [
            {
                "source_file": state.source_file,
                "file_size": state.file_size,
                "modified_time": state.modified_time,
                "index_version": state.index_version,
                "embedding_model": state.embedding_model,
                "chunk_size": state.chunk_size,
                "chunk_overlap": state.chunk_overlap,
                "chunks": chunk_counts.get(state.source_file, 0),
            }
            for state in sorted(states.values(), key=lambda item: item.source_file)
        ],
    }


@lru_cache(maxsize=8)
def pdf_to_pages_cached(pdf_path_str: str) -> tuple[str, ...]:
    return tuple(pdf_to_pages(Path(pdf_path_str)))


def pdf_to_pages(pdf_path: Path) -> list[str]:
    command = ["pdftotext", "-layout", "-enc", "UTF-8", str(pdf_path), "-"]
    result = subprocess.run(command, capture_output=True, text=True, check=True)
    raw_text = result.stdout
    pages = raw_text.split("\f")
    return [normalize_text(page) for page in pages if normalize_text(page)]


def normalize_text(text: str) -> str:
    lines = []
    previous_blank = False
    for raw_line in text.splitlines():
        line = re.sub(r"\s+", " ", raw_line.strip())
        if is_page_artifact_line(line):
            continue
        if not line:
            if lines and not previous_blank:
                lines.append("")
            previous_blank = True
            continue
        lines.append(line)
        previous_blank = False
    cleaned = "\n".join(lines)
    return cleaned.strip()


def is_page_artifact_line(line: str) -> bool:
    if not line:
        return False
    if re.fullmatch(r"-\s*\d+\s*-", line):
        return True
    if re.fullmatch(r"\d+\s+Article\s+[IVXLCDM]+", line, flags=re.IGNORECASE):
        return True
    if re.fullmatch(r"Article\s+[IVXLCDM]+\s+\d+", line, flags=re.IGNORECASE):
        return True
    return False


def chunk_pages(
    source_file: str,
    pages: list[str],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[tuple[int, int, int, str]]:
    chunks: list[tuple[int, int, int, str]] = []
    units = structured_chunk_units(source_file, pages)
    chunk_index = 0
    current_context: tuple[str, ...] | None = None
    current_body = ""
    current_start_page = 1
    current_end_page = 1

    def append_chunk(
        page_start: int,
        page_end: int,
        context: tuple[str, ...],
        body: str,
    ) -> None:
        nonlocal chunk_index
        text = render_chunk_text(source_file, context, page_start, page_end, body)
        if text.strip():
            chunks.append((chunk_index, page_start, page_end, text))
            chunk_index += 1

    def flush_current() -> None:
        nonlocal current_body, current_context
        if current_body.strip() and current_context is not None:
            append_chunk(
                current_start_page,
                current_end_page,
                current_context,
                current_body,
            )
        current_body = ""
        current_context = None

    for unit in units:
        unit_text = unit.content.strip()
        if not unit_text:
            continue

        unit_rendered = render_chunk_text(
            source_file,
            unit.context,
            unit.page_start,
            unit.page_end,
            unit_text,
        )
        if len(unit_rendered) > chunk_size:
            flush_current()
            header_size = len(
                render_chunk_text(
                    source_file,
                    unit.context,
                    unit.page_start,
                    unit.page_end,
                    "",
                )
            )
            body_limit = max(400, chunk_size - header_size)
            for part in split_long_text(unit_text, body_limit, overlap):
                append_chunk(unit.page_start, unit.page_end, unit.context, part)
            continue

        if current_context != unit.context:
            flush_current()
            current_context = unit.context
            current_body = unit_text
            current_start_page = unit.page_start
            current_end_page = unit.page_end
            continue

        candidate_body = f"{current_body}\n\n{unit_text}".strip()
        candidate = render_chunk_text(
            source_file,
            unit.context,
            current_start_page,
            unit.page_end,
            candidate_body,
        )
        if len(candidate) <= chunk_size:
            current_body = candidate_body
            current_end_page = unit.page_end
        else:
            flush_current()
            current_context = unit.context
            current_body = unit_text
            current_start_page = unit.page_start
            current_end_page = unit.page_end

    flush_current()
    return chunks


def structured_chunk_units(source_file: str, pages: list[str]) -> list[ChunkUnit]:
    units: list[ChunkUnit] = []
    active_major = ""
    active_section = ""
    active_subsection = ""

    for page_number, page_text in enumerate(pages, start=1):
        paragraph_lines: list[str] = []

        def current_context() -> tuple[str, ...]:
            return tuple(
                item for item in (active_major, active_section, active_subsection) if item
            )

        def flush_paragraph() -> None:
            if not paragraph_lines:
                return
            content = "\n".join(paragraph_lines).strip()
            paragraph_lines.clear()
            if content and not is_redundant_heading_unit(
                source_file,
                content,
                current_context(),
            ):
                units.append(
                    ChunkUnit(
                        page_start=page_number,
                        page_end=page_number,
                        context=current_context(),
                        content=content,
                    )
                )

        for raw_line in page_text.splitlines():
            line = raw_line.strip()
            if not line:
                flush_paragraph()
                continue

            heading_kind = classify_structural_heading(source_file, line)
            if heading_kind:
                flush_paragraph()
                if heading_kind == "major":
                    active_major = line
                    active_section = ""
                    active_subsection = ""
                elif heading_kind == "section":
                    active_section = line
                    active_subsection = ""
                elif heading_kind == "subsection":
                    active_subsection = line
                paragraph_lines.append(line)
                continue

            if paragraph_lines and starts_new_paragraph(line):
                flush_paragraph()
            paragraph_lines.append(line)

        flush_paragraph()

    return units


def classify_structural_heading(source_file: str, line: str) -> str | None:
    source = source_file.lower()
    if re.match(r"^RULE NO\.\s*\d+[A-Z]?[—-]", line, flags=re.IGNORECASE):
        return "major"
    if re.match(r"^Section\s+[IVXLCDM]+[—-]", line, flags=re.IGNORECASE):
        return "section"
    if "cba" in source:
        if re.fullmatch(r"ARTICLE\s+[IVXLCDM]+", line, flags=re.IGNORECASE):
            return "major"
        if re.match(r"^Section\s+\d+[A-Za-z0-9().-]*\.\s+\S", line):
            return "section"
    if "rules" in source or "playing" in source:
        if re.match(r"^[A-Z]\.\s+\S", line) and len(line) <= 80:
            return "subsection"
    if re.fullmatch(r"[A-Z][A-Z0-9 ,.'()/&-]{8,}", line) and len(line) <= 90:
        return "section" if "cba" in source else "major"
    return None


def is_redundant_heading_unit(
    source_file: str,
    content: str,
    context: tuple[str, ...],
) -> bool:
    normalized = content.strip().lower()
    if not normalized or len(content) > 140 or "\n" in content:
        return False
    if normalized in {item.lower() for item in context}:
        return True
    document_title = document_title_for_source(source_file).lower()
    return normalized in {
        document_title,
        "official rules",
        "definitions",
    }


def starts_new_paragraph(line: str) -> bool:
    return bool(
        re.match(r"^\([a-z]{1,2}\)\s+\S", line)
        or re.match(r"^\([0-9]+\)\s+\S", line)
        or re.match(r"^[a-z]\.\s+\S", line)
        or re.match(r"^[ivxlcdm]+\.\s+\S", line, flags=re.IGNORECASE)
        or line.startswith("EXCEPTION:")
        or line.startswith("EXCEPTIONS:")
    )


def render_chunk_text(
    source_file: str,
    context: tuple[str, ...],
    page_start: int,
    page_end: int,
    body: str,
) -> str:
    page_label = f"{page_start}" if page_start == page_end else f"{page_start}-{page_end}"
    header = [
        f"Document: {document_title_for_source(source_file)}",
        *(f"Section: {item}" for item in context),
        f"Pages: {page_label}",
    ]
    content = body.strip()
    if content:
        return "\n".join(header) + "\n\n" + content
    return "\n".join(header)


def document_title_for_source(source_file: str) -> str:
    lowered = source_file.lower()
    if "cba" in lowered:
        return "NBA Collective Bargaining Agreement"
    if "rules" in lowered or "playing" in lowered:
        return "Official NBA Playing Rules"
    return Path(source_file).stem.replace("_", " ").replace("-", " ")


def natural_chunk_end(text: str, start: int, limit: int) -> int:
    end = min(start + limit, len(text))
    if end >= len(text):
        return len(text)
    min_end = min(len(text), start + max(180, int(limit * 0.55)))
    best = -1
    best_len = 0
    for pattern in ("\n\n", "\n", ". ", "; ", ": ", ") "):
        position = text.rfind(pattern, min_end, end)
        if position > best:
            best = position
            best_len = len(pattern)
    if best != -1:
        return best + best_len
    space = text.rfind(" ", min_end, end)
    if space != -1:
        return space + 1
    return end


def natural_overlap_start(text: str, preferred_start: int, end: int) -> int:
    if preferred_start <= 0:
        return 0
    search_end = min(end, preferred_start + 180)
    for pattern in ("\n\n", "\n", ". ", "; ", ": ", " "):
        position = text.find(pattern, preferred_start, search_end)
        if position != -1:
            return position + len(pattern)
    return preferred_start


def split_long_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = natural_chunk_end(text, start, chunk_size)
        chunks.append(text[start:end].strip())
        if end == len(text):
            break
        preferred_start = max(0, end - overlap)
        next_start = natural_overlap_start(text, preferred_start, end)
        if next_start <= start:
            next_start = end
        start = next_start
    return [chunk for chunk in chunks if chunk]


def ollama_request(path: str, payload: dict) -> dict:
    if not ollama_is_available():
        start_ollama_server()

    body = json.dumps(payload).encode("utf-8")
    request = Request(
        f"{OLLAMA_HOST}{path}",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request) as response:
            return json.load(response)
    except HTTPError as exc:
        message = exc.read().decode("utf-8", errors="ignore")
        if "model" in message.lower():
            requested_model = str(payload.get("model") or DEFAULT_LOCAL_EMBED_MODEL)
            raise RagError(
                "Ollama no encuentra el modelo solicitado. "
                f"Si falta, ejecuta: ollama pull {requested_model}"
            ) from exc
        raise RagError(f"Error HTTP de Ollama: {exc.code} {exc.reason}") from exc
    except URLError as exc:
        raise RagError(
            f"No se pudo conectar con Ollama en {OLLAMA_HOST}"
        ) from exc


def ollama_stream(path: str, payload: dict) -> Iterator[dict]:
    if not ollama_is_available():
        start_ollama_server()

    body = json.dumps(payload).encode("utf-8")
    request = Request(
        f"{OLLAMA_HOST}{path}",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request) as response:
            for raw_line in response:
                line = raw_line.decode("utf-8").strip()
                if line:
                    yield json.loads(line)
    except HTTPError as exc:
        message = exc.read().decode("utf-8", errors="ignore")
        raise RagError(f"Error HTTP de Ollama: {exc.code} {exc.reason}. {message}") from exc
    except URLError as exc:
        raise RagError(f"No se pudo conectar con Ollama en {OLLAMA_HOST}") from exc


def embed_texts(
    texts: list[str],
    model: str = DEFAULT_EMBED_MODEL,
    task_type: str | None = None,
    titles: list[str | None] | None = None,
    normalize: bool = True,
) -> list[list[float]]:
    if not texts:
        return []
    if titles is not None and len(titles) != len(texts):
        raise RagError(
            "El numero de titulos de embeddings no coincide con el numero de textos."
        )
    resolved_model = resolve_embedding_model(model)
    if is_google_embedding_model(resolved_model):
        embeddings = google_embed_texts(
            texts,
            model=resolved_model,
            task_type=task_type,
            titles=titles,
        )
        return [normalize_embedding(vec) for vec in embeddings] if normalize else embeddings

    local_texts = build_local_embedding_inputs(texts, titles, task_type)
    input_value: str | list[str] = local_texts[0] if len(local_texts) == 1 else local_texts
    data = ollama_request("/api/embed", {"model": resolved_model, "input": input_value})
    embeddings = data.get("embeddings", [])
    if not embeddings and "embedding" in data:
        embeddings = [data["embedding"]]
    if not embeddings:
        raise RagError("Ollama no devolvio embeddings.")
    if len(embeddings) != len(texts):
        raise RagError(
            "Ollama devolvio un numero inesperado de embeddings "
            f"({len(embeddings)} para {len(texts)} textos)."
        )
    return [normalize_embedding(vec) for vec in embeddings] if normalize else embeddings


def embed_text(
    text: str,
    model: str = DEFAULT_EMBED_MODEL,
    task_type: str | None = None,
    title: str | None = None,
    normalize: bool = True,
) -> list[float]:
    return embed_texts(
        [text],
        model=model,
        task_type=task_type,
        titles=[title] if title else None,
        normalize=normalize,
    )[0]


def build_local_embedding_inputs(
    texts: list[str],
    titles: list[str | None] | None,
    task_type: str | None,
) -> list[str]:
    if task_type != "RETRIEVAL_DOCUMENT" or titles is None:
        return texts
    enriched = []
    for text, title in zip(texts, titles):
        clean_title = (title or "").strip()
        if clean_title:
            enriched.append(f"Title: {clean_title}\n\n{text}")
        else:
            enriched.append(text)
    return enriched


def is_google_embedding_model(model: str) -> bool:
    candidate = model.strip()
    if not candidate or is_auto_embedding_model(candidate):
        return False
    if candidate.startswith(GOOGLE_EMBED_PREFIX) or candidate.startswith("models/"):
        return True
    normalized = normalize_google_embedding_model(candidate)
    return normalized in GOOGLE_EMBEDDING_MODELS


def normalize_google_embedding_model(model: str) -> str:
    normalized = model.strip()
    if normalized.startswith(GOOGLE_EMBED_PREFIX):
        normalized = normalized.removeprefix(GOOGLE_EMBED_PREFIX)
    if normalized.startswith("models/"):
        normalized = normalized.removeprefix("models/")
    return normalized


def google_embed_texts(
    texts: list[str],
    model: str,
    task_type: str | None = None,
    titles: list[str | None] | None = None,
) -> list[list[float]]:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RagError(
            "Falta GEMINI_API_KEY para usar embeddings de Google. "
            "Define la variable y reindexa con el mismo modelo."
        )

    model_id = normalize_google_embedding_model(model)
    requests = []
    for index, text in enumerate(texts):
        item = {
            "model": f"models/{model_id}",
            "content": {"parts": [{"text": text}]},
        }
        if task_type:
            item["taskType"] = task_type
        if task_type == "RETRIEVAL_DOCUMENT" and titles:
            title = (titles[index] or "").strip()
            if title:
                item["title"] = title
        requests.append(item)

    body = json.dumps({"requests": requests}).encode("utf-8")
    request = Request(
        f"{GEMINI_API_BASE}/models/{model_id}:batchEmbedContents",
        data=body,
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    try:
        with urlopen(request) as response:
            data = json.load(response)
    except HTTPError as exc:
        message = exc.read().decode("utf-8", errors="ignore")
        raise RagError(
            f"Error HTTP de Gemini embeddings: {exc.code} {exc.reason}. {message}"
        ) from exc
    except URLError as exc:
        raise RagError("No se pudo conectar con Gemini embeddings.") from exc

    embeddings = data.get("embeddings", [])
    values = [
        [float(value) for value in embedding.get("values")]
        for embedding in embeddings
        if isinstance(embedding, dict) and isinstance(embedding.get("values"), list)
    ]
    if len(values) != len(texts):
        raise RagError(
            "Gemini devolvio un numero inesperado de embeddings "
            f"({len(values)} para {len(texts)} textos)."
        )
    return values


def retrieve_context(
    question: str,
    top_k: int = 5,
    source: str = "auto",
    embedding_model: str = DEFAULT_EMBED_MODEL,
    max_chunk_chars: int = 450,
    db_path: Path = DB_PATH,
    use_cache: bool = True,
    use_mmr: bool = DEFAULT_USE_MMR,
    mmr_lambda: float = DEFAULT_MMR_LAMBDA,
    preselect_candidates: int = DEFAULT_PRESELECT_CANDIDATES,
    enable_llm_rerank: bool = DEFAULT_ENABLE_LLM_RERANK,
    rerank_candidates: int = DEFAULT_RERANK_CANDIDATES,
    rerank_model: str | None = None,
    vector_backend: str = DEFAULT_VECTOR_BACKEND,
) -> RetrievalResult:
    if top_k <= 0:
        raise RagError("top_k debe ser mayor que cero.")
    if max_chunk_chars <= 0:
        raise RagError("max_chunk_chars debe ser mayor que cero.")
    if source not in {"auto", "rules", "cba"}:
        raise RagError("source debe ser auto, rules o cba.")
    if not (0.0 <= mmr_lambda <= 1.0):
        raise RagError("mmr_lambda debe estar entre 0.0 y 1.0.")
    if preselect_candidates <= 0:
        raise RagError("preselect_candidates debe ser mayor que cero.")
    if rerank_candidates <= 0:
        raise RagError("rerank_candidates debe ser mayor que cero.")

    resolved_backend = resolve_vector_backend(vector_backend)
    source_preference = detect_source_preference(question) if source == "auto" else source
    retrieval_question = build_retrieval_query(question, source_preference)
    definition_context = find_definition_context(
        question=question,
        source_preference=source_preference,
        max_chars=max(max_chunk_chars * 2, 700),
    )
    target = extract_definition_target(question)
    target_variants = definition_target_variants(target, source_preference) if target else []
    if (
        definition_context
        and is_glossary_context(definition_context)
        and should_answer_from_glossary_only(question)
    ):
        total_chunks = 0
        if resolved_backend == "qdrant":
            if not qdrant_is_available():
                raise RagError(
                    f"Qdrant no está disponible en {QDRANT_URL}. "
                    "Arráncalo o usa vector_backend=sqlite."
                )
            resolved_embedding_model = resolve_embedding_model(embedding_model, prefer_indexed=False)
            total_chunks = qdrant_count(embedding_model=resolved_embedding_model)
        else:
            chunks = fetch_query_chunks(db_path) if use_cache else fetch_all_chunks(db_path)
            total_chunks = len(chunks)
        return RetrievalResult(
            source_preference=source_preference,
            retrieval_question=retrieval_question,
            contexts=[definition_context],
            total_chunks=total_chunks,
        )

    if resolved_backend == "qdrant":
        if not qdrant_is_available():
            raise RagError(
                f"Qdrant no está disponible en {QDRANT_URL}. "
                "Arráncalo o usa vector_backend=sqlite."
            )
        resolved_embedding_model = resolve_embedding_model(embedding_model, prefer_indexed=False)
    else:
        resolved_embedding_model = resolve_embedding_model(
            embedding_model,
            db_path=db_path,
            prefer_indexed=True,
        )
        ensure_embedding_model_matches_index(resolved_embedding_model, db_path)

    vector_search_question = translate_to_english_for_retrieval(retrieval_question)
    question_embedding = embed_text(
        vector_search_question,
        model=resolved_embedding_model,
        task_type="RETRIEVAL_QUERY",
    )
    if resolved_backend == "qdrant":
        candidates = qdrant_search_candidates(
            question_embedding=question_embedding,
            limit=max(top_k, preselect_candidates),
            source_preference=source_preference,
            embedding_model=resolved_embedding_model,
        )
        total_chunks = qdrant_count(embedding_model=resolved_embedding_model)
        selected = rank_chunks(
            question=retrieval_question,
            question_embedding=question_embedding,
            chunks=candidates,
            top_k=top_k,
            source_preference=source_preference,
            use_mmr=use_mmr,
            mmr_lambda=mmr_lambda,
            preselect_candidates=min(preselect_candidates, len(candidates)) or 1,
        )
    else:
        chunks = fetch_query_chunks(db_path) if use_cache else fetch_all_chunks(db_path)
        if not chunks:
            raise RagError("No hay chunks indexados. Ejecuta primero scripts/ingest_docs.py.")
        total_chunks = len(chunks)
        selected = rank_chunks(
            question=retrieval_question,
            question_embedding=question_embedding,
            chunks=chunks,
            top_k=top_k,
            source_preference=source_preference,
            use_mmr=use_mmr,
            mmr_lambda=mmr_lambda,
            preselect_candidates=preselect_candidates,
        )

    if enable_llm_rerank and selected and not (definition_context and is_glossary_context(definition_context)):
        selected = rerank_chunks_with_llm(
            question=question,
            retrieval_question=retrieval_question,
            chunks=selected,
            max_chunk_chars=max_chunk_chars,
            model=rerank_model or DEFAULT_CHAT_MODEL,
            candidate_limit=min(rerank_candidates, len(selected)),
        )

    if definition_context and not is_glossary_context(definition_context):
        selected = [definition_context, *selected]
    elif (
        definition_context
        and is_glossary_context(definition_context)
        and not any(chunk_mentions_any_variant(chunk, target_variants) for chunk in selected)
    ):
        selected = [definition_context, *selected]

    deduped_selected = []
    for chunk in selected:
        if any(chunks_too_similar(chunk, existing) for existing in deduped_selected):
            continue
        deduped_selected.append(chunk)

    return RetrievalResult(
        source_preference=source_preference,
        retrieval_question=retrieval_question,
        contexts=deduped_selected[:top_k],
        total_chunks=total_chunks,
    )


def ensure_embedding_model_matches_index(
    embedding_model: str,
    db_path: Path = DB_PATH,
) -> None:
    states = fetch_document_states(db_path)
    if not states:
        return

    indexed_models = {
        normalize_model_identity(state.embedding_model)
        for state in states.values()
    }
    selected_model = normalize_model_identity(
        resolve_embedding_model(
            embedding_model,
            db_path=db_path,
            prefer_indexed=True,
        )
    )
    if indexed_models == {selected_model}:
        return

    indexed_label = ", ".join(sorted(indexed_models))
    raise RagError(
        "El indice esta creado con embeddings "
        f"{indexed_label}, pero la consulta usa {selected_model}. "
        "Reindexa antes de cambiar el modelo: "
        f"python3 scripts/ingest_docs.py --reset --embedding-model {embedding_model}"
    )


def normalize_model_identity(model: str) -> str:
    normalized = model.strip()
    if is_auto_embedding_model(normalized):
        return normalized.lower()
    if is_google_embedding_model(normalized):
        return f"{GOOGLE_EMBED_PREFIX}{normalize_google_embedding_model(normalized)}"
    return normalized.removesuffix(":latest")


def answer_with_context(
    question: str,
    contexts: list[ChunkRecord],
    model: str = DEFAULT_CHAT_MODEL,
    max_chunk_chars: int = 450,
    retrieval_question: str | None = None,
) -> str:
    context_blocks = []
    for idx, chunk in enumerate(contexts, start=1):
        context_blocks.append(
            f"[Fuente {idx}] {chunk.source_file}, paginas {chunk.page_start}-{chunk.page_end}\n"
            f"{compress_chunk_for_question(question, chunk.content, max_chunk_chars)}"
        )

    prompt = build_answer_prompt(question, context_blocks, retrieval_question)
    data = ollama_request(
        "/api/generate",
        {"model": model, "prompt": prompt, "stream": False, "options": FAST_GENERATION_OPTIONS},
    )
    return ensure_source_citations(data["response"].strip(), len(contexts))


def answer_with_context_stream(
    question: str,
    contexts: list[ChunkRecord],
    model: str = DEFAULT_CHAT_MODEL,
    max_chunk_chars: int = 450,
    retrieval_question: str | None = None,
) -> Iterator[str]:
    context_blocks = []
    for idx, chunk in enumerate(contexts, start=1):
        context_blocks.append(
            f"[Fuente {idx}] {chunk.source_file}, paginas {chunk.page_start}-{chunk.page_end}\n"
            f"{compress_chunk_for_question(question, chunk.content, max_chunk_chars)}"
        )

    prompt = build_answer_prompt(question, context_blocks, retrieval_question)
    answer_parts = []
    for payload in ollama_stream(
        "/api/generate",
        {"model": model, "prompt": prompt, "stream": True, "options": FAST_GENERATION_OPTIONS},
    ):
        token = payload.get("response", "")
        if token:
            answer_parts.append(token)
            yield token
    suffix = citation_suffix_if_missing("".join(answer_parts), len(contexts))
    if suffix:
        yield suffix


def ensure_source_citations(answer: str, source_count: int) -> str:
    suffix = citation_suffix_if_missing(answer, source_count)
    if not suffix:
        return answer
    return f"{answer}{suffix}".strip()


def citation_suffix_if_missing(answer: str, source_count: int) -> str:
    if source_count <= 0 or re.search(r"\[Fuente\s+\d+\]", answer, flags=re.IGNORECASE):
        return ""
    return "\n\nFuentes: [Fuente 1]"


def build_answer_prompt(
    question: str,
    context_blocks: list[str],
    retrieval_question: str | None = None,
) -> str:
    language_instruction = (
        "Responde en espanol. "
        if looks_like_spanish(question)
        else "Answer in the same language as the question. "
    )
    normalization_note = ""
    if retrieval_question and retrieval_question.strip() != question.strip():
        normalization_note = (
            f"Consulta normalizada para recuperar contexto: {retrieval_question}\n\n"
        )
    equivalence_note = build_equivalence_note(question)
    context_prefix = ""
    if equivalence_note:
        context_prefix = f"Nota de normalizacion: {equivalence_note.strip()}\n\n"
    return (
        "Eres un experto árbitro de la NBA y analista de datos. Vas a responder preguntas basándote SOLO en el contexto proporcionado (que está en inglés). "
        "Debes responder siempre en un español natural y usar la terminología oficial de baloncesto en España "
        "(ej: 'free throw' es 'tiro libre', 'traveling' es 'pasos', 'salary cap' es 'límite salarial'). "
        "Usa el sentido común baloncestístico para interpretar las reglas (ej: un triple vale 3 puntos por defecto, aunque el máximo en la jugada sean 4 por una falta). "
        "Si el contexto contiene información de diferentes reglas, separa tu respuesta indicando a qué situación específica se aplica cada una. "
        "Adapta la longitud de tu respuesta a la pregunta: si es directa (ej. un número o regla concreta), responde de forma muy breve y al grano. Si se pide una comparación o explicación detallada, puedes extenderte más. En cualquier caso, no repitas la misma idea varias veces ni alucines información. "
        "Formatea tu respuesta utilizando Markdown (.md) para que sea estructurada y fácil de leer (usa negritas, listas o viñetas según convenga). "
        "Responde solo con base en el contexto proporcionado. "
        "Si la respuesta no aparece claramente en el contexto documental recuperado, dilo de forma explicita, "
        "pero aprovecha el glosario si aparece como contexto base. "
        f"{language_instruction}"
        "No pidas al usuario consultar fuentes externas y no digas que no tienes acceso a informacion "
        "si ya hay contexto proporcionado. "
        "Si la pregunta usa un termino en espanol y el contexto usa el equivalente en ingles, "
        "tratalos como el mismo concepto. "
        "No exijas coincidencia literal entre las palabras de la pregunta y las del contexto. "
        "Si el contexto contiene el termino equivalente o describe la misma regla, eso cuenta "
        "como evidencia explicita suficiente para responder. "
        "No digas que falta informacion solo porque el documento use un termino equivalente. "
        "Si hay una fuente llamada Glosario del asistente, usala para definir el termino, "
        "pero prioriza los PDFs cuando la pregunta diga que dice el CBA, las reglas o los documentos. "
        "Cita las fuentes usadas junto a cada afirmacion relevante o al final de cada parrafo "
        "con el formato [Fuente N]. "
        "Usa todas las fuentes que realmente respalden la respuesta y no cites una fuente "
        "que no respalde la frase. "
        "No cites solo [Fuente 1] si otra fuente contiene evidencia necesaria. "
        "Termina siempre con una linea de fuentes usadas usando exactamente el formato "
        "Fuentes: [Fuente 1], [Fuente 2].\n\n"
        f"{normalization_note}{equivalence_note}"
        f"Contexto:\n\n{context_prefix}{'\n\n'.join(context_blocks)}\n\n"
        f"Pregunta original: {question}\n"
        f"Pregunta normalizada: {retrieval_question or question}"
    )


def looks_like_spanish(text: str) -> bool:
    lowered = text.lower()
    markers = ("¿", "qué", "que ", "cuál", "regla", "pasos", "falta", "salario")
    return any(marker in lowered for marker in markers)


def translate_to_english_for_retrieval(text: str, model: str = DEFAULT_CHAT_MODEL) -> str:
    if not looks_like_spanish(text):
        return text
    prompt = (
        "Translate the following basketball-related text to English. "
        "Return ONLY the English translation, without any explanations, quotes, or additional text. "
        f"Text to translate: {text}"
    )
    try:
        data = ollama_request(
            "/api/generate",
            {"model": model, "prompt": prompt, "stream": False, "options": FAST_GENERATION_OPTIONS},
        )
        translated = data.get("response", "").strip()
        if translated:
            return translated
    except Exception:
        pass
    return text


def build_equivalence_note(question: str) -> str:
    source_preference = detect_source_preference(question)
    target = extract_definition_target(question)
    lowered = question.lower()
    extra_notes = []
    if "luxury tax" in lowered or "impuesto de lujo" in lowered:
        extra_notes.append(
            "En el CBA, interpreta 'luxury tax' como el sistema descrito mediante "
            "'Tax Level', 'tax' y la obligacion de pagar tax cuando Team Salary "
            "exceeds the Tax Level."
        )
    if not target:
        if not extra_notes:
            return ""
        return "Equivalencia terminologica obligatoria para esta pregunta: " + " ".join(extra_notes) + "\n\n"
    variants = definition_target_variants(target, source_preference)
    normalized_target = sanitize_definition_target(target)
    alternate_variants = [variant for variant in variants if variant.lower() != normalized_target.lower()]
    if not alternate_variants and not extra_notes:
        return ""
    joined = ", ".join(alternate_variants[:4])
    note_parts = []
    if joined:
        note_parts.append(
            f"trata '{normalized_target}' y {joined} como el mismo concepto en el documento. "
            f"Si el contexto habla de {joined}, responde la pregunta sobre '{normalized_target}'."
        )
    note_parts.extend(extra_notes)
    return "Equivalencia terminologica obligatoria para esta pregunta: " + " ".join(note_parts) + "\n\n"


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def normalize_embedding(vec: list[float]) -> list[float]:
    """Normaliza un embedding a norma L2=1 para dot-product ~ cosine."""
    if not vec:
        return vec
    norm = math.sqrt(sum(value * value for value in vec))
    if norm == 0.0:
        return vec
    return [value / norm for value in vec]


def dot_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Similitud por producto escalar; asume vectores ya normalizados."""
    if not vec_a or not vec_b:
        return 0.0
    return sum(a * b for a, b in zip(vec_a, vec_b))


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z0-9]+", text.lower())


def informative_tokens(text: str) -> set[str]:
    return {token for token in tokenize(text) if token not in STOPWORDS and len(token) > 2}


def compress_chunk_for_question(question: str, content: str, max_chars: int) -> str:
    compact = content.replace("\n", " ").strip()
    if len(compact) <= max_chars:
        return compact

    lowered_content = compact.lower()
    target = extract_definition_target(question)
    if target:
        definition_patterns = definition_patterns_for_question(
            question, detect_source_preference(question)
        )
        for pattern in definition_patterns:
            position = lowered_content.find(pattern.lower())
            if position != -1:
                start = position
                end = min(len(compact), position + max_chars)
                snippet = compact[start:end].strip()
                if start > 0:
                    snippet = "..." + snippet
                if end < len(compact):
                    snippet = snippet + "..."
                return snippet

    question_tokens = sorted(informative_tokens(question), key=len, reverse=True)

    for token in question_tokens:
        position = lowered_content.find(token.lower())
        if position != -1:
            start = max(0, position - (max_chars // 2))
            end = min(len(compact), start + max_chars)
            snippet = compact[start:end].strip()
            if start > 0:
                snippet = "..." + snippet
            if end < len(compact):
                snippet = snippet + "..."
            return snippet

    return compact[:max_chars].strip() + "..."


def find_definition_context(
    question: str,
    source_preference: str | None = None,
    max_chars: int = 900,
) -> ChunkRecord | None:
    target = extract_definition_target(question)
    if not target:
        return None
    target_variants = definition_target_variants(target, source_preference)

    candidate_pdfs = list(candidate_source_files(source_preference))
    if not candidate_pdfs:
        candidate_pdfs = sorted(DOCS_DIR.glob("*.pdf"))

    best_match: tuple[float, ChunkRecord] | None = None
    for pdf_path in candidate_pdfs:
        pages = pdf_to_pages_cached(str(pdf_path))
        for page_index, page_text in enumerate(pages):
            window_text, score, page_end = definition_window_for_variants(
                target_variants=target_variants,
                pages=pages,
                page_index=page_index,
                max_chars=max_chars,
            )
            if not window_text or score < 5.0:
                continue
            record = ChunkRecord(
                source_file=pdf_path.name,
                page_start=page_index + 1,
                page_end=page_end,
                chunk_index=-1,
                content=window_text,
                embedding=[],
            )
            if best_match is None or score > best_match[0]:
                best_match = (score, record)

    if best_match is None:
        return glossary_definition_context(target_variants)
    return best_match[1]


def glossary_definition_context(target_variants: list[str]) -> ChunkRecord | None:
    for variant in target_variants:
        normalized = variant.lower().strip()
        content = DOMAIN_GLOSSARY.get(normalized)
        if content:
            return ChunkRecord(
                source_file="Glosario del asistente",
                page_start=1,
                page_end=1,
                chunk_index=-1,
                content=content,
                embedding=[],
            )
    return None


def is_glossary_context(chunk: ChunkRecord) -> bool:
    return chunk.source_file == "Glosario del asistente"


def chunk_mentions_any_variant(chunk: ChunkRecord, variants: list[str]) -> bool:
    lowered = chunk.content.lower()
    return any(variant.lower() in lowered for variant in variants if variant.strip())


def should_answer_from_glossary_only(question: str) -> bool:
    lowered = question.lower().strip()
    document_intent_terms = (
        "que dice",
        "qué dice",
        "segun",
        "según",
        "cba",
        "documento",
        "documentos",
        "regla",
        "reglas",
        "aplica",
        "aplican",
        "oficial",
        "official",
        "rules",
        "under",
        "according",
        "aparece",
    )
    if any(term in lowered for term in document_intent_terms):
        return False
    definition_starts = (
        "que es ",
        "qué es ",
        "que significa ",
        "qué significa ",
        "what is ",
        "what does ",
        "define ",
        "defineme ",
        "defíneme ",
    )
    return any(lowered.startswith(prefix) for prefix in definition_starts)


def candidate_source_files(source_preference: str | None) -> Iterator[Path]:
    pdf_files = sorted(DOCS_DIR.glob("*.pdf"))
    for pdf_path in pdf_files:
        name = pdf_path.name.lower()
        if source_preference == "cba" and "cba" in name:
            yield pdf_path
        elif source_preference == "rules" and ("playing-rules" in name or "rules" in name):
            yield pdf_path
        elif source_preference is None:
            yield pdf_path


def definition_window_for_variants(
    target_variants: list[str],
    pages: tuple[str, ...],
    page_index: int,
    max_chars: int,
) -> tuple[str | None, float, int]:
    page_text = pages[page_index]
    combined = page_text
    page_end = page_index + 1
    if page_index + 1 < len(pages):
        combined = f"{page_text}\n\n{pages[page_index + 1]}"
        page_end = page_index + 2

    lowered = combined.lower()
    best_position = -1
    best_score = 0.0

    for variant in target_variants:
        for pattern in definition_patterns_for_target(variant):
            position = lowered.find(pattern.lower())
            if position != -1 and best_score < 8.0:
                best_position = position
                best_score = 8.0

        target_tokens = [token for token in tokenize(variant) if token not in STOPWORDS]
        phrase_position = lowered.find(variant.lower())
        if phrase_position != -1:
            vicinity = lowered[max(0, phrase_position - 80): phrase_position + 180]
            score = 3.5
            if "referred to as" in vicinity:
                score += 2.0
            if variant.lower() in {"luxury tax", "tax", "tax level"} and "required to pay a tax" in vicinity:
                score += 4.0
            if variant.lower() in {"luxury tax", "tax", "tax level"} and "exceeds the tax level" in vicinity:
                score += 2.0
            if '"' in vicinity or "“" in vicinity or "”" in vicinity:
                score += 1.0
            if score > best_score:
                best_position = phrase_position
                best_score = score

        if target_tokens:
            token_positions = [lowered.find(token) for token in target_tokens]
            if all(position != -1 for position in token_positions) and best_score < 2.0:
                best_position = min(token_positions)
                best_score = 2.0

    if best_position == -1 or best_score <= 0:
        return None, 0.0, page_end

    if best_score >= 8.0:
        start = best_position
    else:
        start = max(0, best_position - 140)
    end = min(len(combined), best_position + max_chars)
    snippet = combined[start:end].strip()
    if start > 0:
        snippet = "..." + snippet
    if end < len(combined):
        snippet = snippet + "..."
    return snippet, best_score, page_end


def detect_source_preference(question: str) -> str | None:
    lowered = question.lower()
    if any(term in lowered for term in RULES_HINT_TERMS):
        return "rules"
    if any(term in lowered for term in CBA_HINT_TERMS):
        return "cba"
    return None


def build_retrieval_query(question: str, source_preference: str | None = None) -> str:
    expanded_terms: list[str] = []
    lowered = question.lower()

    for term, aliases in RETRIEVAL_TERM_ALIASES.items():
        if term in lowered:
            expanded_terms.extend(aliases)

    target = extract_definition_target(question)
    if target:
        expanded_terms.extend(definition_target_variants(target, source_preference))

    seen: set[str] = set()
    deduped_terms: list[str] = []
    for term in expanded_terms:
        normalized = term.lower().strip()
        if normalized and normalized not in lowered and normalized not in seen:
            seen.add(normalized)
            deduped_terms.append(term)

    if not deduped_terms:
        return question
    return f"{question} {' '.join(deduped_terms)}"


def source_matches(chunk: ChunkRecord, source_preference: str | None) -> bool:
    if source_preference == "rules":
        return "playing-rules" in chunk.source_file.lower() or "rules" in chunk.source_file.lower()
    if source_preference == "cba":
        return "cba" in chunk.source_file.lower()
    return True


def lexical_overlap_score(question: str, content: str) -> float:
    question_tokens = informative_tokens(question)
    content_tokens = informative_tokens(content)
    if not question_tokens or not content_tokens:
        return 0.0
    shared = question_tokens & content_tokens
    exact_phrase_bonus = 0.0
    lowered_question = question.lower()
    lowered_content = content.lower()
    for phrase in (
        "traveling violation",
        "travelling violation",
        "pivot foot",
        "double dribble",
        "salary cap",
        "luxury tax",
        "tax level",
        "required to pay a tax",
        "team salary exceeds the tax level",
        "maximum allowable team salary",
        "coach's challenge",
        "instant replay review",
        "qualifying offer",
        "restricted free agent",
        "play-in",
        "in-season tournament",
        "nba cup",
    ):
        if phrase in lowered_question and phrase in lowered_content:
            exact_phrase_bonus += 1.0

    term_bonus = 0.0
    for term in question_tokens:
        if term in lowered_content:
            term_bonus += 0.2

    return (len(shared) / len(question_tokens)) + exact_phrase_bonus + term_bonus


def extract_definition_target(question: str) -> str | None:
    patterns = [
        r"¿?\s*what are (?:the )?(.+?)\??$",
        r"¿?\s*what is (?:the )?(.+?)\??$",
        r"¿?\s*what is (?:an?|the )?(.+?)\??$",
        r"¿?\s*what does (?:the )?(.+?) mean\??$",
        r"¿?\s*according to (?:the )?cba, what are (?:the )?(.+?)\??$",
        r"¿?\s*according to (?:the )?cba, what is (?:the )?(.+?)\??$",
        r"¿?\s*according to (?:the )?nba playing rules, what is (?:the )?(.+?)\??$",
        r"¿?\s*qu[eé]\s+son\s+(.+?)\??$",
        r"¿?\s*qu[eé]\s+es\s+(.+?)\??$",
        r"¿?\s*qu[eé]\s+significa\s+(.+?)\??$",
        r"¿?\s*cu[aá]l\s+es\s+(.+?)\??$",
        r"what are (?:the )?(.+?)\??$",
        r"what is (?:the )?(.+?)\??$",
        r"what is (?:an?|the )?(.+?)\??$",
        r"what does (?:the )?(.+?) mean\??$",
        r"according to (?:the )?cba, what are (?:the )?(.+?)\??$",
        r"according to (?:the )?cba, what is (?:the )?(.+?)\??$",
        r"according to (?:the )?nba playing rules, what is (?:the )?(.+?)\??$",
        r"que son (.+?)\??$",
        r"que es (.+?)\??$",
        r"que significa (.+?)\??$",
    ]
    lowered = question.lower().strip()
    for pattern in patterns:
        match = re.search(pattern, lowered)
        if match:
            target = sanitize_definition_target(match.group(1))
            if target:
                return target

    # Fallback for free-form prompts like:
    # "Que dice el CBA sobre el salary cap?" or "Hablame del draft".
    explicit_terms: set[str] = (
        set(CBA_DEFINITION_ALIASES)
        | set(RULES_DEFINITION_ALIASES)
        | set(DOMAIN_GLOSSARY)
        | set(DOMAIN_GLOSSARY_ALIASES)
    )
    for aliases in CBA_DEFINITION_ALIASES.values():
        explicit_terms.update(alias.lower() for alias in aliases)
    for aliases in RULES_DEFINITION_ALIASES.values():
        explicit_terms.update(alias.lower() for alias in aliases)
    for aliases in DOMAIN_GLOSSARY_ALIASES.values():
        explicit_terms.update(alias.lower() for alias in aliases)

    matched_terms = [
        term for term in explicit_terms
        if term and term not in FALLBACK_DEFINITION_EXCLUDED_TERMS and term in lowered
    ]
    if matched_terms:
        best = max(matched_terms, key=len)
        return sanitize_definition_target(best)
    return None


def sanitize_definition_target(target: str) -> str:
    cleaned = target.strip(" ?\"'")
    cleaned = re.sub(r"\(([^)]*)\)", "", cleaned).strip()
    cleaned = re.sub(r"^(el|la|los|las|un|una|the|a|an)\s+", "", cleaned, flags=re.IGNORECASE)
    trailing_noise_patterns = [
        r"\s+in the nba$",
        r"\s+in nba$",
        r"\s+under the cba$",
        r"\s+according to the cba$",
        r"\s+in the cba$",
        r"\s+in nba rules$",
        r"\s+in the nba rules$",
        r"\s+according to the nba playing rules$",
        r"\s+de los equipos$",
        r"\s+de equipos$",
        r"\s+de un equipo$",
        r"\s+de cada equipo$",
        r"\s+para los equipos$",
        r"\s+para un equipo$",
        r"\s+en la nba$",
        r"\s+en nba$",
        r"\s+seg[uú]n el cba$",
        r"\s+seg[uú]n las normas de la nba$",
        r"\s+seg[uú]n las reglas de la nba$",
    ]
    for pattern in trailing_noise_patterns:
        cleaned = re.sub(pattern, "", cleaned).strip()
    return cleaned


def definition_pattern_score(question: str, content: str) -> float:
    target = extract_definition_target(question)
    if not target:
        return 0.0

    lowered_content = content.lower()
    score = 0.0

    patterns = definition_patterns_for_question(
        question, detect_source_preference(question)
    )
    for pattern in patterns:
        if pattern in lowered_content:
            score += 4.5

    target_tokens = [
        token for token in tokenize(target) if token not in STOPWORDS
    ]
    if target_tokens and all(token in lowered_content for token in target_tokens):
            score += 0.8

    return score


def definition_patterns_for_target(target: str) -> list[str]:
    normalized_target = target.strip().strip('"')
    return [
        f'"{normalized_target}" means',
        f"“{normalized_target}” means",
        f"{normalized_target} means",
        f"the term {normalized_target}",
        f"({normalized_target}) means",
        f"referred to as a “{normalized_target}”",
        f"referred to as a \"{normalized_target}\"",
        f"referred to as \"{normalized_target}\"",
        f"referred to as “{normalized_target}”",
        f"referred to as a ‘{normalized_target}’",
        f"referred to as ‘{normalized_target}’",
    ]


def definition_patterns_for_question(
    question: str, source_preference: str | None
) -> list[str]:
    target = extract_definition_target(question)
    if not target:
        return []
    patterns: list[str] = []
    seen: set[str] = set()
    for variant in definition_target_variants(target, source_preference):
        for pattern in definition_patterns_for_target(variant):
            lowered = pattern.lower()
            if lowered not in seen:
                seen.add(lowered)
                patterns.append(pattern)
    return patterns


def definition_target_variants(
    target: str, source_preference: str | None = None
) -> list[str]:
    normalized = target.strip().strip('"').lower()
    variants = [normalized]
    alias_map = {}
    if source_preference == "cba":
        alias_map = CBA_DEFINITION_ALIASES
    elif source_preference == "rules":
        alias_map = RULES_DEFINITION_ALIASES
    else:
        alias_map = CBA_DEFINITION_ALIASES | RULES_DEFINITION_ALIASES

    for alias in alias_map.get(normalized, []):
        if alias.lower() not in variants:
            variants.append(alias.lower())
    for alias in DOMAIN_GLOSSARY_ALIASES.get(normalized, []):
        if alias.lower() not in variants:
            variants.append(alias.lower())
    return variants


def rank_chunks(
    question: str,
    question_embedding: list[float],
    chunks: list[ChunkRecord],
    top_k: int,
    source_preference: str | None = None,
    use_mmr: bool = DEFAULT_USE_MMR,
    mmr_lambda: float = DEFAULT_MMR_LAMBDA,
    preselect_candidates: int = DEFAULT_PRESELECT_CANDIDATES,
) -> list[ChunkRecord]:
    filtered_chunks = [
        chunk for chunk in chunks if source_matches(chunk, source_preference)
    ]
    candidate_chunks = filtered_chunks or chunks

    def base_score(chunk: ChunkRecord) -> float:
        # Coseno es robusto aunque el indice venga sin normalizar.
        semantic = cosine_similarity(question_embedding, chunk.embedding)
        lexical = lexical_overlap_score(question, chunk.content)
        definition = definition_pattern_score(question, chunk.content)
        source_bonus = (
            0.15 if source_matches(chunk, source_preference) and source_preference else 0.0
        )
        # Peso lexical más moderado para no “ahogar” lo semántico.
        return semantic + (0.55 * lexical) + definition + source_bonus

    ranked = sorted(candidate_chunks, key=base_score, reverse=True)
    preselected = ranked[: min(preselect_candidates, len(ranked))]
    if not use_mmr or top_k <= 1:
        selected: list[ChunkRecord] = []
        for candidate in preselected:
            if any(chunks_too_similar(candidate, existing) for existing in selected):
                continue
            selected.append(candidate)
            if len(selected) >= top_k:
                break
        return selected

    # MMR: maximiza relevancia a la query y diversidad entre chunks.
    selected: list[ChunkRecord] = []
    pool = list(preselected)
    while pool and len(selected) < top_k:
        best_idx = 0
        best_value = -1e9
        for idx, candidate in enumerate(pool):
            rel = base_score(candidate)
            if not selected:
                value = rel
            else:
                diversity = max(
                    cosine_similarity(candidate.embedding, chosen.embedding)
                    for chosen in selected
                    if candidate.embedding and chosen.embedding
                ) if candidate.embedding else 0.0
                value = (mmr_lambda * rel) - ((1.0 - mmr_lambda) * diversity)
            if value > best_value:
                best_value = value
                best_idx = idx
        best = pool.pop(best_idx)
        if any(chunks_too_similar(best, existing) for existing in selected):
            continue
        selected.append(best)
    return selected


def rerank_chunks_with_llm(
    question: str,
    retrieval_question: str,
    chunks: list[ChunkRecord],
    max_chunk_chars: int,
    model: str,
    candidate_limit: int = 12,
) -> list[ChunkRecord]:
    """Re-ranking ligero (opcional) usando el modelo chat como juez.

    Diseñado para ser robusto: si falla el parseo, devuelve el orden original.
    """
    if not chunks:
        return chunks
    limit = max(1, min(candidate_limit, len(chunks)))
    candidates = chunks[:limit]
    items = []
    for idx, chunk in enumerate(candidates, start=1):
        preview = compress_chunk_for_question(question, chunk.content, max_chunk_chars)
        items.append(
            {
                "id": idx,
                "source_file": chunk.source_file,
                "pages": f"{chunk.page_start}-{chunk.page_end}",
                "text": preview,
            }
        )

    judge_prompt = (
        "Eres un reranker para un sistema RAG. "
        "Devuelve SOLO JSON valido con esta forma exacta:\n"
        '{"order":[1,2,3]}\n\n'
        "Reglas:\n"
        "- 'order' debe contener EXACTAMENTE los ids disponibles, sin repetir.\n"
        "- Ordena por mayor utilidad para responder la pregunta con evidencia.\n"
        "- Prioriza definiciones explícitas (\"means\", \"referred to as\") y reglas/cifras.\n\n"
        f"Pregunta: {question}\n"
        f"Consulta de recuperacion: {retrieval_question}\n\n"
        f"Candidatos (JSON): {json.dumps(items, ensure_ascii=False)}"
    )
    try:
        data = ollama_request(
            "/api/generate",
            {
                "model": model,
                "prompt": judge_prompt,
                "stream": False,
                "options": {
                    **FAST_GENERATION_OPTIONS,
                    "temperature": 0.0,
                    "num_predict": 140,
                },
            },
        )
        raw = str(data.get("response", "")).strip()
        match = re.search(r"\{[\s\S]*\}", raw)
        payload = json.loads(match.group(0) if match else raw)
        order = payload.get("order")
        if not isinstance(order, list):
            return chunks
        normalized = [int(value) for value in order]
        expected = set(range(1, limit + 1))
        if set(normalized) != expected:
            return chunks
        reranked = [candidates[i - 1] for i in normalized]
        return [*reranked, *chunks[limit:]]
    except Exception:
        return chunks


def chunks_too_similar(left: ChunkRecord, right: ChunkRecord) -> bool:
    if left.source_file != right.source_file:
        return False
    if left.page_start <= right.page_end and right.page_start <= left.page_end:
        return True
    left_tokens = informative_tokens(left.content)
    right_tokens = informative_tokens(right.content)
    if not left_tokens or not right_tokens:
        return False
    overlap_ratio = len(left_tokens & right_tokens) / max(
        1, min(len(left_tokens), len(right_tokens))
    )
    return overlap_ratio >= 0.85
