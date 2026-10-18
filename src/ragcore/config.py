"""Configuracion y constantes compartidas del proyecto RAG."""

from __future__ import annotations

import os
import shutil
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]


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


def env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    raw_value = os.getenv(name, "").strip()
    if not raw_value:
        return default
    try:
        parsed = int(raw_value)
    except ValueError:
        return default
    return max(minimum, min(maximum, parsed))


def env_float(name: str, default: float, minimum: float, maximum: float) -> float:
    raw_value = os.getenv(name, "").strip()
    if not raw_value:
        return default
    try:
        parsed = float(raw_value)
    except ValueError:
        return default
    return max(minimum, min(maximum, parsed))


def env_optional_int(name: str, minimum: int, maximum: int) -> int | None:
    raw_value = os.getenv(name, "").strip()
    if not raw_value:
        return None
    try:
        parsed = int(raw_value)
    except ValueError:
        return None
    return max(minimum, min(maximum, parsed))


def env_text(name: str, default: str) -> str:
    value = os.getenv(name, "").strip()
    return value or default


def env_bool(name: str, default: bool = False) -> bool:
    raw_value = os.getenv(name, "").strip().lower()
    if not raw_value:
        return default
    return raw_value in {"1", "true", "yes", "y", "on", "si", "sí"}


DOCS_DIR = PROJECT_ROOT / "docs"
DATA_DIR = PROJECT_ROOT / "data"
DB_PATH = DATA_DIR / "rag_index.db"
OLLAMA_HOST = env_text("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")
OLLAMA_BIN = Path(
    env_text(
        "OLLAMA_BIN",
        shutil.which("ollama") or str(Path.home() / ".local" / "bin" / "ollama"),
    )
)
OLLAMA_LOG = Path(
    env_text(
        "OLLAMA_LOG",
        str(Path.home() / ".local" / "share" / "ollama" / "serve.log"),
    )
)
DEFAULT_LOCAL_EMBED_MODEL = "nomic-embed-text"
DEFAULT_EMBED_MODEL = "google:auto-free"
DEFAULT_CHAT_MODEL = "qwen2.5:3b-instruct"
GEMMA3_SMALL_CHAT_MODEL = "gemma3:1b"
GEMMA4_E2B_CHAT_MODEL = "gemma4:e2b"
PHI4_MINI_CHAT_MODEL = "phi4-mini"
DEFAULT_VECTOR_BACKEND = env_text("RAG_VECTOR_BACKEND", "auto").lower()
QDRANT_URL_ENV = os.getenv("QDRANT_URL", "").strip()
QDRANT_URL = QDRANT_URL_ENV or "http://127.0.0.1:6333"
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "").strip() or "nba_chunks"
SUGGESTED_CHAT_MODELS = (
    DEFAULT_CHAT_MODEL,
    "llama3.2:3b",
    GEMMA3_SMALL_CHAT_MODEL,
    "gemma3:4b",
    GEMMA4_E2B_CHAT_MODEL,
    PHI4_MINI_CHAT_MODEL,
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
def detect_optimal_threads() -> int:
    """Calcula el numero optimo de hilos segun cores fisicos para evitar contencion de hiperhilos."""
    try:
        with open("/proc/cpuinfo", encoding="utf-8") as f:
            physical_cores = {
                line.split(":")[1].strip()
                for line in f
                if line.lower().startswith("core id")
            }
            if physical_cores:
                return len(physical_cores)
    except Exception:
        pass
    logical = os.cpu_count() or 8
    return min(max(logical - 2, 4), 10)


CPU_COUNT = os.cpu_count() or 8
DEFAULT_NUM_THREADS = env_int(
    "RAG_OLLAMA_NUM_THREADS",
    detect_optimal_threads(),
    1,
    max(1, CPU_COUNT),
)
DEFAULT_NUM_CTX = env_int("RAG_OLLAMA_NUM_CTX", 2048, 512, 8192)
DEFAULT_NUM_PREDICT = env_int("RAG_OLLAMA_NUM_PREDICT", 320, 64, 2048)
ANSWER_REGENERATION_ATTEMPTS = env_int(
    "RAG_ANSWER_REGENERATION_ATTEMPTS",
    1,
    0,
    2,
)
OLLAMA_NUM_GPU = env_optional_int("RAG_OLLAMA_NUM_GPU", 0, 999)
OLLAMA_KEEP_ALIVE = env_text("RAG_OLLAMA_KEEP_ALIVE", "30m")
ENABLE_QUERY_TRANSLATION = env_bool("RAG_ENABLE_QUERY_TRANSLATION", False)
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
    "temperature": 0.0,
    "num_ctx": DEFAULT_NUM_CTX,
    "num_predict": DEFAULT_NUM_PREDICT,
    "num_thread": DEFAULT_NUM_THREADS,
}
if OLLAMA_NUM_GPU is not None:
    FAST_GENERATION_OPTIONS["num_gpu"] = OLLAMA_NUM_GPU
TRANSLATION_GENERATION_OPTIONS = {
    **FAST_GENERATION_OPTIONS,
    "temperature": 0.0,
    "num_predict": 80,
}
RESPONSE_PROFILES = {
    "fast": {
        "label": "Rapida",
        "model": GEMMA3_SMALL_CHAT_MODEL,
        "top_k": 2,
        "max_chunk_chars": 280,
        "num_ctx": 1024,
        "num_predict": 120,
        "enable_rerank": False,
        "temperature": 0.0,
        "hint": "Respuesta breve con menos contexto y menor coste local.",
    },
    "normal": {
        "label": "Normal",
        "model": PHI4_MINI_CHAT_MODEL,
        "top_k": 3,
        "max_chunk_chars": 450,
        "num_ctx": 2048,
        "num_predict": 300,
        "enable_rerank": False,
        "temperature": 0.0,
        "hint": "Equilibrio optimo entre precision, fidelidad y latencia minima.",
    },
    "precise": {
        "label": "Precisa",
        "model": PHI4_MINI_CHAT_MODEL,
        "top_k": 5,
        "max_chunk_chars": 600,
        "num_ctx": 3072,
        "num_predict": 420,
        "enable_rerank": True,
        "temperature": 0.0,
        "hint": "Mas contexto para comparaciones o preguntas legales.",
    },
    "expert": {
        "label": "Tecnica",
        "model": PHI4_MINI_CHAT_MODEL,
        "top_k": 6,
        "max_chunk_chars": 800,
        "num_ctx": 4096,
        "num_predict": 600,
        "enable_rerank": True,
        "temperature": 0.0,
        "hint": "Respuesta para usuarios que conocen salary cap, aprons, excepciones y reglas.",
    },
    "gemma4": {
        "label": "Gemma 4 E2B",
        "model": GEMMA4_E2B_CHAT_MODEL,
        "top_k": 4,
        "max_chunk_chars": 640,
        "num_ctx": 4096,
        "num_predict": 420,
        "enable_rerank": True,
        "temperature": 0.0,
        "hint": "Perfil experimental Gemma 4 E2B; mas pesado en disco, pero razonable para probar en 16 GB de RAM.",
    },
    "phi4": {
        "label": "Phi-4 Mini (3.8B)",
        "model": PHI4_MINI_CHAT_MODEL,
        "top_k": 3,
        "max_chunk_chars": 450,
        "num_ctx": 2048,
        "num_predict": 320,
        "enable_rerank": True,
        "temperature": 0.0,
        "hint": "Perfil SOTA SLM (3.8B): maxima fidelidad de citas, rigor logico y respuesta ultra rapida.",
    },
}

DEFAULT_PRESELECT_CANDIDATES = 60
DEFAULT_USE_MMR = True
DEFAULT_MMR_LAMBDA = 0.65
ENABLE_HYBRID_RETRIEVAL = env_bool("RAG_ENABLE_HYBRID_RETRIEVAL", True)
FTS_CANDIDATES = env_int("RAG_FTS_CANDIDATES", 40, 0, 200)
RRF_K = env_int("RAG_RRF_K", 60, 1, 200)
DEFAULT_ENABLE_LLM_RERANK = False
DEFAULT_RERANK_CANDIDATES = 18
SPECIALIZED_RERANKER_MODEL = env_text("RAG_SPECIALIZED_RERANKER_MODEL", "")
SPECIALIZED_RERANKER_CANDIDATES = env_int("RAG_SPECIALIZED_RERANKER_CANDIDATES", 16, 1, 80)
NBA_API_CACHE_TTL_SECONDS = env_int("NBA_API_CACHE_TTL_SECONDS", 180, 0, 3600)
QUERY_EMBED_CACHE_SIZE = env_int("RAG_QUERY_EMBED_CACHE_SIZE", 512, 0, 4096)
IMPACT_LOCAL_ACTIVE_WATTS = env_float("RAG_IMPACT_LOCAL_ACTIVE_WATTS", 75.0, 5.0, 600.0)
IMPACT_REMOTE_EMBED_WH = env_float("RAG_IMPACT_REMOTE_EMBED_WH", 0.03, 0.0, 5.0)
IMPACT_GRID_KG_CO2_PER_KWH = env_float("RAG_IMPACT_GRID_KG_CO2_PER_KWH", 0.18, 0.0, 2.0)
IMPACT_WATER_L_PER_KWH = env_float("RAG_IMPACT_WATER_L_PER_KWH", 1.8, 0.0, 20.0)
IMPACT_FRONTIER_LLM_WH_LOW = env_float("RAG_IMPACT_FRONTIER_LLM_WH_LOW", 2.0, 0.0, 200.0)
IMPACT_FRONTIER_LLM_WH_HIGH = env_float("RAG_IMPACT_FRONTIER_LLM_WH_HIGH", 8.0, 0.0, 500.0)
IMPACT_FRONTIER_WATER_L_LOW = env_float("RAG_IMPACT_FRONTIER_WATER_L_LOW", 0.01, 0.0, 5.0)
IMPACT_FRONTIER_WATER_L_HIGH = env_float("RAG_IMPACT_FRONTIER_WATER_L_HIGH", 0.05, 0.0, 10.0)
