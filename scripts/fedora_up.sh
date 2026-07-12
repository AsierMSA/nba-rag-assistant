#!/usr/bin/env bash
set -Eeuo pipefail

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$PROJECT_ROOT"

if ! command -v podman >/dev/null 2>&1; then
  echo "Falta Podman. Instala: sudo dnf install podman podman-compose" >&2
  exit 1
fi

if ! podman compose version >/dev/null 2>&1; then
  echo "Falta un proveedor Compose. Instala: sudo dnf install podman-compose" >&2
  exit 1
fi

if [[ ! -f .env ]]; then
  cp config/env.example .env
  echo "Creado .env desde config/env.example (sin secretos)."
fi

export DOCKER_OLLAMA_HOST="${DOCKER_OLLAMA_HOST:-http://ollama:11434}"

podman compose --profile ollama up --build -d
podman compose exec ollama ollama pull nomic-embed-text
podman compose exec ollama ollama pull gemma3:4b
podman compose run --rm api \
  python scripts/ingest_docs.py \
  --vector-backend qdrant \
  --embedding-model nomic-embed-text

echo
echo "NBA RAG Assistant listo: http://localhost:8080"
echo "API: http://localhost:8000/api/health"
