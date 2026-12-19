# NBA RAG Assistant

Asistente RAG local de **dominio dual** construido con FastAPI, Qdrant, SQLite FTS5 y Ollama:

1. **Documentos propios (dominio abierto):** sube tus propios archivos `PDF`, `TXT`, `Markdown` o `DOCX` (incluyendo tablas) y consulta con **búsqueda híbrida vectorial + BM25 (RRF)**, soporte insensible a tildes en español, aislamiento de dominio, filtrado por archivo, versionado SHA-256 y borrado directo desde la UI.
2. **Especialista NBA:** normativa oficial (`Official NBA Playing Rules 2025-26`), convenio colectivo (`CBA`) y **datos vivos de NBA Stats** mediante un planner semántico determinista (sin *tool calling* libre del LLM).

> Diseñado para ejecutarse en local con citas trazables, streaming token a token, Docker Compose reproducible, suite de evaluación cuantitativa y 119 tests automatizados.

## Vista previa

| Documentos propios y subida | Consulta con evidencia |
| :---: | :---: |
| ![Documentos propios](screenshots/01-documentos-propios.png) | ![Consulta sobre documento propio](screenshots/06-pregunta-documento-ejemplo.png) |

| Benchmarks de recuperación | Determinismo y evaluación |
| :---: | :---: |
| ![Benchmarks](screenshots/02-benchmarks.png) | ![Determinismo](screenshots/04-determinismo.png) |

## Qué incluye

- **RAG de propósito general para documentos propios:**
  - Formatos `PDF` (`pdftotext` con fallback a `pypdf`), `TXT`, `Markdown` y `DOCX` (con extracción de tablas fila por fila).
  - Subida incremental por lotes (hasta 10 archivos, 15 MB c/u), deduplicación por SHA-256 y reemplazo atómico de versiones.
  - **Recuperación híbrida real** (`Qdrant` + tabla aislada `SQLite FTS5` con `remove_diacritics 2`) fusionada con Reciprocal Rank Fusion (`RRF`).
  - Aislamiento total de dominio: no etiqueta ni mezcla vocabulario/prompts NBA en archivos subidos.
  - Gestión completa desde la UI y API: listar, filtrar por un documento concreto y eliminar.
- **RAG especializado NBA + datos vivos:**
  - Corpus oficial en `docs/`: CBA y reglas oficiales NBA 2025-26.
  - Chunking estructural consciente de secciones, artículos y páginas, con deduplicación Jaccard para conservar subsecciones adyacentes.
  - Integración con `nba_api` (`LeagueDashPlayerStats`, standings, calendario, resultados, rosters, líderes, playoffs, campeones y proxy estadístico de MVP).
  - Planner semántico configurable en `config/nba_semantics.json` con respuestas deterministas en `<1 s` cuando no hace falta LLM.
- **Motor y experiencia de usuario:**
  - Embeddings con `google:auto-free` (Gemini free tier si hay `GEMINI_API_KEY`) o fallback local en Ollama (`nomic-embed-text`, `bge-m3`, etc.).
  - Generación local con Ollama (`phi4-mini` 3.8B por defecto en perfiles `normal`/`phi4`, `gemma3:1b` rápido, `gemma3:4b`, `gemma4:e2b`, `qwen2.5:3b-instruct`).
  - MMR para diversidad, compresión de fragmentos por ventana de máxima densidad de tokens, rerank LLM opcional y CrossEncoder opcional.
  - API FastAPI con OpenAPI y streaming NDJSON real (incluye atajo instantáneo para saludos).
  - Frontend web estático servido por FastAPI o Nginx, historial persistente en `localStorage`, modo claro/noche y estimación de impacto ambiental por consulta.
  - Suite de evaluación (`Hit@k`, `MRR`, `nDCG`, QA con citas, determinismo y planner NBA) y **119 tests unitarios**.

## Arquitectura

```text
Usuario
  |
  | UI web / CLI
  v
FastAPI o scripts
  |
  +-- Planner NBA vivo ---------------------> nba_api
  |
  +-- Recuperación documental
        |
        +-- Embedding de query
        |     +-- Gemini embeddings, si hay GEMINI_API_KEY
        |     +-- Ollama embeddings, si se usa fallback local
        |
        +-- Qdrant vectorial
        +-- SQLite FTS5 auxiliar
        +-- MMR / RRF / rerank opcional
  |
  v
Prompt con contexto documental y/o datos NBA
  |
  v
Ollama chat model
  |
  v
Respuesta con fuentes, datos actuales e impacto estimado
```

## Estructura del proyecto

```text
nba-rag-assistant/
├── README.md
├── requirements.txt
├── docker-compose.yml
├── Dockerfile.api
├── .dockerignore
├── .gitignore
├── assets/
│   └── branding/
│       └── nba-logo-on-transparent-background-free-vector.jpg
├── config/
│   ├── env.example
│   ├── nba_semantics.json
│   ├── nba_planner_eval.json
│   ├── qa_eval.json
│   ├── retrieval_eval.json
│   └── pyrightconfig.json
├── data/
│   └── .gitkeep
├── docs/
│   ├── CBA_removed.pdf
│   ├── Official-2025-26-NBA-Playing-Rules_removed.pdf
│   └── tfm/
│       ├── README.md
│       ├── comparativa_embeddings_tfm.md
│       ├── comparativa_embeddings_vector_puro_tfm.md
│       ├── escalabilidad_documental.md
│       ├── evaluacion_rag.md
│       ├── inteligencia_enrutado_nba.md
│       ├── mejoras_futuras.md
│       └── validacion_funcional.md
├── scripts/
│   ├── ask_docs.py
│   ├── evaluate_answers.py
│   ├── evaluate_nba_planner.py
│   ├── evaluate_retrieval.py
│   ├── ingest_docs.py
│   ├── migrate_sqlite_to_qdrant.py
│   ├── ollama_chat.py
│   ├── ollama_prompt.py
│   ├── ollama_status.py
│   └── web_chat.py
├── src/
│   ├── rag_core.py
│   └── ragcore/
│       ├── api.py
│       ├── config.py
│       ├── document_processing.py
│       ├── impact.py
│       ├── knowledge.py
│       ├── model_identity.py
│       ├── models.py
│       ├── nba_answering.py
│       ├── nba_entities.py
│       ├── nba_formatting.py
│       ├── nba_intents.py
│       ├── nba_models.py
│       ├── nba_semantics.py
│       ├── nba_tools.py
│       ├── qdrant_runtime.py
│       ├── qdrant_store.py
│       ├── sources.py
│       └── sqlite_store.py
├── tests/
│   ├── test_api_module.py
│   ├── test_evaluation.py
│   ├── test_nba_tools.py
│   ├── test_rag_core.py
│   └── test_user_documents.py
├── screenshots/
│   └── ...
├── tools/
│   └── qdrant/
└── web/
    ├── Dockerfile
    ├── index.html
    ├── nginx.conf
    └── static/
        ├── app.js
        ├── style.css
        └── nba-logo-on-transparent-background-free-vector.jpg
```

Notas de carpetas:

- `data/` guarda artefactos generados: `rag_index.db`, caché de embeddings,
  copia SQLite de chunks para FTS5, almacenamiento local Qdrant y logs. Está
  ignorada salvo `.gitkeep`.
- `tools/qdrant/` puede contener un binario local de Qdrant descargado a mano.
  Está ignorado por Git.
- `snapshots/`, si existe en tu entorno, se usa para capturas o comprobaciones
  locales y no forma parte del core.
- `src/rag_core.py` funciona como fachada de compatibilidad para que los scripts
  importen una API estable mientras la implementación vive en `src/ragcore/`.
- `scripts/web_chat.py` es un launcher compatible; la app FastAPI vive en
  `src/ragcore/api.py`, que también es el módulo usado por Docker.

## Requisitos

- Python 3.10 o superior.
- Docker y Docker Compose para el despliegue reproducible.
- Ollama en `http://127.0.0.1:11434`.
- Modelos de chat recomendados en Ollama:
  `qwen2.5:3b-instruct`, `phi4-mini` (3.8B SOTA), `gemma3:1b`, `gemma3:4b` y `gemma4:e2b`.
  `phi4-mini` es el modelo SOTA compacto (3.8B) de referencia para alta fidelidad documental y citas.
  `gemma3:4b` es el equilibrio estándar anterior, `gemma3:1b`
  queda como alternativa rápida y ligera, y `gemma4:e2b` queda como perfil
  experimental para comparar Gemma 4 en equipos con 16 GB de RAM.
- Modelo de embeddings local opcional:
  `bge-m3`, `mxbai-embed-large`, `snowflake-arctic-embed` o `nomic-embed-text`.
- `GEMINI_API_KEY` para embeddings remotos de Gemini, recomendado por calidad y
  coste local bajo.
- `pdftotext`, normalmente instalado con `poppler-utils`.
- Dependencias Python de `requirements.txt`: `qdrant-client`, `nba_api`,
  `fastapi` y `uvicorn[standard]`.

En Ubuntu/Debian:

```bash
sudo apt install poppler-utils
```

Modelos Ollama sugeridos:

```bash
ollama pull phi4-mini
ollama pull qwen2.5:3b-instruct
ollama pull gemma3:1b
ollama pull gemma3:4b
ollama pull gemma4:e2b
ollama pull nomic-embed-text
```

## Instalación local

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Configura variables:

```bash
cp config/env.example .env
```

Edita `.env` al menos con (la clave puede quedar vacia para usar Ollama):

```env
GEMINI_API_KEY=
RAG_VECTOR_BACKEND=qdrant
QDRANT_URL=http://127.0.0.1:6333
QDRANT_COLLECTION=nba_chunks
OLLAMA_HOST=http://127.0.0.1:11434
```

El proyecto carga `.env` automáticamente desde `src/ragcore/config.py` sin pisar
variables ya exportadas. `.gitignore` evita comitear `.env`.

## Arranque rápido con Docker

Usando Ollama instalado en la máquina host:

```bash
docker compose up --build
```

Servicios:

- Qdrant: `http://localhost:6333`
- API FastAPI: `http://localhost:8000`
- Swagger/OpenAPI: `http://localhost:8000/docs`
- Frontend: `http://localhost:8080`

Si Ollama no está escuchando para contenedores, arráncalo así en otra terminal:

```bash
OLLAMA_HOST=0.0.0.0:11434 ollama serve
```

Si quieres que Compose arranque Ollama también:

```bash
DOCKER_OLLAMA_HOST=http://ollama:11434 docker compose --profile ollama up --build
```

Y descarga modelos dentro del contenedor:

```bash
docker compose exec ollama ollama pull qwen2.5:3b-instruct
docker compose exec ollama ollama pull gemma3:1b
docker compose exec ollama ollama pull gemma3:4b
docker compose exec ollama ollama pull gemma4:e2b
```

Indexar PDFs en el Qdrant de Compose:

```bash
docker compose run --rm api python scripts/ingest_docs.py --vector-backend qdrant
```

Compose monta `./data`, `./docs` y `./.env`. Dentro de Docker, evita usar
`OLLAMA_HOST=http://127.0.0.1:11434` porque apuntaría al propio contenedor.
Usa `DOCKER_OLLAMA_HOST` para sobrescribir el host de Ollama.

### Fedora (Podman + SELinux)

En Fedora puedes levantar el stack completo, incluido Ollama, con el script de
arranque preparado para Podman:

```bash
sudo dnf install podman podman-compose git
chmod +x scripts/fedora_up.sh
./scripts/fedora_up.sh
```

El script crea `.env` si falta, construye los contenedores, descarga
`nomic-embed-text` y `gemma3:4b`, indexa los PDF y deja la interfaz en
`http://localhost:8080`. Los bind mounts usan la etiqueta `Z`, necesaria con
SELinux en modo enforcing. Para parar el stack:

```bash
podman compose --profile ollama down
```

## Arranque local sin Docker

Comprueba Ollama:

```bash
python scripts/ollama_status.py
```

Prueba un prompt:

```bash
python scripts/ollama_prompt.py "Resume que es un sistema RAG en una frase."
```

Chat simple por terminal:

```bash
python scripts/ollama_chat.py
python scripts/ollama_chat.py --model qwen2.5:3b-instruct
python scripts/ollama_chat.py --no-stream
```

Arranca la API y la UI:

```bash
python scripts/web_chat.py
```

Abre:

```text
http://127.0.0.1:8000
http://127.0.0.1:8000/docs
http://127.0.0.1:8000/openapi.json
```

Opciones del servidor:

```bash
python scripts/web_chat.py --host 0.0.0.0 --port 8000
python scripts/web_chat.py --reload
```

## Qdrant

Qdrant es el backend recomendado. En Docker se arranca como servicio. En local,
si tienes un binario en `tools/qdrant/bin/qdrant`, la web y algunos scripts pueden
arrancarlo automáticamente mediante `ManagedQdrant`.

Arranque manual local:

```bash
mkdir -p data/qdrant
QDRANT__STORAGE__STORAGE_PATH=./data/qdrant ./tools/qdrant/bin/qdrant --disable-telemetry
```

Variables relacionadas:

```env
RAG_VECTOR_BACKEND=qdrant
QDRANT_URL=http://127.0.0.1:6333
QDRANT_COLLECTION=nba_chunks
```

Migrar un índice SQLite existente a Qdrant sin recalcular embeddings:

```bash
python scripts/migrate_sqlite_to_qdrant.py --reset
python scripts/migrate_sqlite_to_qdrant.py --collection nba_chunks --batch-size 256
```

Aunque uses Qdrant, la ingesta conserva una copia local SQLite para FTS5 y
estado incremental.

## Ingesta de documentos

Indexar todos los PDFs de `docs/`:

```bash
python scripts/ingest_docs.py --vector-backend qdrant
```

La ingesta es incremental. Para cada documento guarda tamaño, fecha de
modificación, versión de índice, modelo de embeddings y configuración de
chunking. Si un PDF no cambia, reutiliza su índice. Si un PDF desaparece de
`docs/`, elimina sus chunks.

Opciones útiles:

```bash
python scripts/ingest_docs.py --dry-run
python scripts/ingest_docs.py --force
python scripts/ingest_docs.py --reset
python scripts/ingest_docs.py --chunk-size 1200 --overlap 260
python scripts/ingest_docs.py --embedding-model google:auto-free
python scripts/ingest_docs.py --reset --embedding-model google:gemini-embedding-001
python scripts/ingest_docs.py --embedding-model bge-m3 --batch-size 64
python scripts/ingest_docs.py --embedding-model nomic-embed-text
python scripts/ingest_docs.py --no-embedding-cache
```

Detalles importantes:

- `google:auto-free` intenta resolver el mejor modelo Gemini disponible para la
  clave configurada.
- Si no hay Gemini, se busca un modelo local instalado en Ollama.
- La ingesta usa task type `RETRIEVAL_DOCUMENT`.
- Las consultas usan task type `RETRIEVAL_QUERY`.
- Los embeddings de documento incluyen título del documento y páginas.
- La caché local de embeddings evita recalcular chunks ya procesados.
- Con Gemini, usa lotes moderados y pausas para respetar cuotas.
- Si cambias de modelo de embeddings, reindexa con `--reset` y consulta con el
  mismo modelo.

Ejemplo fijando Gemini:

```bash
python scripts/ingest_docs.py --reset --embedding-model google:gemini-embedding-001
python scripts/ask_docs.py "Que dice el CBA sobre el salary cap?" --embedding-model google:gemini-embedding-001
```

## Consultas por CLI

Pregunta normal:

```bash
python scripts/ask_docs.py "Que dice el CBA sobre el salary cap?"
```

Control de fuente y contexto:

```bash
python scripts/ask_docs.py "What is a traveling violation?" --source rules --top-k 2
python scripts/ask_docs.py "What is the salary cap?" --source cba --top-k 3
python scripts/ask_docs.py "Compara luxury tax y salary cap en el CBA." --source cba --top-k 7
python scripts/ask_docs.py "What is a traveling violation?" --context-only
```

Modelo, perfil y streaming:

```bash
python scripts/ask_docs.py "Explica first apron y second apron" --model gemma3:4b
python scripts/ask_docs.py "Que es traveling?" --model gemma3:1b
python scripts/ask_docs.py "Compara salary cap, first apron y second apron" --model gemma4:e2b
python scripts/ask_docs.py "Que dice Article VII sobre Salary Cap?" --profile precise
python scripts/ask_docs.py "Que dice Article VII sobre Salary Cap?" --profile gemma4
python scripts/ask_docs.py "Que es traveling?" --no-stream
```

Retrieval avanzado:

```bash
python scripts/ask_docs.py "Que dice Rule No. 10 sobre traveling?" --source rules --fts-candidates 60
python scripts/ask_docs.py "Que dice Article VII sobre Salary Cap?" --source cba --no-hybrid
python scripts/ask_docs.py "Compara luxury tax y salary cap" --rerank
python scripts/ask_docs.py "Compara luxury tax y salary cap" --specialized-reranker-model cross-encoder/ms-marco-MiniLM-L-6-v2
```

Perfiles disponibles:

- `fast`: respuesta breve, menos contexto y menos coste local.
- `normal`: equilibrio para uso diario.
- `precise`: más contexto para comparaciones o preguntas legales.
- `expert`: más contexto y tono técnico para salary cap, aprons, excepciones,
  RFA, Bird rights o reglas por secciones.
- `phi4`: perfil con `phi4-mini` (3.8B SOTA) para máxima fidelidad lógica, consistencia y citas documentales.
- `gemma4`: perfil experimental con `gemma4:e2b` para comparar Gemma 4 local.

## UI web

La UI está en `web/` y habla con `/api/ask-stream`. Permite:

- modo respuesta;
- modo solo fuentes;
- comparación reglas/CBA;
- selección de fuente `auto`, `rules`, `cba` o documentos subidos;
- selección de modelo de chat y embeddings;
- control de `top-k` y tamaño de contexto;
- activación de rerank LLM;
- perfiles de respuesta;
- historial persistente de hasta 20 conversaciones, con reapertura y borrado;
- streaming de tokens;
- panel de fuentes recuperadas;
- estado de índice y Qdrant;
- diagnóstico de aceleración local;
- contador de impacto ambiental estimado.

El historial se guarda exclusivamente en `localStorage` del navegador. Cada
conversacion conserva hasta 24 mensajes y se restaura al volver a abrir la UI;
no se envia a un servidor adicional ni se mezcla con el indice documental. Los
turnos fallidos se muestran en el historial, pero no se reutilizan como contexto
para preguntas posteriores.

### Documentos propios y escalabilidad

La UI permite seleccionar hasta 10 archivos por lote. Cada archivo se lee en
bloques de 1 MB con un limite individual de 15 MB, por lo que la API no necesita
cargar el fichero completo en memoria. Los formatos admitidos son PDF, TXT,
Markdown y DOCX; este ultimo se procesa localmente sin depender de Microsoft
Word.

El flujo de indexado protege el corpus ya funcional:

1. Guarda la subida en un area temporal y calcula SHA-256 durante el streaming.
2. Si la misma version, modelo de embedding y configuracion de chunking ya estan
   en Qdrant, evita recalcular embeddings.
3. Genera y confirma todos los puntos de la nueva version con IDs versionados.
4. Solo despues elimina los puntos de versiones anteriores del mismo archivo.
5. Conserva sin cambios los IDs historicos del CBA y el reglamento NBA.

Los documentos propios usan un prompt documental de dominio abierto. No se les
aplican supuestos, sinonimos ni instrucciones especificas de NBA/CBA. Qdrant
devuelve tambien los vectores de los candidatos para que MMR diversifique de
verdad los fragmentos elegidos cuando hay varios documentos.

La copia local se guarda en `data/uploads/`, excluida de Git para evitar publicar
documentos privados por accidente. El diseño se detalla en
`docs/tfm/escalabilidad_documental.md`.

Ejemplos de preguntas:

```text
Que es una violacion de pasos segun las reglas NBA?
Que dice el CBA sobre el salary cap?
Compara luxury tax y salary cap en el CBA.
Explica first apron y second apron en el CBA.
clasificacion NBA actual
partidos de hoy Lakers
ultimos partidos de Boston Celtics
stats de LeBron James esta temporada
roster de Dallas Mavericks
Se han clasificado los Lakers para finales de conferencia?
Quien es el MVP actual de la NBA?
```

Si la pregunta es puramente estadística, el sistema evita recuperar PDFs y
responde con datos de NBA Stats. Si mezcla datos vivos y normativa, combina
bloque NBA API con contexto documental.

## API

La API vive en `src/ragcore/api.py`. `scripts/web_chat.py` solo añade `src/` al
`PYTHONPATH` y llama a la entrada CLI para mantener el comando histórico.

Endpoints:

- `GET /`: UI web.
- `GET /index.html`: UI web.
- `GET /api/health`: comprobación ligera de vida para Docker y monitorización;
  no depende de Qdrant ni de Ollama.
- `GET /api/status`: estado del índice, backend vectorial, Qdrant, runtime
  Ollama, aceleración e impacto.
- `GET /api/models`: modelos detectados, sugeridos y perfiles.
- `GET /api/documents`: lista los documentos propios indexados (`user/*`).
- `DELETE /api/documents?source_file=user/...`: elimina un documento propio de
  Qdrant, del índice léxico auxiliar FTS5 y de `data/uploads/`.
- `POST /api/documents/upload`: subida compatible de un documento.
- `POST /api/documents/upload-batch`: indexado secuencial de hasta 10 documentos,
  con resultados y errores independientes por archivo.
- `POST /api/ask-stream`: respuesta streaming en NDJSON.

Payload principal de `POST /api/ask-stream`:

```json
{
  "question": "Que dice el CBA sobre el salary cap?",
  "mode": "answer",
  "responseProfile": "normal",
  "source": "auto",
  "sourceFile": null,
  "topK": 5,
  "maxChunkChars": 650,
  "model": "phi4-mini",
  "embeddingModel": "google:auto-free",
  "useMMR": true,
  "enableRerank": false
}
```

Eventos NDJSON emitidos:

- `meta`: configuración efectiva, fuentes recuperadas, tiempos y resultados NBA.
- `token`: fragmentos de respuesta generada.
- `done`: tiempos finales e impacto estimado.
- `error`: error recuperable para la UI.

## Datos vivos NBA

La capa viva está en `src/ragcore/nba_tools.py` y módulos relacionados. Usa:

- `nba_semantics.py` para planificar consultas.
- `nba_intents.py` como registro de intents y endpoints.
- `nba_entities.py` para resolver equipos, jugadores y alias.
- `nba_formatting.py` para serializar resultados a prompt, UI y evaluación.
- `nba_answering.py` para respuestas deterministas cuando no hace falta LLM.
- `config/nba_semantics.json` para términos, aliases, rondas, conferencias,
  divisiones, estadísticas y señales de política.

Intents cubiertos por la evaluación:

- `scoreboard`
- `schedule`
- `team_games`
- `team_record`
- `team_stats`
- `standings`
- `roster`
- `position_roster`
- `player_stats`
- `league_leaders`
- `league_average`
- `playoff_picture`
- `playoff_schedule`
- `playoff_team_path`
- `mvp_candidates`
- `champion`

Para MVP, NBA Stats no expone aquí un ganador oficial vigente, así que el
asistente muestra líderes o candidatos por producción y eficiencia, dejando claro
que es una referencia estadística.

## Configuración

Variables principales:

```env
GEMINI_API_KEY=tu_api_key_de_gemini
RAG_VECTOR_BACKEND=qdrant
QDRANT_URL=http://127.0.0.1:6333
QDRANT_COLLECTION=nba_chunks
OLLAMA_HOST=http://127.0.0.1:11434
OLLAMA_BIN=/ruta/opcional/a/ollama
DOCKER_OLLAMA_HOST=http://ollama:11434
```

Rendimiento Ollama:

```env
RAG_OLLAMA_NUM_THREADS=12
RAG_OLLAMA_NUM_CTX=2048
RAG_OLLAMA_NUM_PREDICT=512
RAG_OLLAMA_KEEP_ALIVE=5m
RAG_OLLAMA_NUM_GPU=999
```

Retrieval:

```env
RAG_ENABLE_QUERY_TRANSLATION=0
RAG_QUERY_EMBED_CACHE_SIZE=512
RAG_ENABLE_HYBRID_RETRIEVAL=1
RAG_FTS_CANDIDATES=40
RAG_RRF_K=60
RAG_SPECIALIZED_RERANKER_MODEL=
RAG_SPECIALIZED_RERANKER_CANDIDATES=16
```

Impacto ambiental:

```env
RAG_IMPACT_LOCAL_ACTIVE_WATTS=75
RAG_IMPACT_REMOTE_EMBED_WH=0.03
RAG_IMPACT_GRID_KG_CO2_PER_KWH=0.18
RAG_IMPACT_WATER_L_PER_KWH=1.8
RAG_IMPACT_FRONTIER_LLM_WH_LOW=2
RAG_IMPACT_FRONTIER_LLM_WH_HIGH=8
RAG_IMPACT_FRONTIER_WATER_L_LOW=0.01
RAG_IMPACT_FRONTIER_WATER_L_HIGH=0.05
```

Consejos:

- Baja `RAG_OLLAMA_NUM_THREADS` si el equipo se queda pesado.
- Baja `RAG_OLLAMA_NUM_PREDICT` para respuestas más rápidas.
- Mantén `Rerank LLM` apagado salvo consultas difíciles.
- Mantén `RAG_ENABLE_QUERY_TRANSLATION=0` si la expansión bilingüe determinista
  ya funciona bien.
- Usa `RAG_QUERY_EMBED_CACHE_SIZE` para acelerar preguntas repetidas en sesión.
- Deja `RAG_OLLAMA_NUM_GPU` comentado si prefieres autodetección segura.

## Evaluación

Retrieval documental:

```bash
python scripts/evaluate_retrieval.py
python scripts/evaluate_retrieval.py --vector-backend qdrant --request-delay 1
python scripts/evaluate_retrieval.py --vector-backend qdrant --compare-fts \
  --json-out data/benchmark_retrieval.json \
  --markdown-out data/benchmark_retrieval.md
```

El benchmark valida el esquema de casos, calcula `Hit@k`, `Precision@k`,
`Context Recall`, `MRR` y `nDCG` con relevancia graduada, muestra latencias
media/p50/p95, agrega resultados por dificultad y etiqueta, e incluye intervalos
bootstrap del 95 %. `--compare-fts` ejecuta una comparación pareada contra la
baseline lexical FTS5. Los informes JSON y Markdown registran la configuración
exacta y el resultado de cada consulta.

Para estudios de ablación se pueden desactivar componentes por separado:

```bash
python scripts/evaluate_retrieval.py --vector-backend qdrant --no-hybrid
python scripts/evaluate_retrieval.py --vector-backend qdrant --no-mmr
python scripts/evaluate_retrieval.py --vector-backend qdrant --mmr-lambda 0.5 --rrf-k 30
```

QA completo, con respuesta generada y validación de citas:

```bash
python scripts/evaluate_answers.py
python scripts/evaluate_answers.py --retrieval-only
python scripts/evaluate_answers.py --profile precise --model gemma3:4b
```

Repetibilidad/determinismo observado del RAG:

```bash
python scripts/evaluate_determinism.py --vector-backend qdrant --profile precise --model gemma3:4b --runs 3
```

Planner NBA:

```bash
python scripts/evaluate_nba_planner.py
python scripts/evaluate_nba_planner.py --include-api
python scripts/evaluate_nba_planner.py --json-out data/nba_planner_report.json
```

Casos de evaluación:

- `config/retrieval_eval.json`: fuente y términos esperados, dificultad y
  etiquetas. Incluye consultas directas, paráfrasis, bilingües y adversariales.
- `config/qa_eval.json`: fuente, páginas, términos esperados, términos
  prohibidos y citas.
- `config/nba_planner_eval.json`: intent, equipo, jugador, ronda, conferencia,
  estadística, temporada y ranking esperados.

## Tests

Tests unitarios sin depender de Ollama para la mayoría de casos:

```bash
python -m unittest discover -s tests
```

Qué cubren:

- configuración y defaults de runtime;
- estimación de impacto;
- caché de embeddings de query;
- chunking estructural;
- detección de fuente documental;
- expansión bilingüe de queries;
- ranking, FTS5 y fusión RRF;
- helpers NBA;
- detección de intents;
- parsing de fechas y temporadas NBA;
- serialización de resultados NBA.

## Módulos internos

- `config.py`: constantes, `.env`, defaults, perfiles y variables de runtime.
- `api.py`: aplicación FastAPI, endpoints, streaming NDJSON y servidor local.
- `document_processing.py`: extracción de PDF, normalización y chunking.
- `knowledge.py`: vocabulario, aliases y glosario de recuperación.
- `sqlite_store.py`: tablas SQLite, FTS5, estado de documentos y chunks.
- `qdrant_store.py`: colección Qdrant, payload indexes, upsert y búsqueda.
- `qdrant_runtime.py`: arranque/parada local de Qdrant.
- `models.py`: tipos de dominio compartidos.
- `model_identity.py`: normalización de nombres de modelos.
- `impact.py`: cálculo aproximado de energía, CO2e y agua.
- `nba_*`: planner, entidades, herramientas, formato y respuestas de NBA Stats.
- `sources.py`: clasificación de documentos como `rules`, `cba` u `other`.

## Flujo recomendado de trabajo

Primera vez:

```bash
source .venv/bin/activate
cp config/env.example .env
docker compose up --build
docker compose run --rm api python scripts/ingest_docs.py --vector-backend qdrant
```

Desarrollo diario:

```bash
source .venv/bin/activate
python scripts/web_chat.py
```

Verificación antes de desplegar o compartir:

```bash
PYTHONPATH=.:src .venv/bin/pytest
python scripts/evaluate_retrieval.py --request-delay 1
python scripts/evaluate_nba_planner.py
```

Si has tocado prompts, ranking o generación:

```bash
python scripts/evaluate_answers.py --retrieval-only
python scripts/evaluate_answers.py --profile precise
```

## Troubleshooting

`ModuleNotFoundError: fastapi`

Activa el entorno e instala dependencias:

```bash
source .venv/bin/activate
python -m pip install -r requirements.txt
```

`Ollama no encuentra el modelo solicitado`

Descarga el modelo:

```bash
ollama pull qwen2.5:3b-instruct
```

`Qdrant no está disponible`

Arranca Docker Compose o el binario local:

```bash
docker compose up qdrant
```

`pdftotext no está disponible`

Instala Poppler:

```bash
sudo apt install poppler-utils
```

Resultados raros tras cambiar embeddings

Reindexa desde cero y usa el mismo modelo al consultar:

```bash
python scripts/ingest_docs.py --reset --embedding-model google:gemini-embedding-001
python scripts/ask_docs.py "Que dice el CBA sobre el salary cap?" --embedding-model google:gemini-embedding-001
```

Error 429 o cuota de Gemini

Reduce lotes y aumenta pausas:

```bash
python scripts/ingest_docs.py --batch-size 10 --request-delay 2 --retry-delay 60
```

## Documentación técnica del sistema

El punto de entrada a las especificaciones técnicas se encuentra en `docs/tfm/README.md`.

La matriz de funcionalidades, evidencia de pruebas, limitaciones y procedimiento
de reproduccion se mantiene en `docs/tfm/validacion_funcional.md`. La arquitectura
de ingesta versionada se detalla en `docs/tfm/escalabilidad_documental.md` y las
metricas historicas en `docs/tfm/evaluacion_rag.md`. El criterio para separar
NBA Stats, preguntas documentales y consultas mixtas se documenta en
`docs/tfm/inteligencia_enrutado_nba.md`.

Puntos fuertes para explicar:

- La recuperación no depende solo del LLM: hay fuente, páginas, FTS5, Qdrant,
  MMR, RRF y evaluación repetible.
- Las consultas vivas NBA pasan por planner semántico y herramientas concretas,
  no por selección libre del modelo.
- La API FastAPI permite enseñar contrato OpenAPI y streaming real.
- Docker Compose hace reproducible la demo con Qdrant, API y frontend.
- La estimación ambiental es configurable y se presenta como aproximación, no
  como medición eléctrica real.

Referencias metodológicas usadas en el proyecto para impacto:

- Li et al., *Making AI Less Thirsty*, arXiv:2304.03271.
- Luccioni, Viguier y Ligozat, *Estimating the Carbon Footprint of BLOOM*, JMLR
  2023.
- Luccioni, Jernite y Strubell, *Power Hungry Processing*, FAccT 2024.
- Sam Altman, *The Gentle Singularity*, 2025, para la cifra pública media de
  ChatGPT citada como contexto, con caveats.
