# NBA RAG Assistant

Proyecto base para el TFM sobre un asistente RAG orientado a normativa y datos de la NBA.

## Estado actual

Esta primera version incluye scripts sencillos en Python para probar un modelo local
ejecutado con Ollama y un MVP inicial de RAG sobre PDFs normativos de la NBA.

## Estructura

```text
nba-rag-assistant/
├── assets/
│   └── branding/
├── config/
│   ├── env.example
│   └── pyrightconfig.json
├── data/
├── docs/
│   └── tfm/
│       └── EXPLICACION_TFM.md
├── src/
│   └── ragcore/
├── tests/
├── scripts/
    ├── ask_docs.py
    ├── ingest_docs.py
    ├── migrate_sqlite_to_qdrant.py
    ├── ollama_chat.py
    ├── ollama_prompt.py
    └── ollama_status.py
└── web/
```

## Requisitos

- Python 3.10 o superior
- Ollama ejecutandose en `http://127.0.0.1:11434`
- Modelos locales disponibles, por ejemplo `qwen2.5:3b-instruct`;
  el modo rapido usa `qwen2.5:1.5b`
- `GEMINI_API_KEY` para usar embeddings de Google en free tier (recomendado)
- Modelo de embeddings local disponible, por ejemplo `bge-m3` o `nomic-embed-text` (fallback)
- `pdftotext` disponible en el sistema
- `nba_api` para consultas vivas contra NBA Stats (incluido en `requirements.txt`)

## Uso

Configurar Gemini una vez:

```bash
cp config/env.example .env
```

Edita `.env` y deja la clave asi:

```env
GEMINI_API_KEY=tu_api_key
```

Las comillas son opcionales mientras la clave no tenga espacios. El proyecto
carga `.env` automaticamente al ejecutar los scripts, y `.gitignore` evita que
ese archivo se comitee.

Comprobar estado del servidor y modelos:

```bash
python3 scripts/ollama_status.py
```

Enviar una consulta unica:

```bash
python3 scripts/ollama_prompt.py "Resume que es un sistema RAG en una frase."
python3 scripts/ollama_prompt.py "Resume que es un sistema RAG en una frase." --model llama3.1
```

Abrir un chat por terminal:

```bash
python3 scripts/ollama_chat.py
python3 scripts/ollama_chat.py --model llama3.1
python3 scripts/ollama_chat.py --no-stream
```

Indexar los PDFs de `docs/` para RAG:

```bash
python3 scripts/ingest_docs.py
```

La indexacion es incremental: reutiliza documentos sin cambios y guarda en SQLite
el tamano, la fecha de modificacion, la version de indice, el modelo de embeddings
y la configuracion de chunking. Tambien elimina del indice documentos que ya no
esten en `docs/`.

Opciones utiles de ingesta:

```bash
python3 scripts/ingest_docs.py --dry-run
python3 scripts/ingest_docs.py --force
python3 scripts/ingest_docs.py --reset
python3 scripts/ingest_docs.py --chunk-size 1000 --overlap 250
python3 scripts/ingest_docs.py --embedding-model google:auto-free
python3 scripts/ingest_docs.py --reset --embedding-model google:gemini-embedding-001
python3 scripts/ingest_docs.py --embedding-model bge-m3
python3 scripts/ingest_docs.py --embedding-model bge-m3 --batch-size 64
python3 scripts/ingest_docs.py --embedding-model nomic-embed-text
```

Por defecto el proyecto usa `google:auto-free`, que intenta el embedding de
Gemini mas avanzado disponible en free tier y, si no se puede, hace fallback
al mejor embedding local instalado (`bge-m3`, `mxbai-embed-large`,
`snowflake-arctic-embed` o `nomic-embed-text`). Si cambias el modelo de embeddings,
reindexa con `--reset` y usa ese mismo modelo al consultar. Ejemplo fijando
Gemini manualmente:

```bash
python3 scripts/ingest_docs.py --reset --embedding-model google:gemini-embedding-001
python3 scripts/ask_docs.py "Que dice el CBA sobre el salary cap?" --embedding-model google:gemini-embedding-001
```

La ingesta usa `RETRIEVAL_DOCUMENT` para fragmentos de PDF, `RETRIEVAL_QUERY`
para preguntas y anade titulos por documento/pagina a los embeddings para
mejorar la recuperacion semantica.

El chunking intenta respetar la estructura de documentos normativos: elimina
cabeceras/pies repetidos de pagina, detecta reglas, articulos y secciones, y
anade contexto `Document`, `Section` y `Pages` a cada chunk. El solapamiento
por defecto es moderado para evitar fragmentos que empiecen en mitad de palabra
o frase.

La ingesta mantiene una cache local de embeddings en SQLite por modelo, titulo
y hash de contenido. Si el proceso se corta o repites una reindexacion con los
mismos chunks, reutiliza lo ya calculado. Puedes desactivarla con
`--no-embedding-cache`.

Para la capa gratuita de Gemini, la ingesta usa por defecto `--batch-size 20`
y `--request-delay 1`. Si aparece un 429, espera y reintenta automaticamente;
puedes suavizarla mas con `--batch-size 10 --request-delay 2 --retry-delay 60`.

## Base vectorial (Qdrant) - recomendado

Este proyecto soporta **Qdrant** como base vectorial (estado del arte, muy eficiente).

### 1) Instalar y arrancar Qdrant (sin Docker)

- Descarga el binario apropiado desde el repositorio oficial de Qdrant y descomprímelo.
- Arráncalo apuntando a un directorio persistente, por ejemplo:

```bash
mkdir -p data/qdrant
QDRANT__STORAGE__STORAGE_PATH=./data/qdrant ./tools/qdrant/bin/qdrant --disable-telemetry
```

Por defecto escucha en `http://127.0.0.1:6333`.
La UI web (`scripts/web_chat.py`) intenta arrancar este binario automaticamente
si Qdrant no esta ya disponible.

### 2) Configurar variables de entorno

Exporta estas variables (puedes ponerlas en tu `.env`):

```bash
QDRANT_URL="http://127.0.0.1:6333"
QDRANT_COLLECTION="nba_chunks"
RAG_VECTOR_BACKEND="qdrant"
```

### 3) Migrar tu índice actual de SQLite a Qdrant (sin re-embeddings)

Si ya tienes `data/rag_index.db` indexado, migra así:

```bash
python3 scripts/migrate_sqlite_to_qdrant.py --reset
```

### 4) Indexar directamente en Qdrant a partir de ahora

```bash
python3 scripts/ingest_docs.py --vector-backend qdrant
```

### 5) Consultar usando Qdrant

Por defecto, el proyecto esta pensado para usar Qdrant como backend principal
si `RAG_VECTOR_BACKEND=qdrant` esta en `.env`. SQLite queda como respaldo simple
para tests o pruebas puntuales.

Hacer preguntas sobre la normativa cargada:

```bash
python3 scripts/ask_docs.py "Que dice el CBA sobre el salary cap?"
python3 scripts/ask_docs.py "Que dice el CBA sobre el salary cap?" --top-k 1 --max-chunk-chars 220
python3 scripts/ask_docs.py "Compara luxury tax y salary cap en el CBA." --source cba --top-k 7
```

Por defecto la recuperacion usa ranking semantico, senales lexicales y MMR sin
re-ranking con LLM para responder mas rapido. Si quieres priorizar calidad sobre
latencia en una consulta concreta, activa el re-ranking:

```bash
python3 scripts/ask_docs.py "Compara luxury tax y salary cap en el CBA." --source cba --top-k 7 --rerank
```

Forzar el PDF de reglas o el CBA:

```bash
python3 scripts/ask_docs.py "What is a traveling violation?" --source rules --top-k 2
python3 scripts/ask_docs.py "What is the salary cap?" --source cba --top-k 3
python3 scripts/ask_docs.py "What is the salary cap?" --source cba --top-k 3 --model llama3.1
```

Ver solo el contexto recuperado, sin generar respuesta:

```bash
python3 scripts/ask_docs.py "What is a traveling violation?" --source rules --top-k 1 --context-only
```

Abrir la UI web tipo chatbot:

```bash
python3 scripts/web_chat.py
```

Despues abre:

```text
http://127.0.0.1:8000
```

La interfaz permite consultar en modo respuesta, ver solo fuentes recuperadas,
comparar reglas y CBA, cambiar `top-k`, seleccionar fuente y escoger modelos
de chat y embeddings desde desplegables. El toggle `Rerank LLM` esta apagado
por defecto; activarlo puede mejorar el orden de fuentes, pero aumenta la
latencia en CPU.

La UI tambien detecta preguntas que requieren datos vivos de NBA Stats y llama
automaticamente a la API de la NBA mediante `nba_api`. Ejemplos:

```text
clasificacion NBA actual
partidos de hoy Lakers
ultimos partidos de Boston Celtics
stats de LeBron James esta temporada
roster de Dallas Mavericks
```

Para preguntas puramente estadisticas evita la busqueda en PDFs y muestra una
tarjeta compacta con los datos devueltos por la API. Si la pregunta mezcla datos
vivos con normativa, por ejemplo CBA o reglas, combina el contexto documental
con el bloque `NBA API`.

Perfiles recomendados de respuesta:

- **Rapida**: modelo ligero, menos fuentes y salida corta. Ideal para preguntas
  directas.
- **Normal**: equilibrio entre foco y detalle. Recomendado para uso diario.
- **Precisa**: mas contexto y salida mas amplia. Util para comparaciones o
  preguntas legales con varias condiciones.

Los perfiles ajustan `top-k`, contexto, modelo sugerido y limite de salida por
consulta sin cambiar tu `.env`.

## Rendimiento local y GPU

El proyecto deja Ollama en modo seguro por defecto: no fuerza GPU ni drivers.
Si el sistema tiene `/dev/dri/renderD*` y una iGPU Intel/AMD/NVIDIA, la UI web
muestra un bloque **Aceleracion** con el diagnostico local. En equipos con iGPU
Intel, Ollama solo usara GPU si tu instalacion/backend lo soporta; si no, seguira
por CPU sin romper nada.

Variables opcionales para `.env`:

```env
RAG_OLLAMA_NUM_THREADS=12
RAG_OLLAMA_NUM_CTX=2048
RAG_OLLAMA_NUM_PREDICT=512
RAG_OLLAMA_KEEP_ALIVE=5m
RAG_ENABLE_QUERY_TRANSLATION=0
# Avanzado: dejar comentado mantiene autodeteccion segura.
# RAG_OLLAMA_NUM_GPU=999
```

Consejos practicos:

- Baja `RAG_OLLAMA_NUM_THREADS` a `8` si notas el escritorio pesado mientras responde.
- Baja `RAG_OLLAMA_NUM_PREDICT` a `256` para respuestas mas cortas y rapidas.
- Mantener `Rerank LLM` apagado ahorra una llamada extra al modelo.
- Mantener `RAG_ENABLE_QUERY_TRANSLATION=0` evita una llamada previa de traduccion
  a Ollama; las consultas usan expansion bilingue determinista.
- Para comprobar uso real de iGPU Intel durante una respuesta: `intel_gpu_top`.

## Optimizaciones recientes

- La logica de recuperacion vive ahora en `retrieve_context`, compartida por CLI
  y UI.
- Las consultas reutilizan una cache del indice SQLite mientras el archivo no
  cambie.
- La ingesta solicita embeddings por lotes a Ollama usando `--batch-size`,
  reduciendo llamadas HTTP frente a la version chunk a chunk.
- La UI usa streaming local para mostrar la respuesta mientras se genera.
- Ollama recibe parametros de runtime desde `.env` y expone diagnostico de
  aceleracion local en la UI.
- La UI incluye perfiles Rapida/Normal/Precisa y muestra conteos reales de
  Qdrant por documento cuando el backend vectorial esta activo.

## Tests

Pruebas unitarias del core RAG sin depender de Ollama:

```bash
python3 -m unittest discover -s tests
```

Evaluacion rapida de recuperacion contra Qdrant:

```bash
python3 scripts/evaluate_retrieval.py
```

Chequeo de tipos con la configuracion movida a `config/`:

```bash
pyright -p config/pyrightconfig.json
```

## Siguiente paso recomendado

Crear un pequeno conjunto de evaluacion con preguntas esperadas, fuentes correctas
y metricas simples de recuperacion para comparar configuraciones de chunking,
`top-k` y modelos locales.
