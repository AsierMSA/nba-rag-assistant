# NBA RAG Assistant

Proyecto base para el TFM sobre un asistente RAG orientado a normativa y datos de la NBA.

## Estado actual

La version actual incluye scripts CLI, una API FastAPI con streaming NDJSON y
documentacion OpenAPI automatica, una UI web tipo chatbot y un MVP RAG sobre PDFs
normativos de la NBA con Qdrant como backend vectorial recomendado.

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
- Docker y Docker Compose para el despliegue reproducible
- Ollama ejecutandose en `http://127.0.0.1:11434`
- Modelos locales disponibles, por ejemplo `qwen2.5:3b-instruct`;
  el modo rapido usa `qwen2.5:1.5b`
- `GEMINI_API_KEY` para usar embeddings de Google en free tier (recomendado)
- Modelo de embeddings local disponible, por ejemplo `bge-m3` o `nomic-embed-text` (fallback)
- `pdftotext` disponible en el sistema
- `nba_api` para consultas vivas contra NBA Stats (incluido en `requirements.txt`)

## Uso

Preparar el entorno Python del proyecto:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Si el entorno ya existe, basta con activarlo antes de lanzar cualquier script:

```bash
source .venv/bin/activate
```

Todos los comandos de esta guia asumen que estas dentro del entorno virtual. En
Ubuntu/Debian recientes, instalar con el `python3` del sistema puede fallar por
PEP 668; usa el `.venv` del proyecto para evitarlo.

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

## Dockerizacion completa

El proyecto incluye un despliegue reproducible con `docker-compose.yml`:

- `qdrant`: base vectorial persistente.
- `api`: API FastAPI en `http://localhost:8000`.
- `frontend`: Nginx sirviendo la UI en `http://localhost:8080` y proxy de `/api`.
- `ollama`: opcional mediante perfil Compose.

Arranque usando un Ollama ya instalado en tu maquina host:

```bash
systemctl --user enable --now ollama.service  # si usas el servicio de usuario incluido en tu entorno
docker compose up --build
```

Si no usas `systemd --user`, arranca Ollama manualmente exponiendolo al bridge
de Docker:

```bash
OLLAMA_HOST=0.0.0.0:11434 ollama serve
```

Despues abre:

```text
Frontend: http://localhost:8080
API docs: http://localhost:8000/docs
OpenAPI:  http://localhost:8000/openapi.json
```

Si quieres que Compose arranque tambien Ollama:

```bash
DOCKER_OLLAMA_HOST=http://ollama:11434 docker compose --profile ollama up --build
```

En otra terminal puedes descargar los modelos dentro del contenedor:

```bash
docker compose exec ollama ollama pull qwen2.5:3b-instruct
docker compose exec ollama ollama pull qwen2.5:1.5b
docker compose exec ollama ollama pull gemma3:4b
```

Indexar los PDFs contra el Qdrant de Compose:

```bash
docker compose run --rm api python scripts/ingest_docs.py --vector-backend qdrant
```

Compose lee `.env` para variables como `GEMINI_API_KEY`. Dentro de Docker, si
quieres cambiar el runtime de Ollama usa `DOCKER_OLLAMA_HOST`; se evita reutilizar
`OLLAMA_HOST=http://127.0.0.1:11434` porque dentro de un contenedor apuntaria a
la propia API.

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
La API FastAPI (`scripts/web_chat.py`) intenta arrancar este binario
automaticamente en modo local si Qdrant no esta ya disponible. En Docker Compose,
Qdrant se ejecuta como servicio separado.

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

La recuperacion tambien puede usar modo hibrido: ranking vectorial + busqueda
exacta SQLite FTS5 fusionados con Reciprocal Rank Fusion (RRF). Esta activado
por defecto y ayuda con consultas que contienen terminos legales exactos como
`Article VII`, `Rule No. 10`, `Second Apron` o `Tax Level`.

```bash
python3 scripts/ask_docs.py "Que dice Article VII sobre Salary Cap?" --source cba
python3 scripts/ask_docs.py "Que dice Article VII sobre Salary Cap?" --source cba --no-hybrid
python3 scripts/ask_docs.py "Que dice Rule No. 10 sobre traveling?" --source rules --fts-candidates 60
```

Si usas Qdrant, la ingesta conserva tambien una copia local de chunks en SQLite
para el indice textual FTS5. Qdrant sigue siendo el backend vectorial principal.

Reranker especializado opcional:

```env
RAG_SPECIALIZED_RERANKER_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
RAG_SPECIALIZED_RERANKER_CANDIDATES=16
```

Este reranker requiere instalar `sentence-transformers`. Si no esta instalado o
el modelo falla al cargar, el sistema sigue con el ranking normal sin romper la
consulta. Para consultas puntuales tambien puedes pasarlo desde CLI:

```bash
python3 scripts/ask_docs.py "Compara luxury tax y salary cap" --source cba --specialized-reranker-model cross-encoder/ms-marco-MiniLM-L-6-v2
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

La aplicacion local se sirve con FastAPI/Uvicorn. La documentacion interactiva
queda disponible en:

```text
http://127.0.0.1:8000/docs
http://127.0.0.1:8000/openapi.json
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
Se han clasificado los Lakers para finales de conferencia?
Quien es el MVP actual de la NBA?
```

Las consultas vivas pasan por una capa semantica en `config/nba_semantics.json`:
detecta intencion (`schedule`, `scoreboard`, `standings`, `playoff_team_path`,
`mvp_candidates`, etc.), entidades NBA, ronda, conferencia, fecha y estadistica.
Despues llama una herramienta concreta de `nba_api`; el LLM no elige endpoints
libremente. Para MVP, NBA Stats no expone aqui el ganador oficial vigente, asi
que el asistente muestra lideres/candidatos por eficiencia y produccion, dejando
claro que es una referencia estadistica.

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
- **Tecnica**: mas contexto y prompt experto para usuarios que ya manejan
  salary cap, aprons, excepciones, RFA, Bird rights o reglas por secciones.

Los perfiles ajustan `top-k`, contexto, modelo sugerido y limite de salida por
consulta sin cambiar tu `.env`. La UI manda el perfil al backend, asi que no es
solo un preset visual: tambien cambia las instrucciones de respuesta.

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
RAG_QUERY_EMBED_CACHE_SIZE=512
RAG_ENABLE_HYBRID_RETRIEVAL=1
RAG_FTS_CANDIDATES=40
RAG_RRF_K=60
RAG_SPECIALIZED_RERANKER_MODEL=
RAG_SPECIALIZED_RERANKER_CANDIDATES=16
# Avanzado: dejar comentado mantiene autodeteccion segura.
# RAG_OLLAMA_NUM_GPU=999
```

Consejos practicos:

- Baja `RAG_OLLAMA_NUM_THREADS` a `8` si notas el escritorio pesado mientras responde.
- Baja `RAG_OLLAMA_NUM_PREDICT` a `256` para respuestas mas cortas y rapidas.
- Mantener `Rerank LLM` apagado ahorra una llamada extra al modelo.
- Mantener `RAG_ENABLE_QUERY_TRANSLATION=0` evita una llamada previa de traduccion
  a Ollama; las consultas usan expansion bilingue determinista.
- `RAG_QUERY_EMBED_CACHE_SIZE=512` reutiliza embeddings de preguntas repetidas
  durante la sesion web, reduciendo llamadas a Gemini/Ollama.
- `RAG_ENABLE_HYBRID_RETRIEVAL=1` combina Qdrant/SQLite vectorial con busqueda
  textual FTS5 para mejorar terminos exactos sin una llamada extra al LLM.
- Para comprobar uso real de iGPU Intel durante una respuesta: `intel_gpu_top`.

## Impacto ambiental estimado

La UI muestra un bloque **Impacto estimado** al final de cada respuesta. No es
una medicion electrica real: calcula una aproximacion a partir del tiempo de
recuperacion/generacion, una potencia local configurable y un rango de referencia
para un LLM grande en cloud. El rango por defecto representa una consulta
frontier/larga, no la media oficial de ChatGPT publicada por OpenAI.

Por defecto usa supuestos conservadores y editables:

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

Interpretacion:

- `RAG local` estima Wh, gramos de CO2e y litros/ml de agua asociados a esa
  consulta.
- `Frente a LLM grande cloud` muestra un rango de ahorro aproximado frente a
  el escenario cloud configurado. OpenAI ha publicado una media de ChatGPT de
  0.34 Wh y 0.000085 galones de agua por consulta, pero esa cifra no desglosa
  modelo, longitud ni tipo de tarea; Anthropic tampoco ofrece una tabla publica
  equivalente por consulta. Por eso el proyecto lo presenta como rango
  configurable, no como cifra absoluta.
- Para defender el TFM, lo mas solido es medir tu equipo con un wattimetro o
  herramienta de energia, actualizar `RAG_IMPACT_LOCAL_ACTIVE_WATTS`, y mantener
  el rango cloud como escenario de comparacion.

Referencias utiles para justificar la metodologia:

- Li et al., [*Making AI Less Thirsty*](https://arxiv.org/abs/2304.03271)
  (arXiv:2304.03271), propone estimar huella hidrica de IA y advierte que depende
  de ubicacion, tiempo, WUE y energia.
- Luccioni, Viguier y Ligozat,
  [*Estimating the Carbon Footprint of BLOOM*](https://jmlr.org/papers/v24/23-0069.html)
  (JMLR 2023), mide entrenamiento e inferencia y remarca la dificultad de estimar
  carbono con precision.
- Luccioni, Jernite y Strubell,
  [*Power Hungry Processing*](https://arxiv.org/abs/2311.16863)
  (FAccT 2024 / arXiv:2311.16863), compara coste energetico de inferencia en
  sistemas de ML y muestra que los modelos generativos multiproposito son mas
  costosos.
- Sam Altman, [*The Gentle Singularity*](https://blog.samaltman.com/the-gentle-singularity)
  (2025), publica la media citada para ChatGPT; [DCD](https://www.datacenterdynamics.com/en/news/sam-altman-chatgpt-queries-consume-034-watt-hours-of-electricity-and-0000085-gallons-of-water/)
  resume caveats como que no se especifica tipo de consulta, entrenamiento ni
  variacion entre centros de datos.

## Optimizaciones recientes

- La logica de recuperacion vive ahora en `retrieve_context`, compartida por CLI
  y UI.
- Las consultas reutilizan una cache del indice SQLite mientras el archivo no
  cambie.
- La ingesta solicita embeddings por lotes a Ollama usando `--batch-size`,
  reduciendo llamadas HTTP frente a la version chunk a chunk.
- La UI usa streaming local para mostrar la respuesta mientras se genera.
- La parte web corre ahora sobre FastAPI, con validacion Pydantic y OpenAPI
  automatico para defensa academica y pruebas de integracion.
- Docker Compose orquesta Qdrant, API, frontend Nginx y Ollama opcional para
  reproducibilidad completa.
- Ollama recibe parametros de runtime desde `.env` y expone diagnostico de
  aceleracion local en la UI.
- La UI incluye perfiles Rapida/Normal/Precisa y muestra conteos reales de
  Qdrant por documento cuando el backend vectorial esta activo.
- Nuevo perfil **Tecnica** para respuestas mas utiles a usuarios con conocimiento
  avanzado de CBA/reglas NBA.
- La consulta cachea embeddings de pregunta repetida durante la sesion.
- La UI muestra impacto estimado por respuesta: Wh, CO2e, agua y ahorro frente
  a un rango configurable de LLM grande en cloud.
- La recuperacion hibrida fusiona ranking vectorial y SQLite FTS5 con RRF.
- Nueva capa semantica para consultas NBA actuales: planner evaluable de
  partidos, resultados, playoffs, rosters, jugadores, clasificacion y MVP proxy.
- Nuevo script `scripts/evaluate_answers.py` para medir QA: fuente/paginas,
  terminos esperados, terminos prohibidos y citas validas.

## Tests

Pruebas unitarias del core RAG sin depender de Ollama:

```bash
python3 -m unittest discover -s tests
```

Evaluacion rapida de recuperacion contra Qdrant:

```bash
python3 scripts/evaluate_retrieval.py
```

Evaluacion de respuestas con dataset QA:

```bash
python3 scripts/evaluate_answers.py --retrieval-only
python3 scripts/evaluate_answers.py --model gemma3:4b --profile precise
```

Evaluacion del planner semantico NBA:

```bash
python3 scripts/evaluate_nba_planner.py
python3 scripts/evaluate_nba_planner.py --include-api --json-out reports/nba_planner_report.json
```

El informe muestra exactitud agregada, latencias del planner, matriz
`expected -> actual`, cobertura de intents registrados y casos fallidos. Con
`--include-api` tambien mide latencias y errores reales de NBA Stats.

Chequeo de tipos con la configuracion movida a `config/`:

```bash
pyright -p config/pyrightconfig.json
```

## Siguiente paso recomendado

Crear un pequeno conjunto de evaluacion con preguntas esperadas, fuentes correctas
y metricas simples de recuperacion para comparar configuraciones de chunking,
`top-k` y modelos locales.
