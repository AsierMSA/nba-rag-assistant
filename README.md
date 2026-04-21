# NBA RAG Assistant

Proyecto base para el TFM sobre un asistente RAG orientado a normativa y datos de la NBA.

## Estado actual

Esta primera version incluye scripts sencillos en Python para probar un modelo local
ejecutado con Ollama y un MVP inicial de RAG sobre PDFs normativos de la NBA.

## Estructura

```text
nba-rag-assistant/
├── README.md
├── .gitignore
├── data/
├── docs/
├── src/
├── tests/
└── scripts/
    ├── ask_docs.py
    ├── ingest_docs.py
    ├── ollama_chat.py
    ├── ollama_prompt.py
    └── ollama_status.py
```

## Requisitos

- Python 3.10 o superior
- Ollama ejecutandose en `http://127.0.0.1:11434`
- Modelos locales disponibles, por ejemplo `qwen2.5:3b-instruct` y `llama3.1`
- `GEMINI_API_KEY` para usar embeddings de Google en free tier (recomendado)
- Modelo de embeddings local disponible, por ejemplo `nomic-embed-text` (fallback)
- `pdftotext` disponible en el sistema

## Uso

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
python3 scripts/ingest_docs.py --embedding-model nomic-embed-text
```

Por defecto el proyecto usa `google:auto-free`, que intenta el embedding de
Gemini mas avanzado disponible en free tier y, si no se puede, hace fallback
al embedding local (`nomic-embed-text`). Si cambias el modelo de embeddings,
reindexa con `--reset` y usa ese mismo modelo al consultar. Ejemplo fijando
Gemini manualmente:

```bash
export GEMINI_API_KEY="tu_api_key"
python3 scripts/ingest_docs.py --reset --embedding-model google:gemini-embedding-001 --batch-size 10 --request-delay 2
python3 scripts/ask_docs.py "Que dice el CBA sobre el salary cap?" --embedding-model google:gemini-embedding-001
```

Para la capa gratuita de Gemini conviene empezar conservador: `--batch-size 10`
agrupa 10 fragmentos por peticion y `--request-delay 2` deja respirar la API
entre lotes. Si aparece un 429, la ingesta espera y reintenta automaticamente;
puedes suavizarla mas con `--request-delay 5 --retry-delay 60`.

Hacer preguntas sobre la normativa cargada:

```bash
python3 scripts/ask_docs.py "Que dice el CBA sobre el salary cap?"
python3 scripts/ask_docs.py "Que dice el CBA sobre el salary cap?" --top-k 1 --max-chunk-chars 220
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
de chat y embeddings desde desplegables.

## Optimizaciones recientes

- La logica de recuperacion vive ahora en `retrieve_context`, compartida por CLI
  y UI.
- Las consultas reutilizan una cache del indice SQLite mientras el archivo no
  cambie.
- La ingesta solicita embeddings por lotes a Ollama usando `--batch-size`,
  reduciendo llamadas HTTP frente a la version chunk a chunk.
- La UI usa streaming local para mostrar la respuesta mientras se genera.

## Tests

Pruebas unitarias del core RAG sin depender de Ollama:

```bash
python3 -m unittest discover -s tests
```

## Siguiente paso recomendado

Crear un pequeno conjunto de evaluacion con preguntas esperadas, fuentes correctas
y metricas simples de recuperacion para comparar configuraciones de chunking,
`top-k` y modelos locales.
