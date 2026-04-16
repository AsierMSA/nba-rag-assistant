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
- Modelo de embeddings local disponible, por ejemplo `nomic-embed-text`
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
python3 scripts/ingest_docs.py --embedding-model nomic-embed-text
```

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

## Tests

Pruebas unitarias del core RAG sin depender de Ollama:

```bash
python3 -m unittest discover -s tests
```

## Siguiente paso recomendado

Crear un pequeno conjunto de evaluacion con preguntas esperadas, fuentes correctas
y metricas simples de recuperacion para comparar configuraciones de chunking,
`top-k` y modelos locales.
