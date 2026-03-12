# NBA RAG Assistant

Proyecto base para el TFM sobre un asistente RAG orientado a normativa y datos de la NBA.

## Estado actual

Esta primera version incluye scripts sencillos en Python para probar un modelo local
ejecutado con Ollama.

## Estructura

```text
nba-rag-assistant/
├── README.md
├── .gitignore
└── scripts/
    ├── ollama_chat.py
    ├── ollama_prompt.py
    └── ollama_status.py
```

## Requisitos

- Python 3.10 o superior
- Ollama instalado y ejecutandose en `http://127.0.0.1:11434`
- Modelo local disponible, por ejemplo `llama3.1`

## Uso

Comprobar estado del servidor y modelos:

```bash
python3 scripts/ollama_status.py
```

Enviar una consulta unica:

```bash
python3 scripts/ollama_prompt.py "Resume que es un sistema RAG en una frase."
```

Abrir un chat por terminal:

```bash
python3 scripts/ollama_chat.py
```

## Siguiente paso recomendado

Anadir una carpeta para ingestion de PDFs y otra para el pipeline RAG del TFM.
