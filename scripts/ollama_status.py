#!/usr/bin/env python3
"""Comprueba si el servidor local de Ollama está activo y lista modelos."""

from __future__ import annotations

import json
import sys
from urllib.error import URLError
from urllib.request import urlopen

BASE_URL = "http://127.0.0.1:11434"


def fetch_json(path: str) -> dict:
    with urlopen(f"{BASE_URL}{path}") as response:
        return json.load(response)


def main() -> int:
    try:
        tags = fetch_json("/api/tags")
    except URLError as exc:
        print(f"No se pudo conectar con Ollama en {BASE_URL}")
        print(f"Detalle: {exc}")
        return 1

    models = tags.get("models", [])
    print("Servidor Ollama activo en http://127.0.0.1:11434.")
    if not models:
        print("No hay modelos descargados.")
        return 0

    print("Modelos disponibles:")
    for model in models:
        name = model.get("name", "desconocido")
        size = model.get("size", 0) / (1024 ** 3)
        print(f"- {name} ({size:.2f} GB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
