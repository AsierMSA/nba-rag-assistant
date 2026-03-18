#!/usr/bin/env python3
"""Envia un prompt unico a Ollama y muestra la respuesta."""

from __future__ import annotations

import argparse
import json
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

BASE_URL = "http://127.0.0.1:11434/api/generate"
FAST_OPTIONS = {
    "temperature": 0.2,
    "num_ctx": 1024,
    "num_predict": 120,
    "num_thread": 8,
}


def generate(model: str, prompt: str) -> str:
    payload = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "stream": False,
            "options": FAST_OPTIONS,
        }
    ).encode("utf-8")
    request = Request(
        BASE_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urlopen(request) as response:
        data = json.load(response)
    return data["response"].strip()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Lanza una consulta de prueba contra Ollama."
    )
    parser.add_argument(
        "prompt",
        help='Texto de entrada. Ejemplo: "Resume que es un RAG en una frase."',
    )
    parser.add_argument(
        "--model",
        default="qwen2.5:3b-instruct",
        help="Modelo local de Ollama a utilizar. Por defecto: qwen2.5:3b-instruct",
    )
    args = parser.parse_args()

    try:
        response = generate(args.model, args.prompt)
    except HTTPError as exc:
        print(f"Error HTTP de Ollama: {exc.code} {exc.reason}")
        return 1
    except URLError as exc:
        print("No se pudo conectar con Ollama. Comprueba el host configurado y que el servidor sigue activo.")
        print(f"Detalle: {exc}")
        return 1

    print(response)
    return 0


if __name__ == "__main__":
    sys.exit(main())
