#!/usr/bin/env python3
"""Chat sencillo por terminal con el modelo local de Ollama."""

from __future__ import annotations

import json
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

BASE_URL = "http://127.0.0.1:11434/api/chat"
MODEL = "llama3.1"


def chat(messages: list[dict[str, str]]) -> str:
    payload = json.dumps(
        {
            "model": MODEL,
            "messages": messages,
            "stream": False,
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
    return data["message"]["content"].strip()


def main() -> int:
    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": "Responde siempre en espanol claro y conciso.",
        }
    ]

    print("Chat local con Ollama. Escribe 'salir' para terminar.\n")
    while True:
        try:
            user_input = input("Tu > ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nSaliendo.")
            return 0

        if not user_input:
            continue
        if user_input.lower() in {"salir", "exit", "quit"}:
            print("Saliendo.")
            return 0

        messages.append({"role": "user", "content": user_input})

        try:
            answer = chat(messages)
        except HTTPError as exc:
            print(f"Error HTTP de Ollama: {exc.code} {exc.reason}")
            return 1
        except URLError as exc:
            print("No se pudo conectar con Ollama.")
            print(f"Detalle: {exc}")
            return 1

        print(f"Bot > {answer}\n")
        messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    sys.exit(main())
