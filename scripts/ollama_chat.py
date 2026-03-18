#!/usr/bin/env python3
"""Chat sencillo por terminal con el modelo local de Ollama."""

from __future__ import annotations

import json
import argparse
import sys
from typing import Iterator
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

BASE_URL = "http://127.0.0.1:11434/api/chat"
DEFAULT_MODEL = "qwen2.5:3b-instruct"
FAST_OPTIONS = {
    "temperature": 0.3,
    "num_ctx": 1536,
    "num_predict": 180,
    "num_thread": 8,
}


def chat(messages: list[dict[str, str]], model: str) -> str:
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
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
    return data["message"]["content"].strip()


def chat_stream(messages: list[dict[str, str]], model: str) -> Iterator[str]:
    payload = json.dumps(
        {
            "model": model,
            "messages": messages,
            "stream": True,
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
        for raw_line in response:
            line = raw_line.decode("utf-8").strip()
            if not line:
                continue
            data = json.loads(line)
            message = data.get("message", {})
            content = message.get("content", "")
            if content:
                yield content


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Chat local por terminal con un modelo de Ollama."
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Modelo local de Ollama a utilizar. Por defecto: {DEFAULT_MODEL}",
    )
    parser.add_argument(
        "--no-stream",
        action="store_true",
        help="Desactiva el streaming y espera la respuesta completa.",
    )
    args = parser.parse_args()

    messages: list[dict[str, str]] = [
        {
            "role": "system",
            "content": "Responde siempre en espanol claro y conciso.",
        }
    ]

    print(f"Chat local con Ollama usando {args.model}. Escribe 'salir' para terminar.\n")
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
            if args.no_stream:
                answer = chat(messages, model=args.model)
                print(f"Bot > {answer}\n")
            else:
                print("Bot > ", end="", flush=True)
                collected = []
                for token in chat_stream(messages, model=args.model):
                    collected.append(token)
                    print(token, end="", flush=True)
                answer = "".join(collected).strip()
                print("\n")
        except HTTPError as exc:
            print(f"Error HTTP de Ollama: {exc.code} {exc.reason}")
            return 1
        except URLError as exc:
            print("No se pudo conectar con Ollama. Comprueba el host configurado.")
            print(f"Detalle: {exc}")
            return 1

        messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    sys.exit(main())
