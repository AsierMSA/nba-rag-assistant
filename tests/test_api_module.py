from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from ragcore.api import app  # noqa: E402
from scripts import web_chat  # noqa: E402


class ApiModuleTests(unittest.TestCase):
    def test_api_routes_are_registered(self) -> None:
        paths = {route.path for route in app.routes}

        self.assertIn("/", paths)
        self.assertIn("/api/health", paths)
        self.assertIn("/api/status", paths)
        self.assertIn("/api/models", paths)
        self.assertIn("/api/ask-stream", paths)
        self.assertIn("/api/documents/upload", paths)
        self.assertIn("/api/documents/upload-batch", paths)

    def test_web_chat_wrapper_reexports_app(self) -> None:
        self.assertIs(web_chat.app, app)

    def test_web_ui_exposes_persistent_chat_history_controls(self) -> None:
        html = (PROJECT_ROOT / "web" / "index.html").read_text(encoding="utf-8")

        self.assertIn('id="chatHistoryList"', html)
        self.assertIn('id="newChatButton"', html)

    def test_web_ui_persists_and_restores_chat_sessions(self) -> None:
        javascript = (PROJECT_ROOT / "web" / "static" / "app.js").read_text(
            encoding="utf-8"
        )

        self.assertIn('CHAT_HISTORY_STORAGE_KEY = "nba-rag-chat-history-v1"', javascript)
        self.assertIn("localStorage.setItem(CHAT_HISTORY_STORAGE_KEY", javascript)
        self.assertIn("openChatSession(initialChat.id)", javascript)


if __name__ == "__main__":
    unittest.main()
