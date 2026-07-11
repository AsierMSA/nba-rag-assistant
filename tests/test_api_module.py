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


if __name__ == "__main__":
    unittest.main()
