from __future__ import annotations

import json
import sys
import threading
import types
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from air_rs_openai_shim import OpenAI, patch_openai, patched_openai  # noqa: E402


class _OpenAIShimTestHandler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        if self.path != "/v1/models":
            self.send_response(404)
            self.end_headers()
            return
        payload = json.dumps(
            {"object": "list", "data": [{"id": "air-model", "object": "model", "owned_by": "air-rs"}]}
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        if self.path == "/v1/chat/completions":
            resp = {
                "id": "chatcmpl-shim",
                "object": "chat.completion",
                "created": 1770000000,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": f"shim:{body['messages'][-1]['content']}"},
                        "finish_reason": "stop",
                    }
                ],
            }
        elif self.path == "/v1/embeddings":
            resp = {
                "object": "list",
                "model": body["model"],
                "data": [
                    {"object": "embedding", "index": i, "embedding": [float(len(t)), 0.25]}
                    for i, t in enumerate(body["input"])
                ],
            }
        else:
            self.send_response(404)
            self.end_headers()
            return

        payload = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: object) -> None:
        return


class TestOpenAIShim(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _OpenAIShimTestHandler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def test_direct_client_http(self) -> None:
        client = OpenAI(base_url=f"http://127.0.0.1:{self.port}/v1")
        models = client.models.list()
        self.assertEqual(models.data[0].id, "air-model")

        chat = client.chat.completions.create(
            model="air-model",
            messages=[{"role": "user", "content": "ping"}],
        )
        self.assertEqual(chat.choices[0].message.content, "shim:ping")

        emb = client.embeddings.create(model="air-embed", input=["abc", "abcdef"])
        self.assertEqual(emb.data[0].embedding, [3.0, 0.25])
        self.assertEqual(emb.data[1].embedding, [6.0, 0.25])

    def test_patch_openai_and_restore(self) -> None:
        try:
            import openai  # type: ignore[import-not-found]
        except ImportError:
            self.skipTest("openai package not installed")

        original = openai.OpenAI
        with patched_openai(base_url=f"http://127.0.0.1:{self.port}/v1"):
            client = openai.OpenAI()
            resp = client.chat.completions.create(
                model="air-model",
                messages=[{"role": "user", "content": "patched"}],
            )
            self.assertEqual(resp.choices[0].message.content, "shim:patched")
        self.assertIs(openai.OpenAI, original)

        unpatch = patch_openai(base_url=f"http://127.0.0.1:{self.port}/v1")
        unpatch()
        self.assertIs(openai.OpenAI, original)

    def test_local_engine_branch(self) -> None:
        had_real = "air_rs" in sys.modules
        orig = sys.modules.get("air_rs")
        try:
            try:
                import air_rs as real_air_rs  # type: ignore[import-not-found]
            except ImportError:
                real_air_rs = None

            if real_air_rs is None:
                mod = types.ModuleType("air_rs")

                class _Engine:
                    def __init__(self, model_path: str, vocab_size: int = 32000) -> None:
                        self.model_path = model_path

                    def generate(self, prompt: str, max_tokens: int) -> str:
                        return f"local-shim({self.model_path}):{max_tokens}"

                mod.Engine = _Engine  # type: ignore[attr-defined]
                sys.modules["air_rs"] = mod

            fixture_dir = str(Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "llama")
            client = OpenAI(model_path=fixture_dir, use_local_engine=True)
            resp = client.chat.completions.create(
                model="air-model",
                messages=[{"role": "user", "content": "hi"}],
                max_tokens=12,
            )
            self.assertTrue(len(resp.choices[0].message.content) > 0)
        finally:
            if had_real and orig is not None:
                sys.modules["air_rs"] = orig
            else:
                sys.modules.pop("air_rs", None)


if __name__ == "__main__":
    unittest.main()
