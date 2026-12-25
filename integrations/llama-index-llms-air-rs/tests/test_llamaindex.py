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

from llama_index.llms.air_rs import AirRS, AirRSEmbedding, ChatMessage, MessageRole  # noqa: E402


class _LlamaIndexTestHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        if self.path == "/v1/chat/completions":
            last = body["messages"][-1]["content"]
            resp = {
                "id": "chatcmpl-li-test",
                "object": "chat.completion",
                "created": 1770000000,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": f"li:{last}"},
                        "finish_reason": "stop",
                    }
                ],
            }
        elif self.path == "/v1/embeddings":
            inputs = body["input"]
            resp = {
                "object": "list",
                "data": [
                    {"index": i, "embedding": [float(len(t)), 1.0]}
                    for i, t in enumerate(inputs)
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


class TestLlamaIndexAirRS(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _LlamaIndexTestHandler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def test_complete_stream_and_chat(self) -> None:
        llm = AirRS(model="gemma-3-27b", base_url=f"http://127.0.0.1:{self.port}/v1", max_tokens=64)
        self.assertEqual(llm.metadata.model_name, "gemma-3-27b")
        self.assertTrue(llm.metadata.is_chat_model)

        comp = llm.complete("summarize")
        self.assertEqual(comp.text, "li:summarize")

        chunks = list(llm.stream_complete("stream-me"))
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].delta, "li:stream-me")

        chat_resp = llm.chat([ChatMessage(role=MessageRole.USER, content="hi")])
        self.assertEqual(chat_resp.message.content, "li:hi")

    def test_embeddings(self) -> None:
        embed = AirRSEmbedding(base_url=f"http://127.0.0.1:{self.port}/v1")
        self.assertEqual(embed.get_query_embedding("abc"), [3.0, 1.0])
        self.assertEqual(embed.get_text_embedding_batch(["a", "abcd"]), [[1.0, 1.0], [4.0, 1.0]])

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
                        return f"engine:{self.model_path}:{max_tokens}"

                mod.Engine = _Engine  # type: ignore[attr-defined]
                sys.modules["air_rs"] = mod

            fixture_dir = str(Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "llama")
            llm = AirRS(model_path=fixture_dir, use_local_engine=True, max_tokens=8)
            resp = llm.complete("test")
            self.assertTrue(len(resp.text) > 0)
        finally:
            if had_real and orig is not None:
                sys.modules["air_rs"] = orig
            else:
                sys.modules.pop("air_rs", None)


if __name__ == "__main__":
    unittest.main()
