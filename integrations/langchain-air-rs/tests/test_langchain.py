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

from langchain_air_rs import AirRSEmbeddings, ChatAirRS  # noqa: E402

try:
    from langchain_core.messages import HumanMessage, SystemMessage
except ImportError:
    from langchain_air_rs import BaseMessage as HumanMessage  # type: ignore[assignment]

    class SystemMessage(HumanMessage):  # type: ignore[no-redef,misc]
        type: str = "system"


class _AirTestHandler(BaseHTTPRequestHandler):
    requests: list[tuple[str, dict]] = []

    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        self.__class__.requests.append((self.path, body))

        if self.path == "/v1/chat/completions":
            user_text = body["messages"][-1]["content"]
            resp = {
                "id": "chatcmpl-air-test",
                "object": "chat.completion",
                "created": 1770000000,
                "model": body["model"],
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": f"echo:{user_text}|END|trailing"},
                        "finish_reason": "stop",
                    }
                ],
            }
        elif self.path == "/v1/embeddings":
            inputs = body["input"]
            if isinstance(inputs, str):
                inputs = [inputs]
            resp = {
                "object": "list",
                "model": body["model"],
                "data": [
                    {
                        "object": "embedding",
                        "index": idx,
                        "embedding": [float(len(text)), float(idx + 1), 0.5],
                    }
                    for idx, text in enumerate(inputs)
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


class TestLangChainAirRS(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        _AirTestHandler.requests.clear()
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _AirTestHandler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def test_chat_invoke_http_and_stop(self) -> None:
        chat = ChatAirRS(model="qwen3-next", base_url=f"http://127.0.0.1:{self.port}/v1")
        msg = chat.invoke(
            [SystemMessage(content="be concise"), HumanMessage(content="hello air")],
            stop=["|END|"],
        )
        self.assertEqual(msg.content, "echo:hello air")
        path, req = _AirTestHandler.requests[-1]
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(req["model"], "qwen3-next")
        self.assertEqual(req["messages"][0]["role"], "system")
        self.assertEqual(req["messages"][1]["role"], "user")

    def test_embeddings_http(self) -> None:
        emb = AirRSEmbeddings(model="bge-small", base_url=f"http://127.0.0.1:{self.port}/v1")
        docs = emb.embed_documents(["alpha", "beta123"])
        self.assertEqual(docs, [[5.0, 1.0, 0.5], [7.0, 2.0, 0.5]])
        q = emb.embed_query("hi")
        self.assertEqual(q, [2.0, 1.0, 0.5])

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
                        self.vocab_size = vocab_size

                    def generate(self, prompt: str, max_tokens: int) -> str:
                        return f"local({self.model_path},{max_tokens}):{prompt}"

                mod.Engine = _Engine  # type: ignore[attr-defined]
                sys.modules["air_rs"] = mod

            fixture_path = str(Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "llama")
            chat = ChatAirRS(model="local-test", model_path=fixture_path, use_local_engine=True, max_tokens=4)
            out = chat.invoke([HumanMessage(content="ping")])
            self.assertTrue(len(out.content) > 0)
        finally:
            if had_real and orig is not None:
                sys.modules["air_rs"] = orig
            else:
                sys.modules.pop("air_rs", None)


if __name__ == "__main__":
    unittest.main()
