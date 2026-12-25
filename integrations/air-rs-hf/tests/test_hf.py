from __future__ import annotations

import json
import sys
import tempfile
import threading
import types
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from air_rs_hf import AutoModelForCausalLM, AutoTokenizer  # noqa: E402


class _HFServerHandler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        length = int(self.headers.get("Content-Length", "0"))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        if self.path != "/v1/chat/completions":
            self.send_response(404)
            self.end_headers()
            return
        prompt = body["messages"][-1]["content"]
        resp = {
            "id": "chatcmpl-hf",
            "object": "chat.completion",
            "created": 1770000000,
            "model": body["model"],
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": f"hf:{prompt}"},
                    "finish_reason": "stop",
                }
            ],
        }
        payload = json.dumps(resp).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, format: str, *args: object) -> None:
        return


class TestAirRSHF(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), _HFServerHandler)
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls) -> None:
        cls.server.shutdown()
        cls.server.server_close()

    def test_tokenizer_roundtrip_and_local_files(self) -> None:
        tok = AutoTokenizer.from_pretrained("air-rs/qwen3")
        batch = tok(["hello", "world!"], padding=True)
        self.assertEqual(len(batch.input_ids[0]), len(batch.input_ids[1]))
        self.assertEqual(tok.batch_decode(batch.input_ids), ["hello", "world!"])

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "tokenizer_config.json").write_text(
                json.dumps({"eos_token": "<|endoftext|>", "pad_token": "<|pad|>"}),
                encoding="utf-8",
            )
            (p / "tokenizer.json").write_text(
                json.dumps({"model": {"vocab": {"<|pad|>": 0, "<|endoftext|>": 1, "hello": 2, "air": 3}}}),
                encoding="utf-8",
            )
            local_tok = AutoTokenizer.from_pretrained(p)
            self.assertEqual(local_tok.eos_token_id, 1)
            ids = local_tok.encode("hello air", add_special_tokens=False)
            self.assertEqual(ids, [2, 3])
            self.assertEqual(local_tok.decode(ids), "hello air")

    def test_automodel_http_generate(self) -> None:
        tok = AutoTokenizer.from_pretrained("air-rs/qwen3")
        model = AutoModelForCausalLM.from_pretrained(
            "air-rs/qwen3",
            base_url=f"http://127.0.0.1:{self.port}/v1",
        )
        encoded = tok("ping", add_special_tokens=True)
        out_ids = model.generate(encoded.input_ids, tokenizer=tok, max_new_tokens=16)
        self.assertEqual(tok.decode(out_ids[0]), "hf:ping")

    def test_automodel_local_engine(self) -> None:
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
                        return f"{prompt} -> ok({max_tokens})"

                mod.Engine = _Engine  # type: ignore[attr-defined]
                sys.modules["air_rs"] = mod

            fixture_dir = str(Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "llama")
            tok = AutoTokenizer.from_pretrained(fixture_dir)
            model = AutoModelForCausalLM.from_pretrained(fixture_dir)
            out_ids = model.generate(prompt="hello", tokenizer=tok, max_new_tokens=8)
            self.assertTrue(len(tok.decode(out_ids[0])) > 0)
        finally:
            if had_real and orig is not None:
                sys.modules["air_rs"] = orig
            else:
                sys.modules.pop("air_rs", None)


if __name__ == "__main__":
    unittest.main()
