"""Pytest plugin providing `air_rs_engine` and `air_rs_server` fixtures."""

from __future__ import annotations

import json
import os
import shutil
import socket
import subprocess
import threading
import time
import urllib.error
import urllib.request
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable, Iterator

try:
    import pytest  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - allows standalone import/testing without pytest
    pytest = None


def _fixture(*args: Any, **kwargs: Any) -> Any:
    if pytest is not None:
        return pytest.fixture(*args, **kwargs)

    def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
        return fn

    return _decorator


def _import_air_rs() -> Any | None:
    try:
        import air_rs  # type: ignore[import-not-found]

        return air_rs
    except ImportError:
        return None


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _wait_for_models(base_url: str, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    url = f"{base_url.rstrip('/')}/models"
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=0.5) as resp:
                if resp.status == 200:
                    return
        except Exception as exc:  # noqa: BLE001
            last_err = exc
        time.sleep(0.02)
    raise RuntimeError(f"Air.rs server did not become ready at {url}: {last_err}")


class AirRSHTTPClient:
    """Client presenting `.generate(prompt, max_tokens)` over Air.rs HTTP endpoints."""

    def __init__(self, base_url: str, model: str = "air-model", timeout: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def models(self) -> list[str]:
        with urllib.request.urlopen(f"{self.base_url}/models", timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return [str(item["id"]) for item in data.get("data", [])]

    def generate(self, prompt: str, max_tokens: int = 64) -> str:
        payload = json.dumps(
            {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "stream": False,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        return str(data["choices"][0]["message"]["content"])


class AirRSServerHandle:
    """Manages an Air.rs HTTP server (subprocess binary or engine-backed HTTP server)."""

    def __init__(self, base_url: str, close_fn: Callable[[], None]) -> None:
        self.base_url = base_url.rstrip("/")
        self._close_fn = close_fn

    def client(self, model: str = "air-model") -> AirRSHTTPClient:
        return AirRSHTTPClient(self.base_url, model=model)

    def close(self) -> None:
        self._close_fn()


def _resolve_server_binary(explicit_bin: str | None = None) -> str | None:
    candidates = [explicit_bin, os.environ.get("AIR_RS_SERVER_BIN")]
    for cand in candidates:
        if cand and Path(cand).is_file():
            return cand
    found = shutil.which("air-server")
    if found:
        return found
    repo_root = Path(__file__).resolve().parents[3]
    for rel in ("target/release/air-server", "target/debug/air-server"):
        path = repo_root / rel
        if path.is_file():
            return str(path)
    return None


@contextmanager
def start_air_server(
    *,
    model: str = "air-model",
    server_bin: str | None = None,
    engine_factory: Callable[[str], Any] | None = None,
) -> Iterator[AirRSServerHandle]:
    """Start a real Air.rs server via binary or `air_rs.Engine`-backed HTTP server."""
    bin_path = _resolve_server_binary(server_bin)
    if bin_path is not None and engine_factory is None:
        port = _find_free_port()
        proc = subprocess.Popen(
            [bin_path, "--port", str(port)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        base_url = f"http://127.0.0.1:{port}/v1"
        try:
            _wait_for_models(base_url, timeout=10.0)
            yield AirRSServerHandle(base_url, proc.terminate)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                proc.kill()
        return

    if engine_factory is None:
        air_rs = _import_air_rs()
        if air_rs is None:
            raise RuntimeError(
                "Neither air-server binary nor air_rs Python module is available; "
                "pass engine_factory or set AIR_RS_URL."
            )
        engine = air_rs.Engine(model)
    else:
        engine = engine_factory(model)

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path != "/v1/models":
                self.send_response(404)
                self.end_headers()
                return
            payload = json.dumps(
                {
                    "object": "list",
                    "data": [{"id": model, "object": "model", "created": 1770000000, "owned_by": "air-rs"}],
                }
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
                prompt = "\n".join(str(m.get("content", "")) for m in body.get("messages", []))
                max_tokens = int(body.get("max_tokens", 64))
                text = str(engine.generate(prompt, max_tokens))
                resp = {
                    "id": "chatcmpl-air-pytest",
                    "object": "chat.completion",
                    "created": 1770000000,
                    "model": body.get("model", model),
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": text},
                            "finish_reason": "stop",
                        }
                    ],
                }
            elif self.path == "/v1/embeddings" and hasattr(engine, "embed"):
                inputs = body.get("input", [])
                vecs = engine.embed(inputs)
                resp = {
                    "object": "list",
                    "data": [{"index": i, "embedding": v} for i, v in enumerate(vecs)],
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

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}/v1"

    def _close() -> None:
        httpd.shutdown()
        httpd.server_close()

    try:
        _wait_for_models(base_url, timeout=5.0)
        yield AirRSServerHandle(base_url, _close)
    finally:
        _close()


def pytest_addoption(parser: Any) -> None:
    group = parser.getgroup("air-rs")
    group.addoption("--air-rs-model", action="store", default=os.environ.get("AIR_RS_MODEL", "air-model"))
    group.addoption("--air-rs-url", action="store", default=os.environ.get("AIR_RS_URL"))
    group.addoption("--air-rs-server-bin", action="store", default=os.environ.get("AIR_RS_SERVER_BIN"))


@_fixture(scope="session")
def air_rs_server(request: Any) -> Iterator[AirRSServerHandle]:
    """Session-scoped fixture yielding a live Air.rs OpenAI-compatible server handle."""
    explicit_url = request.config.getoption("--air-rs-url")
    model = request.config.getoption("--air-rs-model")
    server_bin = request.config.getoption("--air-rs-server-bin")

    if explicit_url:
        _wait_for_models(explicit_url, timeout=5.0)
        yield AirRSServerHandle(explicit_url, lambda: None)
        return

    try:
        with start_air_server(model=model, server_bin=server_bin) as handle:
            yield handle
    except RuntimeError as exc:
        if pytest is not None:
            pytest.skip(str(exc))
        raise


@_fixture(scope="session")
def air_rs_engine(request: Any) -> Any:
    """Session-scoped fixture yielding `air_rs.Engine` or HTTP client to `air_rs_server`."""
    model = request.config.getoption("--air-rs-model")
    air_rs = _import_air_rs()
    if air_rs is not None:
        return air_rs.Engine(model)
    explicit_url = request.config.getoption("--air-rs-url")
    if explicit_url:
        return AirRSHTTPClient(explicit_url, model=model)
    server = request.getfixturevalue("air_rs_server")
    return server.client(model=model)


__all__ = [
    "AirRSHTTPClient",
    "AirRSServerHandle",
    "air_rs_engine",
    "air_rs_server",
    "pytest_addoption",
    "start_air_server",
]
