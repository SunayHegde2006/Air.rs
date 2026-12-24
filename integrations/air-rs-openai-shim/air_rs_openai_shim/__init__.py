"""Drop-in OpenAI SDK shim pointing `openai.OpenAI` at local Air.rs."""

from __future__ import annotations

import json
import os
import time
import urllib.request
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any, Callable, Iterator


def _import_air_rs() -> Any | None:
    try:
        import air_rs  # type: ignore[import-not-found]

        return air_rs
    except ImportError:
        return None


def _to_namespace(obj: Any) -> Any:
    if isinstance(obj, dict):
        return SimpleNamespace(**{k: _to_namespace(v) for k, v in obj.items()})
    if isinstance(obj, list):
        return [_to_namespace(item) for item in obj]
    return obj


def _http_json(url: str, payload: dict[str, Any] | None, timeout: float, api_key: str) -> dict[str, Any]:
    headers = {"Authorization": f"Bearer {api_key}"}
    data = None
    method = "GET"
    if payload is not None:
        headers["Content-Type"] = "application/json"
        data = json.dumps(payload).encode("utf-8")
        method = "POST"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class _ChatCompletions:
    def __init__(self, client: OpenAI) -> None:
        self._client = client

    def create(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        stream: bool = False,
        **_: Any,
    ) -> Any:
        if self._client.use_local_engine or (self._client.model_path and _import_air_rs() is not None):
            air_rs = _import_air_rs()
            if air_rs is None:
                raise RuntimeError("air_rs package is not installed for local engine execution")
            prompt = "\n".join(f"{m.get('role', 'user')}: {m.get('content', '')}" for m in messages)
            engine = air_rs.Engine(self._client.model_path or model)
            text = str(engine.generate(prompt, max_tokens))
            raw = {
                "id": "chatcmpl-air-local",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": "stop",
                    }
                ],
            }
            return _to_namespace(raw)

        url = f"{self._client.base_url}/chat/completions"
        raw = _http_json(
            url,
            {
                "model": model,
                "messages": messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
                "stream": stream,
            },
            self._client.timeout,
            self._client.api_key,
        )
        return _to_namespace(raw)


class _ChatNamespace:
    def __init__(self, client: OpenAI) -> None:
        self.completions = _ChatCompletions(client)


class _EmbeddingsNamespace:
    def __init__(self, client: OpenAI) -> None:
        self._client = client

    def create(self, *, model: str, input: str | list[str], **_: Any) -> Any:
        inputs = [input] if isinstance(input, str) else list(input)
        air_rs = _import_air_rs()
        if self._client.model_path and air_rs is not None and hasattr(air_rs, "embed"):
            vecs = air_rs.embed(inputs, model_path=self._client.model_path)
            raw = {
                "object": "list",
                "model": model,
                "data": [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vecs)],
            }
            return _to_namespace(raw)

        url = f"{self._client.base_url}/embeddings"
        raw = _http_json(url, {"model": model, "input": inputs}, self._client.timeout, self._client.api_key)
        return _to_namespace(raw)


class _ModelsNamespace:
    def __init__(self, client: OpenAI) -> None:
        self._client = client

    def list(self) -> Any:
        if self._client.use_local_engine:
            return _to_namespace(
                {
                    "object": "list",
                    "data": [
                        {
                            "id": self._client.model_path or "air-model",
                            "object": "model",
                            "created": int(time.time()),
                            "owned_by": "air-rs",
                        }
                    ],
                }
            )
        raw = _http_json(f"{self._client.base_url}/models", None, self._client.timeout, self._client.api_key)
        return _to_namespace(raw)


class OpenAI:
    """OpenAI-compatible client targeting Air.rs HTTP server or local `air_rs.Engine`."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 30.0,
        model_path: str | None = None,
        use_local_engine: bool = False,
        **_: Any,
    ) -> None:
        self.api_key = api_key or os.environ.get("AIR_RS_API_KEY", "air-rs")
        resolved_url = base_url or os.environ.get("AIR_RS_BASE_URL", "http://127.0.0.1:8080/v1")
        self.base_url = str(resolved_url).rstrip("/")
        self.timeout = timeout
        self.model_path = model_path
        self.use_local_engine = use_local_engine
        self.chat = _ChatNamespace(self)
        self.embeddings = _EmbeddingsNamespace(self)
        self.models = _ModelsNamespace(self)


def patch_openai(
    *,
    base_url: str | None = None,
    api_key: str = "air-rs",
    model_path: str | None = None,
    use_local_engine: bool = False,
) -> Callable[[], None]:
    """Monkeypatch `openai.OpenAI` to point at Air.rs; returns an `unpatch()` callable."""
    import openai  # type: ignore[import-not-found]

    original_openai = openai.OpenAI

    class _PatchedOpenAI(OpenAI):
        def __init__(self, **kwargs: Any) -> None:
            kwargs.setdefault("base_url", base_url)
            kwargs.setdefault("api_key", api_key)
            kwargs.setdefault("model_path", model_path)
            kwargs.setdefault("use_local_engine", use_local_engine)
            super().__init__(**kwargs)

    openai.OpenAI = _PatchedOpenAI  # type: ignore[misc]

    def unpatch() -> None:
        openai.OpenAI = original_openai  # type: ignore[misc]

    return unpatch


@contextmanager
def patched_openai(**kwargs: Any) -> Iterator[None]:
    """Context manager that applies `patch_openai(...)` and restores it on exit."""
    unpatch = patch_openai(**kwargs)
    try:
        yield
    finally:
        unpatch()


__all__ = ["OpenAI", "patch_openai", "patched_openai"]
