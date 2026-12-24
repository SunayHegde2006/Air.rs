"""LlamaIndex LLM and Embedding integration for Air.rs."""

from __future__ import annotations

import json
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Iterator, Sequence

try:
    from llama_index.core.base.embeddings.base import BaseEmbedding  # type: ignore[import-not-found]
    from llama_index.core.base.llms.types import (  # type: ignore[import-not-found]
        ChatMessage,
        ChatResponse,
        CompletionResponse,
        CompletionResponseGen,
        LLMMetadata,
        MessageRole,
    )
    from llama_index.core.llms.callbacks import llm_completion_callback  # type: ignore[import-not-found]
    from llama_index.core.llms.custom import CustomLLM  # type: ignore[import-not-found]

    _HAS_LLAMA_INDEX = True
except ImportError:  # pragma: no cover - standalone fallback without llama-index-core
    _HAS_LLAMA_INDEX = False

    class MessageRole:  # type: ignore[no-redef]
        SYSTEM = "system"
        USER = "user"
        ASSISTANT = "assistant"

    @dataclass
    class LLMMetadata:  # type: ignore[no-redef]
        context_window: int = 8192
        num_output: int = 256
        model_name: str = "air-model"
        is_chat_model: bool = True

    @dataclass
    class CompletionResponse:  # type: ignore[no-redef]
        text: str
        delta: str | None = None
        raw: dict[str, Any] = field(default_factory=dict)

    CompletionResponseGen = Iterator[CompletionResponse]

    @dataclass
    class ChatMessage:  # type: ignore[no-redef]
        role: str = MessageRole.USER
        content: str = ""

    @dataclass
    class ChatResponse:  # type: ignore[no-redef]
        message: ChatMessage
        raw: dict[str, Any] = field(default_factory=dict)

    def llm_completion_callback():  # type: ignore[no-redef]
        def _decorator(fn: Any) -> Any:
            return fn

        return _decorator

    class CustomLLM:  # type: ignore[no-redef]
        def __init__(self, **kwargs: Any) -> None:
            for k, v in kwargs.items():
                setattr(self, k, v)

    class BaseEmbedding:  # type: ignore[no-redef]
        def __init__(self, **kwargs: Any) -> None:
            for k, v in kwargs.items():
                setattr(self, k, v)

        def get_query_embedding(self, query: str) -> list[float]:
            return self._get_query_embedding(query)  # type: ignore[attr-defined]

        def get_text_embedding(self, text: str) -> list[float]:
            return self._get_text_embedding(text)  # type: ignore[attr-defined]

        def get_text_embedding_batch(self, texts: list[str], **_: Any) -> list[list[float]]:
            return self._get_text_embeddings(texts)  # type: ignore[attr-defined]


def _import_air_rs() -> Any | None:
    try:
        import air_rs  # type: ignore[import-not-found]

        return air_rs
    except ImportError:
        return None


def _post_json(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


class AirRS(CustomLLM):
    """LlamaIndex LLM backed by Air.rs local engine or HTTP server."""

    model: str = "air-model"
    model_path: str | None = None
    base_url: str = "http://127.0.0.1:8080/v1"
    context_window: int = 8192
    max_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.9
    timeout: float = 30.0
    use_local_engine: bool = False
    vocab_size: int = 32000

    def __init__(
        self,
        model: str = "air-model",
        model_path: str | None = None,
        base_url: str = "http://127.0.0.1:8080/v1",
        context_window: int = 8192,
        max_tokens: int = 256,
        temperature: float = 0.7,
        top_p: float = 0.9,
        timeout: float = 30.0,
        use_local_engine: bool = False,
        vocab_size: int = 32000,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model=model,
            model_path=model_path,
            base_url=base_url,
            context_window=context_window,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            timeout=timeout,
            use_local_engine=use_local_engine,
            vocab_size=vocab_size,
            **kwargs,
        )

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(
            context_window=self.context_window,
            num_output=self.max_tokens,
            model_name=self.model,
            is_chat_model=True,
        )

    def _run_messages(self, messages: list[dict[str, str]], **kwargs: Any) -> tuple[str, dict[str, Any]]:
        max_tokens = int(kwargs.get("max_tokens", self.max_tokens))
        temperature = float(kwargs.get("temperature", self.temperature))
        top_p = float(kwargs.get("top_p", self.top_p))

        if self.use_local_engine or (self.model_path is not None and _import_air_rs() is not None):
            air_rs = _import_air_rs()
            if air_rs is None:
                raise RuntimeError("air_rs package is not installed for local engine execution")
            prompt = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
            engine = air_rs.Engine(self.model_path or self.model, self.vocab_size)
            text = str(engine.generate(prompt, max_tokens))
            return text, {"backend": "air_rs.Engine", "model": self.model_path or self.model}

        url = f"{self.base_url.rstrip('/')}/chat/completions"
        raw = _post_json(
            url,
            {
                "model": self.model,
                "messages": messages,
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens,
                "stream": False,
            },
            self.timeout,
        )
        text = str(raw["choices"][0]["message"]["content"])
        return text, raw

    @llm_completion_callback()
    def complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponse:
        del formatted
        text, raw = self._run_messages([{"role": "user", "content": prompt}], **kwargs)
        return CompletionResponse(text=text, raw=raw)

    @llm_completion_callback()
    def stream_complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponseGen:
        del formatted
        resp = self.complete(prompt, **kwargs)
        yield CompletionResponse(text=resp.text, delta=resp.text, raw=resp.raw)

    def chat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> ChatResponse:
        payload_msgs = [
            {
                "role": str(getattr(m.role, "value", m.role)),
                "content": str(m.content or ""),
            }
            for m in messages
        ]
        text, raw = self._run_messages(payload_msgs, **kwargs)
        return ChatResponse(message=ChatMessage(role=MessageRole.ASSISTANT, content=text), raw=raw)


class AirRSEmbedding(BaseEmbedding):
    """LlamaIndex embedding model backed by Air.rs `/v1/embeddings` or local `air_rs`."""

    model: str = "air-embed"
    base_url: str = "http://127.0.0.1:8080/v1"
    model_path: str | None = None
    timeout: float = 30.0

    def __init__(
        self,
        model: str = "air-embed",
        base_url: str = "http://127.0.0.1:8080/v1",
        model_path: str | None = None,
        timeout: float = 30.0,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            model=model,
            model_path=model_path,
            base_url=base_url,
            timeout=timeout,
            **kwargs,
        )

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        air_rs = _import_air_rs()
        if self.model_path is not None and air_rs is not None and hasattr(air_rs, "embed"):
            return [[float(x) for x in vec] for vec in air_rs.embed(texts, model_path=self.model_path)]
        url = f"{self.base_url.rstrip('/')}/embeddings"
        raw = _post_json(url, {"model": self.model, "input": texts}, self.timeout)
        items = sorted(raw["data"], key=lambda item: item.get("index", 0))
        return [[float(v) for v in item["embedding"]] for item in items]

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._embed_batch([query])[0]

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._embed_batch([text])[0]

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return self._embed_batch(texts)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._get_query_embedding(query)

    async def _aget_text_embedding(self, text: str) -> list[float]:
        return self._get_text_embedding(text)


__all__ = ["AirRS", "AirRSEmbedding", "ChatMessage", "MessageRole"]
