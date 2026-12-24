"""LangChain integration for Air.rs chat models and embeddings."""

from __future__ import annotations

import json
import urllib.request
from typing import Any, Iterator

try:
    from langchain_core.callbacks import CallbackManagerForLLMRun
    from langchain_core.embeddings import Embeddings
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
    from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
    from pydantic import Field

    _HAS_LANGCHAIN = True
except ImportError:  # pragma: no cover - fallback when langchain-core is absent
    _HAS_LANGCHAIN = False
    CallbackManagerForLLMRun = Any  # type: ignore[misc,assignment]

    def Field(default: Any = None, **_: Any) -> Any:  # type: ignore[misc]
        return default

    class BaseMessage:  # type: ignore[no-redef]
        type: str = "human"
        content: Any = ""

        def __init__(self, content: Any = "", **kwargs: Any) -> None:
            self.content = content
            for k, v in kwargs.items():
                setattr(self, k, v)

    class AIMessage(BaseMessage):  # type: ignore[no-redef]
        type: str = "ai"

    class AIMessageChunk(AIMessage):  # type: ignore[no-redef]
        pass

    class ChatGeneration:  # type: ignore[no-redef]
        def __init__(self, message: BaseMessage, generation_info: dict[str, Any] | None = None) -> None:
            self.message = message
            self.text = str(message.content)
            self.generation_info = generation_info

    class ChatGenerationChunk(ChatGeneration):  # type: ignore[no-redef]
        pass

    class ChatResult:  # type: ignore[no-redef]
        def __init__(self, generations: list[ChatGeneration], llm_output: dict[str, Any] | None = None) -> None:
            self.generations = generations
            self.llm_output = llm_output

    class BaseChatModel:  # type: ignore[no-redef]
        def __init__(self, **kwargs: Any) -> None:
            for k, v in kwargs.items():
                setattr(self, k, v)

        def invoke(self, messages: list[Any], stop: list[str] | None = None, **kwargs: Any) -> AIMessage:
            result = self._generate(messages, stop=stop, **kwargs)  # type: ignore[attr-defined]
            return result.generations[0].message  # type: ignore[return-value]

    class Embeddings:  # type: ignore[no-redef]
        pass


_ROLE_MAP = {
    "human": "user",
    "user": "user",
    "ai": "assistant",
    "assistant": "assistant",
    "system": "system",
    "tool": "tool",
}


def _import_air_rs() -> Any | None:
    try:
        import air_rs  # type: ignore[import-not-found]

        return air_rs
    except ImportError:
        return None


def _post_json(url: str, payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _message_to_dict(msg: Any) -> dict[str, str]:
    if isinstance(msg, dict):
        return {"role": str(msg.get("role", "user")), "content": str(msg.get("content", ""))}
    msg_type = getattr(msg, "type", "human")
    role = _ROLE_MAP.get(str(msg_type).lower(), "user")
    content = getattr(msg, "content", "")
    return {"role": role, "content": content if isinstance(content, str) else json.dumps(content)}


def _apply_stop(text: str, stop: list[str] | None) -> str:
    if not stop:
        return text
    earliest = len(text)
    for token in stop:
        if token:
            idx = text.find(token)
            if idx != -1 and idx < earliest:
                earliest = idx
    return text[:earliest]


class ChatAirRS(BaseChatModel):
    """LangChain chat model backed by local `air_rs.Engine` or Air.rs HTTP server."""

    model: str = Field(default="air-model")
    model_path: str | None = Field(default=None)
    base_url: str = Field(default="http://127.0.0.1:8080/v1")
    temperature: float = Field(default=0.7)
    top_p: float = Field(default=0.9)
    max_tokens: int = Field(default=256)
    timeout: float = Field(default=30.0)
    use_local_engine: bool = Field(default=False)
    vocab_size: int = Field(default=32000)

    def __init__(self, **kwargs: Any) -> None:
        if _HAS_LANGCHAIN:
            super().__init__(**kwargs)
        else:
            self.model = kwargs.get("model", "air-model")
            self.model_path = kwargs.get("model_path")
            self.base_url = kwargs.get("base_url", "http://127.0.0.1:8080/v1")
            self.temperature = kwargs.get("temperature", 0.7)
            self.top_p = kwargs.get("top_p", 0.9)
            self.max_tokens = kwargs.get("max_tokens", 256)
            self.timeout = kwargs.get("timeout", 30.0)
            self.use_local_engine = kwargs.get("use_local_engine", False)
            self.vocab_size = kwargs.get("vocab_size", 32000)

    @property
    def _llm_type(self) -> str:
        return "air-rs-chat"

    @property
    def _identifying_params(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "model_path": self.model_path,
            "base_url": self.base_url,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
        }

    def _generate_via_local(self, messages: list[dict[str, str]], max_tokens: int) -> str:
        air_rs = _import_air_rs()
        if air_rs is None:
            raise RuntimeError("air_rs package is not installed for local engine execution")
        prompt = "\n".join(f"{m['role']}: {m['content']}" for m in messages)
        engine = air_rs.Engine(self.model_path or self.model, self.vocab_size)
        return str(engine.generate(prompt, max_tokens))

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        formatted = [_message_to_dict(m) for m in messages]
        max_tokens = int(kwargs.get("max_tokens", self.max_tokens))
        temperature = float(kwargs.get("temperature", self.temperature))
        top_p = float(kwargs.get("top_p", self.top_p))

        if self.use_local_engine or (self.model_path is not None and _import_air_rs() is not None):
            text = self._generate_via_local(formatted, max_tokens)
            finish_reason = "stop"
            model_name = self.model_path or self.model
        else:
            payload: dict[str, Any] = {
                "model": self.model,
                "messages": formatted,
                "temperature": temperature,
                "top_p": top_p,
                "max_tokens": max_tokens,
                "stream": False,
            }
            url = f"{self.base_url.rstrip('/')}/chat/completions"
            data = _post_json(url, payload, self.timeout)
            choice = data["choices"][0]
            text = str(choice["message"]["content"])
            finish_reason = str(choice.get("finish_reason", "stop"))
            model_name = str(data.get("model", self.model))

        text = _apply_stop(text, stop)
        msg = AIMessage(content=text)
        gen = ChatGeneration(message=msg, generation_info={"finish_reason": finish_reason})
        return ChatResult(generations=[gen], llm_output={"model_name": model_name})

    def _stream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        result = self._generate(messages, stop=stop, run_manager=run_manager, **kwargs)
        content = str(result.generations[0].message.content)
        chunk = ChatGenerationChunk(message=AIMessageChunk(content=content))
        if run_manager is not None and hasattr(run_manager, "on_llm_new_token"):
            run_manager.on_llm_new_token(content)
        yield chunk


class AirRSEmbeddings(Embeddings):
    """LangChain embeddings wrapper backed by Air.rs `/v1/embeddings` or local `air_rs`."""

    def __init__(
        self,
        model: str = "air-embed",
        base_url: str = "http://127.0.0.1:8080/v1",
        model_path: str | None = None,
        timeout: float = 30.0,
    ) -> None:
        self.model = model
        self.base_url = base_url
        self.model_path = model_path
        self.timeout = timeout

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        air_rs = _import_air_rs()
        if self.model_path is not None and air_rs is not None and hasattr(air_rs, "embed"):
            return [[float(x) for x in vec] for vec in air_rs.embed(texts, model_path=self.model_path)]

        url = f"{self.base_url.rstrip('/')}/embeddings"
        data = _post_json(url, {"model": self.model, "input": texts}, self.timeout)
        items = sorted(data["data"], key=lambda item: item.get("index", 0))
        return [[float(v) for v in item["embedding"]] for item in items]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]


__all__ = ["ChatAirRS", "AirRSEmbeddings"]
