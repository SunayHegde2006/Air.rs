"""HuggingFace `AutoModelForCausalLM` and `AutoTokenizer` wrappers backed by Air.rs."""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path
from typing import Any


def _import_air_rs() -> Any | None:
    try:
        import air_rs  # type: ignore[import-not-found]

        return air_rs
    except ImportError:
        return None


class BatchEncoding(dict[str, Any]):
    """Dictionary with attribute access matching `transformers.BatchEncoding`."""

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


class AutoTokenizer:
    """Tokenizer loading HF `tokenizer.json` / `vocab.json` or reversible byte-level fallback."""

    def __init__(
        self,
        name_or_path: str,
        vocab: dict[str, int] | None = None,
        eos_token: str = "</s>",
        pad_token: str = "<pad>",
        bos_token: str = "<s>",
    ) -> None:
        self.name_or_path = name_or_path
        self.eos_token = eos_token
        self.pad_token = pad_token
        self.bos_token = bos_token
        self._vocab = vocab
        if vocab is not None:
            self._id_to_tok = {idx: tok for tok, idx in vocab.items()}
            self.pad_token_id = vocab.get(pad_token, 0)
            self.bos_token_id = vocab.get(bos_token, self.pad_token_id)
            self.eos_token_id = vocab.get(eos_token, self.pad_token_id)
            self.vocab_size = len(vocab)
        else:
            self._id_to_tok = {}
            self.pad_token_id = 256
            self.bos_token_id = 257
            self.eos_token_id = 258
            self.vocab_size = 259

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str | Path, **_: Any) -> AutoTokenizer:
        path = Path(pretrained_model_name_or_path)
        vocab: dict[str, int] | None = None
        eos_token, pad_token, bos_token = "</s>", "<pad>", "<s>"

        if path.is_dir():
            cfg_path = path / "tokenizer_config.json"
            if cfg_path.is_file():
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                eos_token = str(cfg.get("eos_token", eos_token))
                pad_token = str(cfg.get("pad_token", pad_token))
                bos_token = str(cfg.get("bos_token", bos_token))

            tok_json = path / "tokenizer.json"
            vocab_json = path / "vocab.json"
            if tok_json.is_file():
                raw = json.loads(tok_json.read_text(encoding="utf-8"))
                model_vocab = raw.get("model", {}).get("vocab")
                if isinstance(model_vocab, dict):
                    vocab = {str(k): int(v) for k, v in model_vocab.items()}
            elif vocab_json.is_file():
                raw = json.loads(vocab_json.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    vocab = {str(k): int(v) for k, v in raw.items()}

        return cls(
            str(pretrained_model_name_or_path),
            vocab=vocab,
            eos_token=eos_token,
            pad_token=pad_token,
            bos_token=bos_token,
        )

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        if self._vocab is not None:
            ids = [self._vocab[tok] for tok in text.split() if tok in self._vocab]
            if not ids and text:
                ids = [self._vocab.get(ch, self.pad_token_id) for ch in text]
        else:
            ids = list(text.encode("utf-8"))
        if add_special_tokens and self.bos_token_id not in ids[:1]:
            ids = [self.bos_token_id, *ids]
        return ids

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        special = {self.pad_token_id, self.bos_token_id, self.eos_token_id}
        filtered = [tid for tid in token_ids if not (skip_special_tokens and tid in special)]
        if self._vocab is not None:
            return " ".join(self._id_to_tok.get(tid, "") for tid in filtered).strip()
        raw_bytes = bytes(tid for tid in filtered if 0 <= tid <= 255)
        return raw_bytes.decode("utf-8", errors="replace")

    def batch_decode(self, sequences: list[list[int]], skip_special_tokens: bool = True) -> list[str]:
        return [self.decode(seq, skip_special_tokens=skip_special_tokens) for seq in sequences]

    def __call__(
        self,
        text: str | list[str],
        *,
        padding: bool = False,
        truncation: bool = False,
        max_length: int | None = None,
        add_special_tokens: bool = True,
        **_: Any,
    ) -> BatchEncoding:
        single = isinstance(text, str)
        items = [text] if single else list(text)
        encoded = [self.encode(item, add_special_tokens=add_special_tokens) for item in items]
        if truncation and max_length is not None:
            encoded = [seq[:max_length] for seq in encoded]
        masks = [[1] * len(seq) for seq in encoded]
        if padding and encoded:
            target_len = max(len(seq) for seq in encoded)
            encoded = [seq + [self.pad_token_id] * (target_len - len(seq)) for seq in encoded]
            masks = [m + [0] * (target_len - len(m)) for m in masks]
        if single:
            return BatchEncoding(input_ids=encoded[0], attention_mask=masks[0])
        return BatchEncoding(input_ids=encoded, attention_mask=masks)


class AutoModelForCausalLM:
    """`transformers.AutoModelForCausalLM` compatible wrapper backed by `air_rs`."""

    def __init__(
        self,
        model_name_or_path: str,
        *,
        engine: Any | None = None,
        base_url: str | None = None,
        vocab_size: int = 32000,
        timeout: float = 30.0,
    ) -> None:
        self.model_name_or_path = model_name_or_path
        self._engine = engine
        self.base_url = base_url.rstrip("/") if base_url else None
        self.vocab_size = vocab_size
        self.timeout = timeout
        self._default_tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)

    @classmethod
    def from_pretrained(
        cls,
        pretrained_model_name_or_path: str | Path,
        *,
        base_url: str | None = None,
        vocab_size: int = 32000,
        timeout: float = 30.0,
        **_: Any,
    ) -> AutoModelForCausalLM:
        model_str = str(pretrained_model_name_or_path)
        engine = None
        if base_url is None:
            air_rs = _import_air_rs()
            if air_rs is None:
                raise RuntimeError(
                    "air_rs package is not installed; install air-rs or pass base_url for Air.rs HTTP server"
                )
            engine = air_rs.Engine(model_str, vocab_size)
        return cls(
            model_str,
            engine=engine,
            base_url=base_url,
            vocab_size=vocab_size,
            timeout=timeout,
        )

    def generate_text(
        self,
        prompt: str,
        *,
        max_new_tokens: int = 64,
        temperature: float = 0.7,
        top_p: float = 0.9,
    ) -> str:
        if self._engine is not None:
            return str(self._engine.generate(prompt, max_new_tokens))
        if not self.base_url:
            raise RuntimeError("No Air.rs Engine or base_url configured")
        payload = json.dumps(
            {
                "model": self.model_name_or_path,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_new_tokens,
                "temperature": temperature,
                "top_p": top_p,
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

    def generate(
        self,
        input_ids: list[int] | list[list[int]] | None = None,
        *,
        prompt: str | None = None,
        tokenizer: AutoTokenizer | None = None,
        max_new_tokens: int = 64,
        temperature: float = 0.7,
        top_p: float = 0.9,
        **_: Any,
    ) -> list[list[int]]:
        tok = tokenizer or self._default_tokenizer
        if prompt is not None:
            prompts = [prompt]
        elif input_ids is not None:
            if input_ids and isinstance(input_ids[0], int):
                seqs = [input_ids]  # type: ignore[list-item]
            else:
                seqs = list(input_ids)  # type: ignore[arg-type]
            prompts = [tok.decode(seq, skip_special_tokens=True) for seq in seqs]
        else:
            raise ValueError("Either input_ids or prompt must be provided")

        outputs: list[list[int]] = []
        for text_prompt in prompts:
            generated = self.generate_text(
                text_prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
            )
            outputs.append(tok.encode(generated, add_special_tokens=False))
        return outputs


AutoModel = AutoModelForCausalLM

__all__ = ["AutoModel", "AutoModelForCausalLM", "AutoTokenizer", "BatchEncoding"]
