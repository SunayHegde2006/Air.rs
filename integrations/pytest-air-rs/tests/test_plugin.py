from __future__ import annotations

import sys
import unittest
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
if str(PACKAGE_ROOT) not in sys.path:
    sys.path.insert(0, str(PACKAGE_ROOT))

from pytest_air_rs import AirRSHTTPClient, pytest_addoption, start_air_server  # noqa: E402


class _FakeOptionGroup:
    def __init__(self) -> None:
        self.options: list[str] = []

    def addoption(self, name: str, **_: object) -> None:
        self.options.append(name)


class _FakeParser:
    def __init__(self) -> None:
        self.groups: dict[str, _FakeOptionGroup] = {}

    def getgroup(self, name: str) -> _FakeOptionGroup:
        grp = _FakeOptionGroup()
        self.groups[name] = grp
        return grp


class _LocalTestEngine:
    def __init__(self, model: str) -> None:
        self.model = model

    def generate(self, prompt: str, max_tokens: int) -> str:
        return f"[{self.model}:{max_tokens}] {prompt}"


class TestPytestAirRS(unittest.TestCase):
    def test_addoption_registers_cli_flags(self) -> None:
        parser = _FakeParser()
        pytest_addoption(parser)
        self.assertIn("air-rs", parser.groups)
        self.assertEqual(
            parser.groups["air-rs"].options,
            ["--air-rs-model", "--air-rs-url", "--air-rs-server-bin"],
        )

    def test_start_air_server_and_client(self) -> None:
        with start_air_server(model="qwen-fixture", engine_factory=_LocalTestEngine) as srv:
            client: AirRSHTTPClient = srv.client(model="qwen-fixture")
            self.assertEqual(client.models(), ["qwen-fixture"])
            out = client.generate("hello fixture", max_tokens=16)
            self.assertEqual(out, "[qwen-fixture:16] hello fixture")

    def test_missing_backend_raises_clearly(self) -> None:
        if "air_rs" in sys.modules:
            return
        try:
            import air_rs  # type: ignore[import-not-found]  # noqa: F401
            return
        except ImportError:
            pass
        with self.assertRaises(RuntimeError):
            with start_air_server(model="missing-bin", server_bin="/nonexistent/air-server"):
                pass


if __name__ == "__main__":
    unittest.main()
