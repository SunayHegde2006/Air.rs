import io
import json
import os
import sys
import tempfile
import time
import tomllib
import unittest
from pathlib import Path
from unittest import mock

PKG_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG_ROOT / "python"))

from air_rs import update_check  # noqa: E402


class TestAirPythonPackage(unittest.TestCase):
    def test_pyproject_metadata(self) -> None:
        data = tomllib.loads((PKG_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
        proj = data["project"]
        self.assertEqual(proj["name"], "air-rs")
        self.assertEqual(proj["version"], "2.1.0")
        self.assertEqual(proj["license"], "MIT OR Apache-2.0")
        self.assertEqual(proj["requires-python"], ">=3.11")
        self.assertIn("embeddings", proj["keywords"])
        self.assertIn("langchain", proj["optional-dependencies"])
        self.assertIn("hf", proj["optional-dependencies"])

    def test_update_check_honors_opt_out_and_ci(self) -> None:
        with mock.patch.dict(os.environ, {"CI": "1"}, clear=False):
            self.assertIsNone(update_check.check_async("2.1.0"))
        with mock.patch.dict(os.environ, {"AIR_RS_NO_UPDATE_CHECK": "1"}, clear=False):
            os.environ.pop("CI", None)
            self.assertIsNone(update_check.check_async("2.1.0"))

    def test_update_check_uses_24h_cache_without_network(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache = Path(tmp) / "version_check.json"
            cache.write_text(
                json.dumps({"checked_at": time.time(), "latest": "2.2.0"}),
                encoding="utf-8",
            )
            buf = io.StringIO()
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("CI", None)
                os.environ.pop("AIR_RS_NO_UPDATE_CHECK", None)
                with mock.patch("urllib.request.urlopen", side_effect=AssertionError("network hit")):
                    t = update_check.check_async("2.1.0", cache_path=cache, stream=buf)
                    self.assertIsNotNone(t)
                    assert t is not None
                    t.join(timeout=2.0)
            self.assertIn("air-rs 2.2.0 available", buf.getvalue())


if __name__ == "__main__":
    unittest.main()

