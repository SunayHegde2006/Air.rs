"""Non-blocking, 24h-cached PyPI update check (opt-out, zero telemetry)."""

from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Callable, Optional

CACHE_TTL_SECS = 24 * 3600
DEFAULT_PYPI_URL = "https://pypi.org/pypi/air-rs/json"


def _parse_version(ver: str) -> tuple[int, ...]:
    parts: list[int] = []
    for chunk in ver.strip().lstrip("v").split("."):
        digits = ""
        for ch in chunk:
            if ch.isdigit():
                digits += ch
            else:
                break
        if digits:
            parts.append(int(digits))
        else:
            break
    return tuple(parts)


def newer(candidate: str, current: str) -> bool:
    return _parse_version(candidate) > _parse_version(current)


def _default_cache_path() -> Path:
    return Path.home() / ".cache" / "air-rs" / "version_check.json"


def cached_or_fetch(
    url: str = DEFAULT_PYPI_URL,
    timeout: float = 1.5,
    cache_path: Optional[Path] = None,
    now_fn: Callable[[], float] = time.time,
) -> Optional[str]:
    path = cache_path or _default_cache_path()
    now = now_fn()

    if path.exists():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            checked_at = float(payload.get("checked_at", 0.0))
            latest = payload.get("latest")
            if isinstance(latest, str) and (now - checked_at) < CACHE_TTL_SECS:
                return latest
        except Exception:
            pass

    try:
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        latest = data.get("info", {}).get("version")
        if isinstance(latest, str) and latest:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(
                json.dumps({"checked_at": now, "latest": latest}),
                encoding="utf-8",
            )
            return latest
    except Exception:
        return None
    return None


def check_async(
    current: str,
    cache_path: Optional[Path] = None,
    stream=None,
) -> Optional[threading.Thread]:
    if os.environ.get("AIR_RS_NO_UPDATE_CHECK") or os.environ.get("CI"):
        return None

    out = stream if stream is not None else sys.stderr

    def worker() -> None:
        latest = cached_or_fetch(DEFAULT_PYPI_URL, timeout=1.5, cache_path=cache_path)
        if latest and newer(latest, current):
            print(
                f"air-rs {latest} available. pip install -U air-rs",
                file=out,
            )

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    return t

