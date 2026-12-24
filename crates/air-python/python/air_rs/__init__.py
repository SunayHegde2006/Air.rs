from __future__ import annotations

from .update_check import check_async

__version__ = "2.1.0"

try:
    from ._air_rs import Engine, embed, start_server  # type: ignore[import]
except ImportError:  # pragma: no cover
    Engine = None  # type: ignore[assignment]
    embed = None  # type: ignore[assignment]
    start_server = None  # type: ignore[assignment]

check_async(__version__)

__all__ = ["Engine", "embed", "start_server", "check_async", "__version__"]
