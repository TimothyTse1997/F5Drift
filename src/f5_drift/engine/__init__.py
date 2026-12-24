"""Core inference: in memory, no file I/O.

``f5_drift.engine.planning`` is torch-light and model-free; importing ``F5Engine``,
``EngineConfig`` or ``RefCache`` pulls in torch (lazily, on first access).
"""

from f5_drift.engine.config import EngineConfig

__all__ = ["EngineConfig", "F5Engine", "PreparedRef", "RefCache"]


def __getattr__(name):
    if name == "F5Engine":
        from f5_drift.engine.engine import F5Engine

        return F5Engine
    if name in ("PreparedRef", "RefCache"):
        from f5_drift.engine import refs

        return getattr(refs, name)
    raise AttributeError(name)
