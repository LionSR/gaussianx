"""Small stdlib compatibility shims for Python 3.12+."""

from __future__ import annotations

import dataclasses
import sys

if sys.version_info >= (3, 13):
    from copy import replace
else:  # pragma: no cover - Python 3.12 fallback

    def replace(obj, /, **changes):
        """Python 3.12 fallback matching `copy.replace` for dataclasses and NamedTuples."""
        if hasattr(obj, "_replace"):
            return obj._replace(**changes)
        if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
            return dataclasses.replace(obj, **changes)
        if hasattr(obj, "__replace__"):
            return obj.__replace__(**changes)
        raise TypeError(f"replace() does not support {type(obj).__name__} objects")


__all__ = ["replace"]
