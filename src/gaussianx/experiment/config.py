r"""Declarative experiment configurations backed by ``msgspec`` structs.

Every configuration inherits from :class:`Config` (frozen, keyword-only).
Tagged variants inherit from :class:`Choice`, which encodes its concrete class
name in a ``type`` field so TOML and JSON inputs validate nested unions
automatically.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any, BinaryIO

import msgspec

replace = msgspec.structs.replace


class Config(msgspec.Struct, frozen=True, kw_only=True):
    r"""Frozen, keyword-only base struct for declarative experiment specs."""


class Choice(Config, tag=True, tag_field="type"):
    r"""Tagged configuration variant for union fields (models, ansatzes, solvers).

    Encodes the concrete subclass name under the ``type`` key so ``msgspec``
    decodes and validates tagged unions from TOML or JSON files.
    """


class Resources(Config):
    r"""Hardware and runtime settings excluded from experiment identity hashes.

    Varying batch size, host worker count, or checkpoint cadence changes
    computational cost without changing the physical calculation, so
    :func:`identity` canonicalizes ``Resources`` fields to their defaults.

    Attributes
    ----------
    batch_size : int or None
        Optional batch size for vectorized evaluations or sweeps.
    workers : int
        Number of host worker processes or threads.
    checkpoint_every : int
        Checkpoint cadence in optimization or evolution steps.
    """

    batch_size: int | None = None
    workers: int = 1
    checkpoint_every: int = 50

    def __post_init__(self) -> None:
        if self.batch_size is not None and self.batch_size < 1:
            raise ValueError(
                f"batch_size must be >= 1 or None, got {self.batch_size}."
            )
        if self.workers < 1:
            raise ValueError(f"workers must be >= 1, got {self.workers}.")
        if self.checkpoint_every < 0:
            raise ValueError(
                f"checkpoint_every must be >= 0, got {self.checkpoint_every}."
            )


@contextlib.contextmanager
def _atomic_open(path: str | Path) -> Iterator[BinaryIO]:
    """Open a sibling temporary file and atomically replace ``path`` on exit.

    ``mkstemp`` makes the file private, so give it the permissions of the file that it replaces,
    or those of any new file. Otherwise nobody else could read a shared data root.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        mode = target.stat().st_mode & 0o777
    else:
        umask = os.umask(0)
        os.umask(umask)
        mode = 0o666 & ~umask
    fd, tmp_name = tempfile.mkstemp(
        dir=target.parent, prefix=f".{target.name}.", suffix=".tmp"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            yield handle
            handle.flush()
            os.fchmod(handle.fileno(), mode)
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def load[T](path: str | Path, kind: type[T]) -> T:
    r"""Load and validate a configuration of type ``kind`` from TOML or JSON.

    Parameters
    ----------
    path : str or Path
        Input ``.toml`` or ``.json`` file path.
    kind : type[T]
        Target ``msgspec`` struct or annotated type to decode into.

    Returns
    -------
    T
        Validated configuration instance.
    """
    file_path = Path(path)
    suffix = file_path.suffix.lower()
    if suffix == ".toml":
        decode = msgspec.toml.decode
    elif suffix == ".json":
        decode = msgspec.json.decode
    else:
        raise ValueError(
            f"Unsupported config format {file_path.suffix!r}; expected '.toml' or '.json'."
        )
    return decode(file_path.read_bytes(), type=kind)


def dump(path: str | Path, value: Any) -> None:
    r"""Write ``value`` as indented JSON via an atomic sibling replace.

    Parameters
    ----------
    path : str or Path
        Destination JSON path. Parent directories are created if absent.
    value : Any
        JSON-encodable value or ``msgspec`` struct.
    """
    encoded = msgspec.json.format(
        msgspec.json.encode(value, order="deterministic"), indent=2
    )
    with _atomic_open(path) as handle:
        handle.write(encoded)
        handle.write(b"\n")


def digest(config: Any, length: int = 10) -> str:
    r"""Compute a stable SHA-256 hex prefix of the canonical JSON encoding.

    Parameters
    ----------
    config : Any
        Configuration struct or JSON-encodable object.
    length : int, optional
        Number of lowercase hexadecimal characters to return (1 to 64).

    Returns
    -------
    str
        Deterministic hex digest prefix.
    """
    if not 1 <= length <= 64:
        raise ValueError(f"length must be in [1, 64], got {length}.")
    payload = msgspec.json.encode(config, order="deterministic")
    return hashlib.sha256(payload).hexdigest()[:length]


def _canonicalize_resources(value: Any) -> Any:
    """Replace nested ``Resources`` instances with their canonical default."""
    if isinstance(value, Resources):
        try:
            return type(value)()
        except TypeError:
            return Resources()
    if isinstance(value, msgspec.Struct):
        updates: dict[str, Any] = {}
        for name in value.__struct_fields__:
            field_val = getattr(value, name)
            cleaned = _canonicalize_resources(field_val)
            if cleaned is not field_val:
                updates[name] = cleaned
        return replace(value, **updates) if updates else value
    if isinstance(value, tuple):
        cleaned_tuple = tuple(_canonicalize_resources(item) for item in value)
        if any(a is not b for a, b in zip(cleaned_tuple, value, strict=True)):
            return cleaned_tuple
        return value
    if isinstance(value, list):
        cleaned_list = [_canonicalize_resources(item) for item in value]
        if any(a is not b for a, b in zip(cleaned_list, value, strict=True)):
            return cleaned_list
        return value
    if isinstance(value, dict):
        cleaned_dict = {k: _canonicalize_resources(v) for k, v in value.items()}
        if any(cleaned_dict[k] is not value[k] for k in value):
            return cleaned_dict
        return value
    return value


def identity(config: Any) -> Any:
    r"""Return the canonical configuration that defines a run's content address.

    If ``config`` defines an ``identity`` attribute or property (for example,
    zeroing a continuation ``steps`` counter), that object is used first. Any
    nested :class:`Resources` fields are then canonicalized to their defaults
    so hardware settings never alter the run digest.

    Parameters
    ----------
    config : Any
        Configuration instance.

    Returns
    -------
    Any
        Canonical configuration passed to :func:`digest`.
    """
    base = config.identity if hasattr(config, "identity") else config
    if isinstance(base, Resources):
        return base
    return _canonicalize_resources(base)


__all__ = [
    "Choice",
    "Config",
    "Resources",
    "digest",
    "dump",
    "identity",
    "load",
    "replace",
]
