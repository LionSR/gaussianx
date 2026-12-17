r"""Lazy ``tyro`` command-line wrappers for typed experiment configurations.

``tyro`` is imported lazily inside the public functions so ``gaussianx`` and
``gaussianx.experiment`` import cleanly in bare environments without the
``[benchmarks]`` extra.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, TypeVar

from .config import load

T = TypeVar("T")
R = TypeVar("R")


def _import_tyro() -> Any:
    """Import ``tyro`` lazily with a clear installation hint if absent."""
    try:
        import tyro
    except ImportError as exc:
        raise ImportError(
            "tyro is required for gaussianx.experiment.cli; install "
            "gaussianx[benchmarks] to enable typed CLI entry points."
        ) from exc
    return tyro


def run_cli(
    config_type: type[T],
    fn: Callable[[T], R],
    *,
    argv: Sequence[str] | None = None,
    prog: str | None = None,
) -> R:
    r"""Parse a typed configuration from CLI flags or a leading TOML/JSON file.

    When the first argument is a ``.toml`` or ``.json`` path (not starting with
    ``-``), it is loaded and validated as ``config_type`` via
    :func:`gaussianx.experiment.load`, and any trailing flags override individual
    fields through ``tyro``. Otherwise all flags are parsed directly into
    ``config_type``.

    Parameters
    ----------
    config_type : type[T]
        ``Config`` struct type to parse.
    fn : Callable[[T], R]
        Function invoked with the parsed configuration instance.
    argv : Sequence[str] or None, optional
        Explicit argument vector. Defaults to ``sys.argv[1:]``.
    prog : str or None, optional
        Program name shown in CLI help output.

    Returns
    -------
    R
        Return value of ``fn(config)``.
    """
    tyro = _import_tyro()
    args = list(sys.argv[1:] if argv is None else argv)
    cascade = (tyro.conf.CascadeSubcommandArgs,)

    if (
        args
        and not args[0].startswith("-")
        and Path(args[0]).suffix.lower() in {".toml", ".json"}
    ):
        default = load(args[0], config_type)
        cfg = tyro.cli(
            config_type,
            default=default,
            prog=prog,
            args=args[1:],
            config=cascade,
        )
    else:
        cfg = tyro.cli(
            config_type,
            prog=prog,
            args=args,
            config=cascade,
        )
    return fn(cfg)


def subcommand_cli(
    commands: Mapping[str, Callable[..., Any]],
    *,
    argv: Sequence[str] | None = None,
    prog: str | None = None,
) -> Any:
    r"""Dispatch a subcommand CLI built from a mapping of callables via ``tyro``.

    Parameters
    ----------
    commands : Mapping[str, Callable[..., Any]]
        Mapping from subcommand name to typed callable.
    argv : Sequence[str] or None, optional
        Explicit argument vector. Defaults to ``sys.argv[1:]``.
    prog : str or None, optional
        Program name shown in CLI help output.

    Returns
    -------
    Any
        Return value of the selected subcommand callable.
    """
    tyro = _import_tyro()
    args = list(sys.argv[1:] if argv is None else argv)
    return tyro.extras.subcommand_cli_from_dict(
        dict(commands),
        prog=prog,
        args=args,
        config=(tyro.conf.CascadeSubcommandArgs,),
    )


__all__ = [
    "run_cli",
    "subcommand_cli",
]
