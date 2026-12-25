r"""Lazy ``tyro`` command-line wrappers for typed experiment configurations.

``tyro`` is imported lazily inside the public functions so ``gaussianx`` and
``gaussianx.experiment`` can be imported in environments without the
``[benchmarks]`` extra.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

from .config import Config, load
from .store import sweep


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


def run_cli[T, R](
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


class SweepOptions(Config):
    """Command line of :func:`sweep_cli`."""

    stage: Literal["run", "collect", "plot"] = "run"
    figures: tuple[str, ...] = ()
    root: Path = Path("runs")
    shard: tuple[int, int] | None = None
    workers: int = 1


def sweep_cli(
    grid: Mapping[str, Sequence[Config]],
    compute: Callable[..., Any],
    collect: Callable[[Path], None],
    root: str | Path,
    *,
    plot: Callable[[], None] | None = None,
    argv: Sequence[str] | None = None,
) -> None:
    r"""Command line of a script that computes the configurations of several figures and then writes its tables.

    ``--stage run`` sweeps the grid, optionally only the names in ``--figures`` and with
    ``--shard i n`` or ``--workers k`` as in :func:`gaussianx.experiment.sweep`.
    ``--stage collect`` calls ``collect(root)`` and then ``plot()``, and ``--stage plot`` only
    ``plot()``, which draws the figures again from the written tables.

    Parameters
    ----------
    grid : Mapping[str, Sequence[Config]]
        Configurations of each figure.
    compute : Callable
        Computes one configuration, as in :func:`gaussianx.experiment.sweep`.
    collect : Callable[[Path], None]
        Reads the finished runs below a root and writes the tables. :func:`gaussianx.experiment.finished`
        selects the figures whose runs are all there.
    root : str or Path
        Default root of the runs.
    plot : Callable[[], None] or None, optional
        Draws the figures from the tables.
    argv : Sequence[str] or None, optional
        Explicit argument vector. Defaults to ``sys.argv[1:]``.
    """
    options = _import_tyro().cli(SweepOptions, default=SweepOptions(root=Path(root)), args=argv)
    if options.stage == "plot" and plot is None:
        raise ValueError("this script draws no figures from its tables")
    if options.stage != "run":
        if options.stage == "collect":
            collect(options.root)
        if plot is not None:
            plot()
        return
    if unknown := set(options.figures) - set(grid):
        raise ValueError(f"unknown figures {sorted(unknown)}; choose from {list(grid)}")
    configs = [c for name, group in grid.items() if not options.figures or name in options.figures for c in group]
    done = sweep(configs, compute, root=options.root, shard=options.shard, workers=options.workers)
    seconds = sum(run.metrics.get("seconds", 0.0) for run in done)
    print(f"{len(done)} runs" + (f", {seconds:.0f} s of computation" if seconds else ""))


__all__ = [
    "SweepOptions",
    "run_cli",
    "subcommand_cli",
    "sweep_cli",
]
