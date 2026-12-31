r"""Lazy ``tyro`` command-line wrappers for typed experiment configurations.

``tyro`` is imported lazily inside the public functions so ``gaussianx`` and
``gaussianx.experiment`` can be imported in environments without the
``[benchmarks]`` extra.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from functools import partial
from itertools import chain
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

import jax

from .. import plotting
from .config import Config, load
from .harness import read_data, write_data
from .store import ROOT, Run, sweep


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
    r"""Options of :func:`make_files`. A script adds its own in a subclass, for example the sizes of its lattices."""

    stage: Literal["run", "collect", "plot"] = "run"
    """Compute the runs, write the files and draw the figures, or only draw the figures."""
    figures: tuple[str, ...] = ()
    """Only these files, or groups of their runs."""
    root: Path | None = None
    """Folder of the runs."""
    shard: tuple[int, int] | None = None
    """Only the runs whose digest is the first number modulo the second one."""
    workers: int = 1
    """Number of processes."""


def make_files(
    files: Mapping[str, tuple[Any, Callable[[Any], Any]]],
    data: str | Path,
    options: SweepOptions,
    *,
    root: str | Path = ROOT,
    compute: Callable[[Any, Run], Any] | None = None,
    plot: Callable[[], None] | None = None,
) -> None:
    r"""Compute the runs of a paper, write the files that are made of them, or draw its figures.

    The stage ``run`` only computes, so that the tasks of a job array can share the runs. ``collect``
    writes the files whose runs are complete and then calls ``plot``. Runs and files are computed in
    double precision.

    Parameters
    ----------
    files : Mapping[str, tuple[Any, Callable]]
        For the name of every file its runs and a function. The runs are given as one configuration, or as
        configurations in nested lists, tuples and dictionaries. The function takes the same structure with
        the finished :class:`Run` of every configuration, and returns the content of the file for
        :func:`write_data`. For a file that needs no runs, `None` stands in their place, and the function
        takes no argument. Files are written in this order, so a file that is made of others follows them.
    data : str or Path
        Folder of the files.
    options : SweepOptions
        Usually from the command line, as in the example. ``options.figures`` holds names of files, with or
        without their suffix, or keys of the dictionaries that contain their runs. A name that is both
        stands for the file.
    root : str or Path, optional
        Folder of the runs if ``options.root`` is `None`.
    compute : Callable or None, optional
        Computes a configuration as in :func:`sweep`. The default is its method ``compute(run)``. The wall time
        is added to the metrics as ``seconds``, unless they have an entry with this name.
    plot : Callable or None, optional
        Draws the figures from the files, for example with :func:`draw_figures`.

    Examples
    --------
    ::

        class Options(SweepOptions):
            L: int = 32  # sites of the chain

        def main(options: Options) -> None:
            chains = [Chain(L=options.L, V=V) for V in (0.5, 1.0, 1.5)]
            make_files({"energy.csv": (chains, energies)}, "data", options)

        run_cli(Options, main)
    """
    if options.stage == "plot" and plot is None:
        raise ValueError("this script draws no figures from its files")
    root = options.root or root
    chosen = _choose(files, set(options.figures))
    if options.stage == "run":
        configs = chain.from_iterable(chosen.values())
        done = sweep(configs, partial(_compute, compute), root=root, shard=options.shard, workers=options.workers)
        print(f"{len(done)} runs, {sum(run.metrics.get('seconds', 0.0) for run in done):.0f} s of computation")
        return
    if options.stage == "collect":
        for name in chosen:
            configs, content = files[name]
            runs = _map(partial(Run.of, root=root), configs)
            complete = [run.complete for _, run in _leaves(runs)]
            if not all(complete):
                print(f"{name}: {complete.count(False)} of {len(complete)} runs are missing")
                continue
            with jax.enable_x64():
                write_data(Path(data) / name, content() if runs is None else content(runs))
    if plot is not None:
        plot()


def draw_figures(
    figures: Mapping[Any, tuple],
    data: str | Path,
    pdf: str | Path,
    webp: str | Path | None = None,
    *,
    as_dict: bool = False,
) -> None:
    r"""Draw figures from their data files and save them as PDF and WebP files.

    Parameters
    ----------
    figures : Mapping[Any, tuple]
        For the name of every figure a function and the names of its files. The function takes the contents
        of the files from :func:`read_data` and returns the figure.
    data : str or Path
        Folder of the files.
    pdf, webp : str or Path
        Paths of the figures with ``{}`` in the place of the name. Without ``webp`` only PDF files are written.
    as_dict : bool, optional
        Option of :func:`read_data`.

    Examples
    --------
    ::

        FIGURES = {"energy": (draw_energy, "energy.csv"), "phases": (draw_phases, "lines.csv", "maps.nc")}
        plot = partial(draw_figures, FIGURES, "data", "fig_{}.pdf")
        make_files(FILES, "data", options, plot=plot)
    """
    with plotting.style():
        for name, (draw, *files) in figures.items():
            fig = draw(*(read_data(Path(data) / file, as_dict=as_dict) for file in files))
            asset = None if webp is None else str(webp).format(name)
            plotting.savefig(fig, str(pdf).format(name), webp=asset, close=True)


def _choose(files: Mapping[str, tuple[Any, Callable]], wanted: set[str]) -> dict[str, list[Any]]:
    """Configurations of the wanted files, or of the wanted groups in them, or of all files if none are named."""
    titles = {name: {name, Path(name).stem} for name in files}
    known = every_title = set().union(*titles.values())
    chosen = {}
    for name, (configs, _) in files.items():
        leaves = [(titles[name] | (keys - every_title), config) for keys, config in _leaves(configs)]
        known = known.union(*(keys for keys, _ in leaves))
        selected = [config for keys, config in leaves if not wanted or wanted & keys]
        if selected or not wanted or wanted & titles[name]:
            chosen[name] = selected
    if unknown := wanted - known:
        raise ValueError(f"unknown figures {sorted(unknown)}; choose from {[Path(name).stem for name in files]}")
    return chosen


def _compute(compute: Callable[[Any, Run], Any] | None, config: Any, run: Run) -> Any:
    """Compute a configuration in double precision, and add the wall time to the metrics that it returns."""
    start = perf_counter()
    with jax.enable_x64():
        result = jax.block_until_ready(config.compute(run) if compute is None else compute(config, run))
    if result is None:  # the results are already in the folder of the run
        return None
    metrics, *others = result if isinstance(result, tuple) else (result,)
    timed = {"seconds": perf_counter() - start, **metrics}
    return (timed, *others) if others else timed


def _leaves(tree: Any, keys: frozenset[str] = frozenset()) -> Iterator[tuple[frozenset[str], Any]]:
    """The objects in nested lists, tuples and dictionaries, with the keys that lead to each. `None` is no object."""
    if isinstance(tree, Mapping):
        for key, part in tree.items():
            yield from _leaves(part, keys | {str(key)})
    elif isinstance(tree, list | tuple):
        for part in tree:
            yield from _leaves(part, keys)
    elif tree is not None:
        yield keys, tree


def _map(fn: Callable[[Any], Any], tree: Any) -> Any:
    """Apply `fn` to the objects of :func:`_leaves`. Unlike `jax.tree.map` it keeps the order of the dictionaries."""
    if isinstance(tree, Mapping):
        return {key: _map(fn, part) for key, part in tree.items()}
    if isinstance(tree, list | tuple):
        return type(tree)(_map(fn, part) for part in tree)
    return None if tree is None else fn(tree)


__all__ = [
    "SweepOptions",
    "make_files",
    "run_cli",
    "subcommand_cli",
]
