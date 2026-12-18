r"""Content-addressed experiment configuration, storage, and typed CLI utilities.

Define experiments as frozen :class:`Config` structs (with :class:`Choice`
tagged unions for interchangeable models, ansatzes, or solvers), store outputs
in hash-addressed :class:`Run` directories with atomic writes and Equinox
checkpoints, and aggregate sweeps via :func:`records` or :func:`table`.
Benchmark scripts share :func:`write_rows` and :func:`read_rows` for CSV
tables, :func:`parse_floats` for list arguments, and :func:`timed` for timing.

Inspect a ``runs/`` directory from the terminal with
``python -m gaussianx.experiment {list,show,table}``.
"""

from .cli import run_cli, subcommand_cli
from .config import Choice, Config, Resources, digest, dump, identity, load, replace
from .store import ROOT, Run, cache_or_run, records, runs, table
from .harness import parse_floats, read_rows, timed, write_rows

__all__ = [
    "ROOT",
    "Choice",
    "Config",
    "Resources",
    "Run",
    "cache_or_run",
    "digest",
    "dump",
    "identity",
    "load",
    "parse_floats",
    "read_rows",
    "records",
    "replace",
    "run_cli",
    "runs",
    "subcommand_cli",
    "table",
    "timed",
    "write_rows",
]
