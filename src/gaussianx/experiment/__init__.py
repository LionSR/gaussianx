r"""Content-addressed experiment configuration, storage, and typed CLI utilities.

Define experiments as frozen :class:`Config` structs (with :class:`Choice`
tagged unions for interchangeable models, ansatzes, or solvers), store outputs
in hash-addressed :class:`Run` directories with atomic writes and Equinox
checkpoints, run a parameter scan (or one shard of it per Slurm array task)
with :func:`sweep`, and aggregate it via :func:`records` or :func:`table`.
Benchmark scripts share :func:`write_rows` and :func:`read_rows` for CSV
tables, :func:`write_arrays` and :func:`read_arrays` for NetCDF arrays,
:func:`parse_floats` for list arguments, and :func:`timed` for timing.

Inspect a ``runs/`` directory from the terminal with
``python -m gaussianx.experiment {list,show,table}``.
"""

from .cli import run_cli, subcommand_cli
from .config import Choice, Config, Resources, digest, dump, identity, load, replace
from .store import ROOT, Run, cache_or_run, records, runs, sweep, table
from .harness import parse_floats, read_arrays, read_rows, timed, write_arrays, write_rows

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
    "read_arrays",
    "read_rows",
    "records",
    "replace",
    "run_cli",
    "runs",
    "subcommand_cli",
    "sweep",
    "table",
    "timed",
    "write_arrays",
    "write_rows",
]
