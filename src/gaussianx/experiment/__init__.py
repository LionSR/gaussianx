r"""Content-addressed experiment configuration, storage, and typed CLI utilities.

Define experiments as frozen :class:`Config` structs (with :class:`Choice`
tagged unions for interchangeable models, ansatzes, or solvers), store outputs
in hash-addressed :class:`Run` directories with atomic writes and Equinox
checkpoints, run a parameter scan (or one shard of it per Slurm array task)
with :func:`sweep`, and aggregate runs with :func:`records` and :func:`stacked`.
:func:`make_files` is the command line of a paper: it computes the runs behind
every data file, writes the files, and draws the figures, for example with
:func:`draw_figures`.
Benchmark scripts share :func:`write_rows` and :func:`read_rows` for CSV
tables, :func:`write_arrays` and :func:`read_arrays` for NetCDF arrays,
:func:`write_data` and :func:`read_data` for either by the suffix of the file,
:func:`parse_floats` for list arguments, and :func:`timed` for timing.

Inspect a ``runs/`` directory from the terminal with
``python -m gaussianx.experiment {list,show,table}``.

Results that several scripts or users reuse live under one data root given by
the environment variable ``GAUSSIANX_DATA``; when it is unset the root is
:data:`ROOT` (``runs`` in the working directory). :func:`data_root` returns
``$GAUSSIANX_DATA/<name>`` for one kind of data, so every program that reads
or writes it agrees on the location. The results of :mod:`gaussianx.reference`,
for example, are ordinary runs under ``data_root("reference")``, in one folder
per method:

```sh
export GAUSSIANX_DATA=/shared/gaussianx-data
python -m gaussianx.experiment list --root "$GAUSSIANX_DATA/reference/ed"
```
"""

from .cli import SweepOptions, draw_figures, make_files, run_cli, subcommand_cli
from .config import Choice, Config, Resources, digest, dump, identity, load, replace
from .store import ROOT, Run, cache_or_run, data_root, process_map, records, runs, stacked, sweep
from .harness import (
    compare_intervals,
    hardware_label,
    hardware_summary,
    parse_floats,
    peak_rss_bytes,
    read_arrays,
    read_data,
    read_rows,
    timed,
    write_arrays,
    write_data,
    write_rows,
)

__all__ = [
    "ROOT",
    "Choice",
    "Config",
    "Resources",
    "Run",
    "SweepOptions",
    "cache_or_run",
    "compare_intervals",
    "data_root",
    "digest",
    "draw_figures",
    "dump",
    "hardware_label",
    "hardware_summary",
    "identity",
    "load",
    "make_files",
    "parse_floats",
    "peak_rss_bytes",
    "process_map",
    "read_arrays",
    "read_data",
    "read_rows",
    "records",
    "replace",
    "run_cli",
    "runs",
    "stacked",
    "subcommand_cli",
    "sweep",
    "timed",
    "write_arrays",
    "write_data",
    "write_rows",
]
