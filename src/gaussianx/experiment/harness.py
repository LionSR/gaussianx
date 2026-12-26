r"""CSV tables, NetCDF arrays, list arguments, and timing shared by benchmark scripts.

Saved results use two formats that every common language reads. A table or
curve is a CSV file: :func:`write_rows` and :func:`read_rows` use the
standard-library ``csv`` module, so tables need neither pandas nor NumPy. A
multi-dimensional array is a NetCDF4 file with named dimensions:
:func:`write_arrays` and :func:`read_arrays` go through
`xarray <https://docs.xarray.dev>`_ (install the ``arrays`` extra).
"""

from __future__ import annotations

import csv
import gzip
import io
import json
import os
import platform
import tempfile
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import contextmanager, nullcontext
from itertools import chain
from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Any

import jax
import numpy as np

from .config import _atomic_open

if TYPE_CHECKING:
    import pandas as pd


def compare_intervals(prediction, observed, lower, upper=None, *, eligible=True, present=True):
    r"""Compare predictions with quoted, possibly asymmetric, measurement errors.

    All arguments broadcast, e.g. predictions of shape `(methods, points)`
    and measurements of shape `(points,)`. `lower` and `upper` are the
    nonnegative widths below and above the measured value. Omit `upper`
    for symmetric errors. Only these widths enter the comparison.

    Returns the signed residual (prediction minus measurement) and one
    finding per entry. A missing calculation (`present=False`) gives
    `"no_prediction"`. Nonfinite values, missing errors, failed convergence
    tests or other exclusions (`eligible=False`) give `"inconclusive"`.
    The remaining entries give `"within"` or `"outside"` the closed
    interval. The residual is kept whenever both values are available.
    These are descriptive pointwise comparisons. They require no
    assumption of independent errors.
    """
    y, x, lo, hi, valid, available = np.broadcast_arrays(
        *[np.asarray(a, dtype=float) for a in
          (prediction, observed, lower, lower if upper is None else upper)],
        np.asarray(eligible, dtype=bool), np.asarray(present, dtype=bool),
    )
    if np.any((lo < 0) | (hi < 0)):
        raise ValueError("Supply nonnegative error widths.")
    finite = available & np.isfinite(x) & np.isfinite(y)
    residual = np.subtract(y, x, out=np.full(x.shape, np.nan), where=finite)
    ok = valid & finite & np.isfinite(lo) & np.isfinite(hi)
    inside = (x - lo <= y) & (y <= x + hi)
    finding = np.select(
        [~available, ~ok, inside], ["no_prediction", "inconclusive", "within"], default="outside"
    )
    return residual, finding


@contextmanager
def _csv_stream(path: Path):
    """Keep the text and compressed streams separate from the atomic file."""
    with _atomic_open(path) as handle:
        if path.suffix == ".gz":
            # A text flush must not insert a sync marker in the deflate stream.
            output = io.BufferedWriter(
                gzip.GzipFile(filename="", mode="wb", fileobj=handle, mtime=0)
            )
        else:
            output = nullcontext(handle)
        with output as stream:
            text = io.TextIOWrapper(stream, encoding="utf-8", newline="")
            try:
                yield text
            finally:
                # The outer context still needs the file open for fsync.
                text.detach()


def write_rows(
    path: str | Path,
    rows: Iterable[Mapping[str, Any] | Sequence[Any]] | pd.DataFrame,
    columns: Sequence[str] | None = None,
    *,
    extras: str = "raise",
    lineterminator: str = "\n",
    float_format: str | None = None,
) -> Path | None:
    r"""Write a CSV table atomically, creating parent directories.

    Parameters
    ----------
    path : str or Path
        Destination file, encoded as UTF-8. A `.gz` suffix requests
        gzip compression without the time stamp or output name.
    rows : iterable of mappings or sequences, or pandas.DataFrame
        Table rows. Mapping rows are written by column name, with a missing
        key written as an empty field. Sequence rows are written in order and
        require ``columns`` for the header. Iterables are consumed once.
        Data frames are written without the index, with empty fields for
        missing values.
    columns : sequence of str, optional
        Header and column order. Defaults to the keys of all mapping rows in
        the order of their first appearance, for which the rows are collected.
    extras : {"raise", "ignore"}, optional
        Whether a mapping key outside ``columns`` raises ``ValueError`` or is
        dropped.
    lineterminator : str, optional
        Row terminator. Tables in the repository use ``"\n"``; pass
        ``"\r\n"`` for the ``csv`` module's own default.
    float_format : str, optional
        Format for floating-point columns of a data frame, e.g. ``"%.12g"``.

    Returns
    -------
    Path or None
        The written path, or ``None`` when there are neither rows nor columns,
        in which case no file is written.
    """
    path = Path(path)
    if hasattr(rows, "columns") and hasattr(rows, "to_csv"):
        if columns is not None and extras != "ignore" and set(rows.columns) - set(columns):
            raise ValueError("Data frame contains fields outside the requested columns.")
        with _csv_stream(path) as out:
            rows.to_csv(out, columns=columns, index=False, lineterminator=lineterminator,
                        float_format=float_format)
        return path
    if float_format is not None:
        raise TypeError("float_format requires a data frame.")
    if columns is None:
        rows = list(rows)
        if not rows:
            return None
        if not isinstance(rows[0], Mapping):
            raise ValueError("Sequence rows need explicit columns.")
        columns = list(dict.fromkeys(name for row in rows for name in row))
    iterator = iter(rows)
    empty = object()
    first = next(iterator, empty)
    with _csv_stream(path) as out:
        if isinstance(first, Mapping):
            table = csv.DictWriter(
                out, fieldnames=list(columns), extrasaction=extras, lineterminator=lineterminator
            )
            table.writeheader()
            table.writerows(chain((first,), iterator))
        else:
            writer = csv.writer(out, lineterminator=lineterminator)
            writer.writerow(columns)
            if first is not empty:
                writer.writerows(chain((first,), iterator))
    return path


def read_rows(
    path: str | Path,
    *,
    types: Mapping[str, Callable[[str], Any]] | None = None,
    default: Callable[[str], Any] = str,
) -> list[dict[str, Any]]:
    r"""Read a CSV table with a header row into a list of dictionaries.

    Parameters
    ----------
    path : str or Path
        Source file, decoded as UTF-8. A `.gz` suffix denotes gzip.
    types : mapping from str to callable, optional
        Converters for named columns, for instance ``{"N": int, "panel": str}``.
    default : callable, optional
        Converter for every other column. The default keeps the strings, so
        ``read_rows(path)`` equals ``list(csv.DictReader(...))``.

    Returns
    -------
    list of dict
        One dictionary per data row, keyed by the header in file order.
    """
    opener = gzip.open if Path(path).suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if types is None and default is str:
        return rows
    types = {} if types is None else types
    return [{k: types.get(k, default)(v) for k, v in row.items()} for row in rows]


_COMPRESS_FROM = 4096  # bytes; below this the chunk index outweighs the saving


def write_arrays(
    path: str | Path,
    dataset: Any,
    dims: Mapping[str, Sequence[str]] | None = None,
) -> Path:
    r"""Write an ``xarray.Dataset``, or a mapping of arrays, as a NetCDF4 file, atomically.

    NetCDF has no complex type, so a complex variable ``name`` is stored as
    the two real variables ``name_re`` and ``name_im``; :func:`read_arrays`
    joins them again, and any other language reads two ordinary arrays.
    Variables of 4 kB or more are compressed (zlib with byte shuffling).

    Name every dimension, give coordinates their values, and put units,
    conventions (total or per site) and provenance in ``attrs``: the file
    should be readable without the script that wrote it.

    Parameters
    ----------
    path : str or Path
        Destination file, by convention with the suffix ``.nc``. Parent
        directories are created.
    dataset : xarray.Dataset or mapping from str to array
        Variables with named dimensions; coordinates must be real. A plain
        mapping of arrays needs ``dims``.
    dims : mapping from str to sequence of str, optional
        For a mapping of arrays: the dimension names of each array. An array
        left out must be a scalar.

    Returns
    -------
    Path
        The written path.
    """
    if not hasattr(dataset, "data_vars"):  # a plain mapping; a Dataset is a Mapping too
        import xarray as xr

        dims = {} if dims is None else dims
        dataset = xr.Dataset({name: (tuple(dims.get(name, ())), np.asarray(value)) for name, value in dataset.items()})
    elif dims is not None:
        raise ValueError("dims applies to a mapping of arrays; a Dataset names its own dimensions.")
    complex_names = [name for name, v in dataset.variables.items() if v.dtype.kind == "c"]
    if any("complex_part" in v.attrs for name, v in dataset.variables.items() if name not in complex_names):
        raise ValueError("The attribute 'complex_part' is reserved for the parts of complex variables.")
    if set(complex_names) & set(dataset.coords):
        raise ValueError("Complex coordinates are not supported.")
    parts = {}
    for name in complex_names:
        for suffix, part in (("_re", dataset[name].real), ("_im", dataset[name].imag)):
            if name + suffix in dataset.variables:
                raise ValueError(f"{name + suffix!r} clashes with a part of complex {name!r}.")
            parts[name + suffix] = part.assign_attrs(dataset[name].attrs, complex_part=suffix[1:])
    stored = dataset.drop_vars(complex_names).assign(parts)
    packed = {"zlib": True, "complevel": 4, "shuffle": True}
    encoding = {name: packed for name, v in stored.variables.items() if v.nbytes >= _COMPRESS_FROM}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, partial_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    os.close(fd)
    partial = Path(partial_name)
    # mkstemp reserves a unique name but makes the file private; let the writer create it afresh.
    partial.unlink()
    try:
        stored.to_netcdf(partial, engine="netcdf4", encoding=encoding)
        with partial.open("rb") as handle:
            os.fsync(handle.fileno())
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)
    return path


def read_arrays(path: str | Path, *, as_dict: bool = False) -> Any:
    r"""Read a NetCDF4 file written by :func:`write_arrays` into memory.

    Parameters
    ----------
    path : str or Path
        Source file.
    as_dict : bool, optional
        Return a dictionary of NumPy arrays, coordinates included, in place of
        the dataset. Dimension names and attributes are dropped.

    Returns
    -------
    xarray.Dataset or dict
        The stored variables, with each ``name_re``, ``name_im`` pair joined
        into the complex variable ``name``.
    """
    import xarray as xr

    stored = xr.load_dataset(path, engine="netcdf4")
    joined, parts = {}, []
    for name, real in stored.data_vars.items():
        base, imag_name = name[:-3], name[:-3] + "_im"
        if real.attrs.get("complex_part") == "re" and name.endswith("_re") and imag_name in stored:
            attrs = {k: v for k, v in real.attrs.items() if k != "complex_part"}
            joined[base] = (real + 1j * stored[imag_name]).assign_attrs(attrs)
            parts += [name, imag_name]
    dataset = stored.drop_vars(parts).assign(joined)
    if as_dict:
        return {name: variable.values for name, variable in dataset.variables.items()}
    return dataset


def write_data(path: str | Path, content: Any) -> Path | None:
    r"""Write a data file in the format of its suffix.

    Parameters
    ----------
    path : str or Path
        A `.csv` table takes a data frame or rows (:func:`write_rows`), a `.nc` file an `xarray.Dataset`
        (:func:`write_arrays`), and a `.json` file nested dictionaries and lists, whose arrays become lists.
    content : Any
        What to write.

    Returns
    -------
    Path or None
        The written path, or `None` for a table without rows, which is not written.
    """
    path = Path(path)
    match path.suffix:
        case ".csv":
            return write_rows(path, content)
        case ".nc":
            return write_arrays(path, content)
        case ".json":
            text = json.dumps(content, indent=2, ensure_ascii=False, default=lambda value: value.tolist())
            with _atomic_open(path) as handle:
                handle.write(f"{text}\n".encode())
            return path
    raise ValueError(f"Expected the suffix .csv, .nc or .json, got {path.name!r}.")


def read_data(path: str | Path, *, as_dict: bool = False) -> Any:
    r"""Read a file of :func:`write_data`: a table as a `pandas.DataFrame`, arrays as an `xarray.Dataset`.

    With `as_dict` the arrays are those of NumPy in a dictionary, as in :func:`read_arrays`.
    """
    path = Path(path)
    match path.suffix:
        case ".csv":
            import pandas as pd

            return pd.read_csv(path)
        case ".nc":
            return read_arrays(path, as_dict=as_dict)
        case ".json":
            return json.loads(path.read_text(encoding="utf-8"))
    raise ValueError(f"Expected the suffix .csv, .nc or .json, got {path.name!r}.")


def parse_floats(raw: Iterable[str] | None, default: Iterable[float]) -> list[float]:
    r"""Parse command-line tokens such as ``["0.1,0.2", "0.4"]`` into floats.

    Parameters
    ----------
    raw : iterable of str, optional
        Tokens holding comma-separated numbers.
    default : iterable of float
        Values returned, in their given order, when ``raw`` is empty or ``None``.

    Returns
    -------
    list of float
        Sorted distinct parsed values, or ``list(default)``.
    """
    if not raw:
        return list(default)
    parts = (part.strip() for token in raw for part in token.split(","))
    return sorted({float(part) for part in parts if part})


def timed(repeats: int, f: Callable[..., Any], *args: Any) -> tuple[Any, float]:
    r"""Time a JAX function after one warmup call that absorbs compilation.

    Each call is synchronized with ``jax.block_until_ready`` so asynchronous
    accelerator dispatch is included in the measurement.

    Parameters
    ----------
    repeats : int
        Number of timed calls after the warmup.
    f : callable
        Function to time.
    *args
        Positional arguments of ``f``.

    Returns
    -------
    result
        Output of the last timed call.
    milliseconds : float
        Median wall time of the timed calls.
    """
    jax.block_until_ready(f(*args))
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        result = jax.block_until_ready(f(*args))
        samples.append(perf_counter() - start)
    return result, 1000 * np.median(samples)


def peak_rss_bytes() -> int:
    r"""Return the peak resident memory of this process so far, in bytes.

    The peak covers the whole process, so in a script that runs several stages it is the
    largest of the stages run until now. `ru_maxrss` counts bytes on macOS and kibibytes
    on Linux; this converts both.
    """
    import resource
    import sys

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def hardware_summary(*, precision: str | None = None) -> dict[str, Any]:
    r"""Return an anonymized summary of the current compute hardware and JAX backend.

    Reports only generic platform metadata (`backend`, `device_kind`, `device_count`,
    `cpu_count`, `machine`, `system`, `python_version`, `jax_version`, and `precision`)
    with zero hostnames, user paths, or `sysctl` queries.
    """
    backend = str(jax.default_backend())
    devices = jax.devices()
    device_kind = str(getattr(devices[0], "device_kind", backend)) if devices else backend
    if precision is None:
        precision = "float64" if jax.config.jax_enable_x64 else "float32"
    return {
        "backend": backend,
        "device_kind": device_kind,
        "device_count": len(devices),
        "cpu_count": int(os.cpu_count() or 1),
        "machine": platform.machine() or "unknown",
        "system": platform.system() or "unknown",
        "python_version": platform.python_version(),
        "jax_version": str(getattr(jax, "__version__", "unknown")),
        "precision": str(precision),
    }


def hardware_label(*, precision: str | None = None) -> str:
    r"""Return a compact anonymized hardware label for benchmark logs and figures."""
    info = hardware_summary(precision=precision)
    backend = info["backend"]
    if backend == "cpu":
        hw = f"CPU ({info['machine']}, {info['cpu_count']} cores)"
    else:
        count = info["device_count"]
        prefix = f"{count}x " if count > 1 else ""
        hw = f"{backend.upper()} ({prefix}{info['device_kind']})"
    return f"{hw}, JAX {info['jax_version']}, {info['precision']}"
