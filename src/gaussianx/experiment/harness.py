r"""CSV tables, list arguments, wall-clock timing and peak memory shared by benchmark scripts.

:func:`write_rows` and :func:`read_rows` use the standard-library ``csv``
module, so result tables need neither pandas nor NumPy.
"""

from __future__ import annotations

import csv
import io
import os
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from time import perf_counter
from typing import Any

from .config import _atomic_open


def write_rows(
    path: str | Path,
    rows: Iterable[Mapping[str, Any] | Sequence[Any]],
    columns: Sequence[str] | None = None,
    *,
    extras: str = "raise",
    lineterminator: str = "\r\n",
) -> Path | None:
    r"""Write a CSV table atomically, creating parent directories.

    Parameters
    ----------
    path : str or Path
        Destination file, encoded as UTF-8.
    rows : iterable of mappings or sequences
        Table rows. Mapping rows are written by column name, with a missing
        key written as an empty field. Sequence rows are written in order and
        require ``columns`` for the header.
    columns : sequence of str, optional
        Header and column order. Defaults to the keys of the first mapping row.
    extras : {"raise", "ignore"}, optional
        Whether a mapping key outside ``columns`` raises ``ValueError`` or is
        dropped.
    lineterminator : str, optional
        Row terminator; the ``csv`` default is ``"\r\n"``.

    Returns
    -------
    Path or None
        The written path, or ``None`` when there are neither rows nor columns,
        in which case no file is written.
    """
    rows = list(rows)
    if columns is None:
        if not rows:
            return None
        if not isinstance(rows[0], Mapping):
            raise ValueError("Sequence rows need explicit columns.")
        columns = list(rows[0].keys())
    else:
        columns = list(columns)
    buffer = io.StringIO(newline="")
    if rows and not isinstance(rows[0], Mapping):
        writer = csv.writer(buffer, lineterminator=lineterminator)
        writer.writerow(columns)
        writer.writerows(rows)
    else:
        table = csv.DictWriter(
            buffer, fieldnames=columns, extrasaction=extras, lineterminator=lineterminator
        )
        table.writeheader()
        table.writerows(rows)
    path = Path(path)
    if path.exists():
        mode = path.stat().st_mode & 0o777
    else:
        umask = os.umask(0)
        os.umask(umask)
        mode = 0o666 & ~umask
    with _atomic_open(path) as handle:
        handle.write(buffer.getvalue().encode("utf-8"))
        # The temporary file is private; give the table ordinary permissions.
        os.fchmod(handle.fileno(), mode)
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
        Source file, decoded as UTF-8.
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
    with Path(path).open("r", newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if types is None and default is str:
        return rows
    types = {} if types is None else types
    return [{k: types.get(k, default)(v) for k, v in row.items()} for row in rows]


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
    import jax
    import numpy as np

    jax.block_until_ready(f(*args))
    samples = []
    for _ in range(repeats):
        start = perf_counter()
        result = jax.block_until_ready(f(*args))
        samples.append(perf_counter() - start)
    return result, 1000 * np.median(samples)


def peak_rss_mb() -> float:
    r"""Return the peak resident memory of this process in MiB.

    Reads ``ru_maxrss`` from ``resource.getrusage``, which counts bytes on macOS
    and kibibytes on Linux. The ``resource`` module is Unix-only, so it is
    imported on call.
    """
    import resource

    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2**20 if sys.platform == "darwin" else rss / 2**10
