r"""Content-addressed on-disk run storage with Equinox checkpoints.

Each run occupies a single directory addressed by the SHA-256 digest of its
canonical configuration identity:

```text
runs/<slug>-<hash>/
    config.json      # canonical validated msgspec config
    metrics.json     # scalar observables, diagnostics, runtime metadata
    state.eqx        # optional Equinox PyTree checkpoint
    arrays.nc        # optional arrays, NetCDF4 (see `write_arrays`)
    lock             # empty, locked by the process that computes the run
```

All file writes use a temporary sibling file followed by ``os.replace``, so
preempted HPC jobs never leave truncated JSON, NumPy, or checkpoint files.
"""

from __future__ import annotations

import os
import re
import threading
import traceback
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field, replace
from functools import partial
from multiprocessing import get_context, parent_process
from pathlib import Path
from typing import Any

import equinox as eqx
import jax
import msgspec
import numpy as np

from .config import _atomic_open, digest, dump, identity, load
from .harness import read_arrays, write_arrays

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None

ROOT = Path("runs")
_MAPS, _MAX_MAPS = Path("/proc/self/maps"), Path("/proc/sys/vm/max_map_count")  # on Linux
_SLUG_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")


def data_root(name: str | None = None) -> Path:
    r"""Return the shared data directory, or its subdirectory ``name``.

    The base is the directory in the environment variable ``GAUSSIANX_DATA``
    when it is set and nonempty, and :data:`ROOT` (``runs`` in the working
    directory) otherwise. The variable is read on every call, so a job script
    can point several programs at one shared store, for example
    ``data_root("ed")`` for exact-diagonalization results. Nothing is created
    on disk.

    Parameters
    ----------
    name : str or None, optional
        Relative subdirectory for one kind of data, such as ``"ed"``.

    Returns
    -------
    Path
        ``$GAUSSIANX_DATA/<name>`` or ``runs/<name>``.
    """
    base = Path(os.environ.get("GAUSSIANX_DATA") or ROOT)
    if name is None:
        return base
    sub = Path(name)
    if sub.is_absolute() or ".." in sub.parts:
        raise ValueError(f"Expected a relative subdirectory name, got {name!r}.")
    return base / sub


def _clean_slug(raw: str, fallback: str) -> str:
    """Normalize a slug into a single safe filesystem path component."""
    cleaned = _SLUG_SAFE_RE.sub("-", raw).strip(".-_")
    return cleaned or _SLUG_SAFE_RE.sub("-", fallback).strip(".-_") or "run"


def _derive_slug(config: Any, slug: str | None) -> str:
    """Derive a filesystem-safe run directory slug from ``slug``, ``config.slug``, or the class name."""
    fallback = type(config).__name__
    if slug is not None:
        return _clean_slug(str(slug), fallback)
    if hasattr(config, "slug"):
        attr = config.slug
        raw = attr() if callable(attr) else attr
        return _clean_slug(str(raw), fallback)
    return _clean_slug(fallback, "run")


def _json_enc_hook(obj: Any) -> Any:
    if hasattr(obj, "ndim") and hasattr(obj, "item"):
        return obj.item() if obj.ndim == 0 else obj.tolist()
    if isinstance(obj, complex):
        return {"real": float(obj.real), "imag": float(obj.imag)}
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, Mapping):
        return dict(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable.")


def _to_jsonable(value: Any) -> Any:
    """Recursively convert NumPy/JAX scalars and containers to JSON-safe Python values."""
    return msgspec.to_builtins(value, str_keys=True, enc_hook=_json_enc_hook)


def _flatten(mapping: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten nested mappings using dot-separated keys."""
    out: dict[str, Any] = {}
    for key, value in mapping.items():
        full_key = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, Mapping):
            if value:
                out.update(_flatten(value, full_key))
        else:
            out[full_key] = value
    return out


@dataclass(frozen=True)
class Run:
    r"""Handle to a single content-addressed run directory.

    Parameters
    ----------
    path : Path
        Filesystem path of the run directory ``<root>/<slug>-<hash>``.
    config : Any, optional
        The configuration that :meth:`Run.of` made the handle from. A run that was found
        on disk has none, see :attr:`raw_config` and :meth:`load_config`.
    """

    path: Path
    config: Any = field(default=None, compare=False, repr=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", Path(self.path))

    @classmethod
    def of(
        cls,
        config: Any,
        root: str | Path = ROOT,
        *,
        slug: str | None = None,
    ) -> Run:
        r"""Resolve the content-addressed run directory for ``config``.

        Parameters
        ----------
        config : Any
            Experiment configuration instance.
        root : str or Path, optional
            Parent directory holding run folders. Defaults to ``Path("runs")``.
        slug : str or None, optional
            Optional human-readable prefix. When omitted, uses ``config.slug``
            if defined or ``type(config).__name__``.

        Returns
        -------
        Run
            Run handle at ``<root>/<slug>-<digest(identity(config))>``.
        """
        prefix = _derive_slug(config, slug)
        tag = digest(identity(config))
        return cls(Path(root).absolute() / f"{prefix}-{tag}", config)

    @classmethod
    def find(cls, ref: str | Path, root: str | Path = ROOT) -> Run:
        r"""Locate an existing run by path, folder name, or hash suffix.

        Parameters
        ----------
        ref : str or Path
            Existing directory path, run folder name, full hash, or unique
            hash suffix/prefix.
        root : str or Path, optional
            Parent directory to search when ``ref`` is not a directory path.

        Returns
        -------
        Run
            Unique matching run handle.

        Raises
        ------
        LookupError
            If zero or more than one run matches ``ref``.
        """
        ref_path = Path(ref)
        if ref_path.is_dir():
            return cls(ref_path.absolute())

        ref_str = str(ref)
        if not ref_str:
            raise LookupError("Empty run reference.")

        all_runs = list(runs(root))
        exact = [
            run for run in all_runs if run.path.name == ref_str or run.id == ref_str
        ]
        if len(exact) == 1:
            return exact[0]

        matches = [
            run
            for run in all_runs
            if run.path.name.endswith(ref_str) or run.id.startswith(ref_str)
        ]
        if len(matches) != 1:
            raise LookupError(f"{len(matches)} runs in {root} match {ref_str!r}.")
        return matches[0]

    @property
    def id(self) -> str:
        r"""Hex hash suffix of the run directory."""
        return self.path.name.rsplit("-", 1)[-1]

    @property
    def config_path(self) -> Path:
        r"""Path to ``config.json`` inside this run directory."""
        return self.path / "config.json"

    @property
    def metrics_path(self) -> Path:
        r"""Path to ``metrics.json`` inside this run directory."""
        return self.path / "metrics.json"

    @property
    def arrays_path(self) -> Path:
        r"""Path to ``arrays.nc`` inside this run directory."""
        return self.path / "arrays.nc"

    def state_path(self, name: str = "state.eqx") -> Path:
        r"""Path to an Equinox checkpoint file inside this run directory."""
        return self.path / name

    @property
    def exists(self) -> bool:
        r"""Whether ``config.json`` has been recorded on disk."""
        return self.config_path.is_file()

    @property
    def complete(self) -> bool:
        r"""Whether both ``config.json`` and ``metrics.json`` exist on disk."""
        return self.config_path.is_file() and self.metrics_path.is_file()

    def record(self, config: Any) -> None:
        r"""Atomically write ``config.json``, refusing configs for another run.

        Parameters
        ----------
        config : Any
            Configuration whose canonical identity digest matches ``self.id``.

        Raises
        ------
        ValueError
            If ``digest(identity(config))`` does not match ``self.id``.
        """
        expected_id = digest(identity(config))
        if expected_id != self.id:
            raise ValueError(
                f"Config identity digest {expected_id!r} does not match run "
                f"{self.path.name!r} (expected {self.id!r})."
            )
        self.path.mkdir(parents=True, exist_ok=True)
        dump(self.config_path, config)

    def load_config[T](self, kind: type[T]) -> T:
        r"""Load and validate ``config.json`` as ``kind``."""
        return load(self.config_path, kind)

    @property
    def raw_config(self) -> dict[str, Any]:
        r"""Decode ``config.json`` as a plain Python dictionary."""
        return msgspec.json.decode(self.config_path.read_bytes())

    def save_metrics(
        self, metrics: Mapping[str, Any], *, merge: bool = False
    ) -> None:
        r"""Atomically write ``metrics.json``, converting NumPy and JAX scalars.

        Parameters
        ----------
        metrics : Mapping[str, Any]
            Scalar observables, diagnostics, or runtime metadata.
        merge : bool, optional
            If ``True`` and ``metrics.json`` already exists, merge new keys
            over the existing metrics dictionary before writing.
        """
        payload = _to_jsonable(dict(metrics))
        if merge and self.metrics_path.is_file():
            existing = msgspec.json.decode(self.metrics_path.read_bytes())
            if isinstance(existing, dict):
                payload = {**existing, **payload}
        self.path.mkdir(parents=True, exist_ok=True)
        dump(self.metrics_path, payload)

    @property
    def metrics(self) -> dict[str, Any]:
        r"""Return decoded ``metrics.json``, or an empty dict if absent."""
        if not self.metrics_path.is_file():
            return {}
        return msgspec.json.decode(self.metrics_path.read_bytes())

    def save_arrays(
        self, arrays: Mapping[str, Any], *, dims: Mapping[str, Sequence[str]] | None = None
    ) -> None:
        r"""Atomically save arrays to ``arrays.nc`` with :func:`write_arrays`.

        Parameters
        ----------
        arrays : xarray.Dataset or Mapping[str, Any]
            Arrays with named dimensions, or a mapping; JAX or NumPy arrays are
            converted via ``np.asarray``.
        dims : Mapping[str, Sequence[str]] or None, optional
            For a mapping: dimension names per array. Arrays without an entry get
            ``<name>_0, <name>_1, ...``.
        """
        if not hasattr(arrays, "data_vars"):
            defaults = {key: [f"{key}_{axis}" for axis in range(np.ndim(value))] for key, value in arrays.items()}
            dims = {**defaults, **(dims or {})}
        write_arrays(self.arrays_path, arrays, dims)

    def load_arrays(self) -> dict[str, np.ndarray]:
        r"""Load all arrays stored in ``arrays.nc`` into a plain dictionary."""
        if not self.arrays_path.is_file():
            raise FileNotFoundError(f"{self.arrays_path} does not exist.")
        return read_arrays(self.arrays_path, as_dict=True)

    def results(self) -> dict[str, Any]:
        r"""Settings, metrics and arrays of a complete run in one dictionary, with the names of :func:`records`."""
        if not self.complete:
            raise FileNotFoundError(f"{self.path} holds no complete run.")
        arrays = self.load_arrays() if self.arrays_path.is_file() else {}
        return _flatten(self.raw_config) | _flatten(self.metrics) | arrays

    def save_state(self, pytree: Any, name: str = "state.eqx") -> None:
        r"""Atomically serialize a JAX/Equinox PyTree to ``<run>/<name>``.

        Parameters
        ----------
        pytree : Any
            Variational state or arbitrary JAX PyTree.
        name : str, optional
            Checkpoint filename relative to the run directory.
        """
        target = self.state_path(name)
        with _atomic_open(target) as handle:
            eqx.tree_serialise_leaves(handle, pytree)

    def load_state[T](self, like: T, name: str = "state.eqx") -> T:
        r"""Deserialize an Equinox PyTree checkpoint matching template ``like``.

        Parameters
        ----------
        like : T
            Template PyTree providing structure, leaf shapes, and dtypes.
        name : str, optional
            Checkpoint filename relative to the run directory.

        Returns
        -------
        T
            Restored PyTree with leaves loaded from disk.
        """
        target = self.state_path(name)
        if not target.is_file():
            raise FileNotFoundError(f"{target} does not exist.")
        return eqx.tree_deserialise_leaves(target, like)

    def checkpointed[T](self, init: T, advance: Callable[[T], T], finished: Callable[[T], Any], name: str = "checkpoint.eqx") -> T:
        r"""Iterate `state = advance(state)` until `finished(state)`, saving each state, and resume after a stop.

        A long solve or evolution split into chunks: `advance` runs one chunk and
        must be a deterministic function of the state it is given, so a resumed run
        equals an uninterrupted one. The first state is the checkpoint
        ``<run>/<name>`` if it exists, otherwise `init`, which is also the template
        it is loaded with; every later state is written atomically before
        `finished` is evaluated, so `finished` may also stop the process (for a time
        limit) without losing the chunk. The checkpoint is deleted at the end.

        Examples
        --------
        A long L-BFGS solve in chunks of 500 steps, with the curvature memory kept::

            init = minimizers.lbfgs(f, x0, gtol=tol, max_steps=0, keep_state=True)
            result = run.checkpointed(
                init,
                lambda r: minimizers.lbfgs(f, r.aux["state"], gtol=tol, max_steps=r.steps + 500),
                lambda r: r.converged | ~r.aux["state"].active | (r.steps >= total),
            )
        """
        state = self.load_state(init, name) if self.state_path(name).is_file() else init
        while not bool(finished(state)):
            state = advance(state)
            self.save_state(state, name)
        self.state_path(name).unlink(missing_ok=True)
        return state

    def trajectory(
        self,
        driver: Any,
        n_steps: int,
        observe: Callable[..., Any],
        *,
        stride: int = 1,
        every: int = 240,
        name: str = "checkpoint.eqx",
    ) -> tuple[Any, Any]:
        r"""`driver.trajectory(n_steps, observe, stride=stride)` in chunks of `every` steps, to resume after a stop.

        The checkpoint of :meth:`checkpointed` holds the state and all samples so far. The chunks do not depend on
        where a run stops, so a resumed evolution equals an uninterrupted one.

        Parameters
        ----------
        driver : gaussianx.driver.RealTime, ImaginaryTime or FreeEnergy
            The evolution and its initial state. To share one compiled program between runs, a time-dependent
            Hamiltonian should be a PyTree such as ``jax.tree_util.Partial(H_of_parameters_and_t, parameters)``.
        n_steps : int
            Number of steps, a multiple of `stride`.
        observe : Callable
            Observer as for `driver.trajectory`. It sees the state at step 0 as `initial` in every chunk.
        stride : int, optional
            Steps between two samples.
        every : int, optional
            Steps between two checkpoints, rounded down to a multiple of `stride`.
        name : str, optional
            File of the checkpoint. Two evolutions in one run need different names.

        Returns
        -------
        tuple
            The last state, and the samples as NumPy arrays with time on the first axis.
        """
        if n_steps < 0 or stride < 1 or n_steps % stride:
            raise ValueError(f"n_steps must be a nonnegative multiple of stride, got {n_steps} and {stride}.")
        begin, first = driver.trajectory(0, observe, stride=stride)
        later = n_steps // stride
        samples = jax.tree.map(lambda x: np.concatenate([x, np.zeros((later, *x.shape[1:]), x.dtype)]), first)
        chunk = max(every // stride, 1) * stride

        def advance(carry):
            done, state, samples = carry
            done = int(done)
            steps = min(chunk, n_steps - done)
            part = replace(driver, variational_state=state, t0=driver.t0 + done * driver.dt)
            state, new = part.trajectory(steps, observe, stride=stride, reference=begin)
            rows = slice(done // stride + 1, (done + steps) // stride + 1)
            for kept, values in zip(jax.tree.leaves(samples), jax.tree.leaves(new), strict=True):
                kept[rows] = values[1:]
            return np.int64(done + steps), state, samples

        start = (np.int64(0), begin, samples)
        _, state, samples = self.checkpointed(start, advance, lambda carry: carry[0] >= n_steps, name)
        return state, samples


@contextmanager
def _exclusive(run: Run) -> Iterator[None]:
    """Wait until no other process computes `run`, and keep the others waiting. The lock ends with the process."""
    run.path.mkdir(parents=True, exist_ok=True)
    # The file stays in the directory: whoever waits for a deleted file would not exclude those who create it again.
    with (run.path / "lock").open("w") as handle:
        if fcntl is not None:
            with suppress(OSError):  # some network file systems have no locks
                fcntl.lockf(handle, fcntl.LOCK_EX)
        yield


def cache_or_run(
    config: Any,
    compute_fn: Callable[[Run], Any],
    *,
    root: str | Path = ROOT,
    slug: str | None = None,
    force: bool = False,
    state_like: Any = None,
) -> Run:
    r"""Execute ``compute_fn`` idempotently and cache outputs under a content-addressed run.

    If the run already has both ``config.json`` and ``metrics.json`` and
    ``force`` is ``False``, ``compute_fn`` is skipped and the existing
    :class:`Run` is returned. Otherwise ``config`` is recorded, ``compute_fn(run)``
    is called, and any returned payload is saved in crash-safe order (checkpoint
    and arrays before ``metrics.json``).

    If another process is computing the same run, the call waits for it and returns
    its result, or computes the run itself if the other process fails. ``compute_fn``
    can therefore call :func:`cache_or_run` for a run that it depends on, also when the
    other points of the scan are computed at the same time. On Windows and on file
    systems without locks no call waits.

    Parameters
    ----------
    config : Any
        Experiment configuration struct.
    compute_fn : Callable[[Run], Any]
        Callable taking the :class:`Run` handle. It may save artifacts directly
        and return ``None``, or return one of:

        - a ``Mapping`` of scalar metrics,
        - a 2-tuple ``(metrics, arrays)``,
        - a 3-tuple ``(metrics, arrays, state)``.
    root : str or Path, optional
        Root directory for runs. Defaults to ``Path("runs")``.
    slug : str or None, optional
        Optional run directory slug override.
    force : bool, optional
        Recompute even if ``run.complete`` is already ``True``.
    state_like : Any, optional
        Optional template PyTree. When provided, a cached run is reused only if
        ``state.eqx`` also exists and deserializes against ``state_like``.

    Returns
    -------
    Run
        Completed run handle.
    """
    run = Run.of(config, root=root, slug=slug)

    def cached() -> bool:
        if force or not run.complete:
            return False
        if state_like is not None:
            if not run.state_path().is_file():
                return False
            run.load_state(state_like)
        return True

    if cached():
        return run
    with _exclusive(run):
        if not cached():
            if force:
                run.metrics_path.unlink(missing_ok=True)
            run.record(config)
            _save(run, compute_fn(run))
    return run


def _save(run: Run, result: Any) -> None:
    """Store what a function passed to `cache_or_run` returned, the metrics last."""
    if result is None:
        return
    if isinstance(result, tuple):
        if len(result) not in (2, 3):
            raise TypeError(
                "compute_fn tuple return must have length 2 (metrics, arrays) or "
                f"3 (metrics, arrays, state), got length {len(result)}."
            )
        metrics, arrays, state = (*result, None)[:3]
    elif isinstance(result, Mapping):
        metrics, arrays, state = result, None, None
    else:
        raise TypeError(
            "compute_fn must return None, a metrics Mapping, (metrics, arrays), or "
            f"(metrics, arrays, state); got {type(result).__name__}."
        )
    if state is not None:
        run.save_state(state)
    if arrays is not None:
        run.save_arrays(arrays)
    if metrics is not None:
        run.save_metrics(metrics)


def sweep[T](
    configs: Iterable[T],
    compute_fn: Callable[[T, Run], Any],
    *,
    shard: tuple[int, int] | None = None,
    root: str | Path = ROOT,
    force: bool = False,
    workers: int = 1,
) -> list[Run]:
    r"""Run every configuration of a parameter scan once via :func:`cache_or_run`.

    Configurations sharing the same run directory are computed once. Two
    different experiment names may have identical parameter digests. With
    ``shard=(i, n)`` only the points whose digest falls in residue class ``i``
    modulo ``n`` are visited, so ``n`` concurrent tasks sharing ``root`` (for
    instance a Slurm job array) cover the scan without overlap. The class
    depends on the digest alone: extending or reordering ``configs`` never
    moves an existing point to another shard.

    Parameters
    ----------
    configs : Iterable[T]
        Configurations of the scan.
    compute_fn : Callable[[T, Run], Any]
        Called as ``compute_fn(config, run)`` for each unfinished point, with
        the return conventions of :func:`cache_or_run`.
    shard : tuple[int, int] or None, optional
        ``(index, count)`` with ``0 <= index < count``. Defaults to every point.
    root : str or Path, optional
        Root directory for runs. Defaults to ``Path("runs")``.
    force : bool, optional
        Recompute points that are already complete.
    workers : int, optional
        Number of processes, set up as in :func:`process_map`. Each takes the next
        point as soon as it is free, as suits a scan of small problems on one node.
        For more than one, ``compute_fn`` and the configurations must be picklable
        (a module-level function, not a closure), and points that fail do not stop
        the others: an ``ExceptionGroup`` with all errors is raised at the end. In
        a single process the first error ends the scan.

    Returns
    -------
    list[Run]
        Runs of this shard in first-occurrence order, all complete when
        ``compute_fn`` returns metrics.

    Notes
    -----
    On Linux, a process that holds more than half of its allowed memory maps calls
    ``jax.clear_caches()`` before its next run and then recompiles what it needs.
    """
    index, count = shard or (0, 1)
    if not 0 <= index < count:
        raise ValueError(f"shard must satisfy 0 <= index < count, got {shard}.")
    points = {}
    for config in configs:
        run = Run.of(config, root)
        if int(run.id, 16) % count == index:
            points[run.path] = config
    point = partial(_point if workers == 1 else _attempt, compute_fn, root, force)
    done = list(process_map(point, points.values(), workers=workers))
    if errors := [result for result in done if isinstance(result, Exception)]:
        raise ExceptionGroup(f"{len(errors)} of {len(done)} runs failed", errors)
    return done


def _point(compute_fn, root, force, config) -> Run:
    # On a CPU each compiled program holds memory maps, often more than ten. By default Linux allows a process 65,530
    # of them. A scan over many array shapes reaches this limit, and the next compilation fails for lack of memory.
    with suppress(OSError):  # not Linux, or /proc is not readable
        if 2 * _MAPS.read_bytes().count(b"\n") > int(_MAX_MAPS.read_text()):
            jax.clear_caches()
    return cache_or_run(config, partial(compute_fn, config), root=root, force=force)


def _attempt(compute_fn, root, force, config) -> Run | Exception:
    """`_point` in another process. An error is returned, with its traceback as a note, because pickling drops it."""
    try:
        return _point(compute_fn, root, force, config)
    except Exception as error:
        error.add_note(f"{config}\n{traceback.format_exc()}")
        return error


def process_map(fn: Callable[..., Any], *iterables: Iterable[Any], workers: int = 1) -> Iterator[Any]:
    r"""Yield ``fn(*args)`` in order, like :func:`map`, from ``workers`` spawned processes.

    Each process has one BLAS thread and an XLA pool of ``PJRT_NPROC`` threads,
    2 by default, as suits a set of small problems on one node. The processes
    end with this one, also if it is killed. With ``workers=1`` the calls run in
    this process. For a scan of configurations use :func:`sweep`, which also
    stores each point.

    Parameters
    ----------
    fn : Callable[..., Any]
        A module-level function, or a ``functools.partial`` of one: it is
        pickled, as are its arguments and results.
    *iterables : Iterable[Any]
        Arguments, one iterable per parameter. A generator is read while the
        first calls already run.
    workers : int, optional
        Number of processes.
    """
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}.")
    if workers == 1:
        yield from map(fn, *iterables)
        return
    results = []
    with ProcessPoolExecutor(workers, get_context("spawn"), _end_with_parent) as pool:
        try:
            for args in zip(*iterables):
                with _one_thread():  # `submit` starts the process
                    results.append(pool.submit(fn, *args))
            for result in results:
                yield result.result()
        finally:
            for result in results:
                result.cancel()


def _end_with_parent() -> None:
    """Let this process end when the process that started it has ended. A pool does not do so if that one was killed."""

    def wait() -> None:
        parent_process().join()
        os._exit(1)

    threading.Thread(target=wait, daemon=True).start()


@contextmanager
def _one_thread() -> Iterator[None]:
    """Let processes started here use one BLAS thread and a small XLA pool, which the libraries read as they load.

    XLA otherwise sizes its pool by the number of cores, whatever its flags say. The second thread of the
    pool frees memory: with a single one, a long compiled loop can keep its temporary buffers until it ends.
    Set `PJRT_NPROC=1` for many short calls, which then run faster.
    """
    names = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
    environment: dict[str, str] = dict.fromkeys(names, "1") | {"PJRT_NPROC": os.environ.get("PJRT_NPROC", "2")}
    flags = os.environ.get("XLA_FLAGS", "")
    if "intra_op_parallelism_threads" not in flags:
        environment["XLA_FLAGS"] = f"{flags} --xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1".strip()
    before = {name: os.environ.get(name) for name in environment}
    os.environ.update(environment)
    try:
        yield
    finally:
        for name, value in before.items():
            if value is None:
                del os.environ[name]
            else:
                os.environ[name] = value


def runs(root: str | Path = ROOT) -> Iterator[Run]:
    r"""Yield every recorded :class:`Run` under ``root`` in sorted path order."""
    for config_file in sorted(Path(root).absolute().glob("*/config.json")):
        yield Run(config_file.parent)


def records(
    selection: Iterable[Run] | None = None,
    *,
    root: str | Path = ROOT,
) -> list[dict[str, Any]]:
    r"""Aggregate runs into flat dictionaries with dot-separated keys.

    Each dictionary contains ``"run"`` (the hash id), followed by flattened
    keys from ``config.json`` and ``metrics.json``. For a DataFrame, pass the
    result to ``pandas.DataFrame``.

    Parameters
    ----------
    selection : Iterable[Run] or None, optional
        Explicit runs to aggregate. Defaults to all runs under ``root``.
    root : str or Path, optional
        Root directory scanned when ``selection`` is ``None``.

    Returns
    -------
    list[dict[str, Any]]
        One flat record per run.
    """
    selected = runs(root) if selection is None else selection
    rows: list[dict[str, Any]] = []
    for run in selected:
        row = {"run": run.id} | _flatten(run.raw_config) | _flatten(run.metrics)
        rows.append(row)
    return rows


def stacked(selection: Iterable[Any], *names: str) -> dict[str, np.ndarray]:
    r"""Return the :meth:`Run.results` of several runs, each along a new first axis.

    Parameters
    ----------
    selection : Iterable[Run or Iterable]
        Complete runs, also in nested lists of equal lengths, for which every level adds an axis.
    *names : str
        Settings, metrics and arrays to stack, by default all that the runs have in common.
        An array needs the same shape in all runs.
    """
    rows = [part.results() if isinstance(part, Run) else stacked(part, *names) for part in selection]
    chosen = names or [name for name in rows[0] if all(name in row for row in rows)]
    return {name: np.stack([row[name] for row in rows]) for name in chosen}


__all__ = [
    "ROOT",
    "Run",
    "cache_or_run",
    "data_root",
    "process_map",
    "records",
    "runs",
    "stacked",
    "sweep",
]
