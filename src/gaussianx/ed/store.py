r"""Shared store of exact-diagonalization results, keyed by the physical problem.

A `Problem` (model, lattice, sector, target) is the key of an ordinary `experiment.Run` under
`experiment.data_root("ed")`. `exact(problem)` returns the stored result or solves it with
QuSpin and stores it. The key holds physics only: couplings are coerced to float, $-0$ to $0$,
sequences to tuples, and fields at their default are left out, so a new field with a default
keeps every key (and a default must never change). Solver, time and versions go to metrics.

- `Hubbard`: $H = -t \sum_{\langle ij \rangle \sigma} c^\dagger_{i\sigma} c_{j\sigma}
  + U \sum_i n_{i\downarrow} n_{i\uparrow} - \mu \sum_{i\sigma} n_{i\sigma}$.
- `Heisenberg`: $H = J \sum_{\langle ij \rangle} \mathbf{S}_i \cdot \mathbf{S}_j
  + J_2 \sum_{\langle\langle ij \rangle\rangle} \mathbf{S}_i \cdot \mathbf{S}_j$ with $\mathbf{S} = \boldsymbol{\sigma}/2$.

Sites are row-major, each unordered neighbor pair is one bond, and energies are total energies.
"""

from __future__ import annotations

import copy
import functools
import hashlib
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from math import comb, prod
from pathlib import Path
from time import perf_counter
from typing import Any, Literal

import msgspec
import numpy as np

from ..experiment import Choice, Config, Run, cache_or_run, data_root

Boundary = Literal["periodic", "open"]

# Largest sector diagonalized densely for a full spectrum (about 7 GB for real matrices).
MAX_DENSE = 30_000


def _plain(value: Any) -> Any:
    """Turn -0.0 into 0.0, also inside tuples."""
    if isinstance(value, float):
        return value + 0.0
    if isinstance(value, tuple):
        return tuple(_plain(v) for v in value)
    return value


def _canonicalize(self: msgspec.Struct) -> None:
    """Coerce every field to its annotated type, so `U=4` and `U=4.0` give the same key."""
    for info in msgspec.structs.fields(self):
        value = getattr(self, info.name)
        if isinstance(value, msgspec.Struct):
            continue
        msgspec.structs.force_setattr(self, info.name, _plain(msgspec.convert(value, info.type)))


def _without_defaults(value: Any) -> Any:
    """JSON-ready builtins of a struct tree, with the tag of each variant and no field at its default."""
    if isinstance(value, msgspec.Struct):
        config = value.__struct_config__
        out = {config.tag_field: config.tag} if config.tag is not None else {}
        for info in msgspec.structs.fields(value):
            item = getattr(value, info.name)
            default = info.default_factory() if info.default_factory is not msgspec.NODEFAULT else info.default
            if default is msgspec.NODEFAULT or item != default:
                out[info.encode_name] = _without_defaults(item)
        return out
    if isinstance(value, tuple):
        return [_without_defaults(v) for v in value]
    return value


class _Key(Config):
    """Part of a `Problem` key, with every field coerced to its annotated type."""

    def __post_init__(self) -> None:
        _canonicalize(self)


class Model(Choice):
    """Model and couplings of a `Problem`. Add a model as a new subclass and to `AnyModel`."""

    def __post_init__(self) -> None:
        _canonicalize(self)


class Hubbard(Model):
    """Spin-1/2 Fermi-Hubbard model with nearest-neighbor hopping `t`, repulsion `U` and chemical potential `mu`."""

    U: float
    t: float = 1.0
    mu: float = 0.0


class Heisenberg(Model):
    """Spin-1/2 Heisenberg model; `J2` couples sites `i, i+2` on a chain and diagonals on a square."""

    J: float = 1.0
    J2: float = 0.0


class SpinlessTV(Model):
    """Spinless fermions with nearest-neighbor hopping `t` and nearest-neighbor repulsion `V`."""

    V: float
    t: float = 1.0


AnyModel = Hubbard | Heisenberg | SpinlessTV


class Lattice(_Key):
    """Chain or square lattice with one boundary per axis, from `Lattice.chain` or `Lattice.square`."""

    kind: Literal["chain", "square"]
    shape: tuple[int, ...]
    boundary: tuple[Boundary, ...]

    @classmethod
    def chain(cls, length: int, boundary: Boundary = "periodic") -> Lattice:
        return cls(kind="chain", shape=(length,), boundary=(boundary,))

    @classmethod
    def square(cls, lx: int, ly: int, boundary: Boundary | tuple[Boundary, Boundary] = "periodic") -> Lattice:
        bc = (boundary, boundary) if isinstance(boundary, str) else tuple(boundary)
        return cls(kind="square", shape=(lx, ly), boundary=bc)

    @property
    def n_sites(self) -> int:
        return prod(self.shape)

    @property
    def periodic(self) -> tuple[bool, ...]:
        return tuple(b == "periodic" for b in self.boundary)

    def bonds(self, order: int = 1) -> np.ndarray:
        """Symmetric 0/1 matrix of nearest (`order=1`) or next-nearest (`order=2`) neighbor pairs."""
        steps = {(1, 1): [(1,)], (2, 1): [(2,)], (1, 2): [(1, 0), (0, 1)], (2, 2): [(1, 1), (1, -1)]}
        n, shape = self.n_sites, np.array(self.shape)
        coords = np.stack(np.unravel_index(np.arange(n), self.shape), axis=1)
        wrap = np.array(self.periodic)
        out = np.zeros((n, n))
        for step in steps[order, len(self.shape)]:
            image = coords + np.array(step)
            inside = np.all(wrap | ((image >= 0) & (image < shape)), axis=1)
            i = np.arange(n)[inside]
            j = np.ravel_multi_index(tuple((image[inside] % shape).T), self.shape)
            keep = i != j
            out[i[keep], j[keep]] = out[j[keep], i[keep]] = 1.0
        return out


class Sector(_Key):
    """Fermion numbers `n_dn`, `n_up` (both or neither), spinless fermion number `n`, or total `sz`
    of a spin model; `Sector()` is everything."""

    n_dn: int | None = None
    n_up: int | None = None
    sz: float | None = None
    n: int | None = None


class Target(Choice):
    """What `exact` computes."""

    def __post_init__(self) -> None:
        _canonicalize(self)


class Ground(Target):
    """Ground-state energy, its degeneracy and the lowest energy of every symmetry block solved."""


class Lowest(Target):
    """The `k` lowest levels of the sector."""

    k: int


class Spectrum(Target):
    """Every level of the sector, by dense diagonalization."""


class Thermal(Target):
    """Full spectrum and the canonical energy, free energy and entropy (nats) at each inverse temperature."""

    betas: tuple[float, ...]


AnyTarget = Ground | Lowest | Spectrum | Thermal


class Problem(_Key):
    """Exact-diagonalization problem: the content address of its result in the store."""

    model: AnyModel
    lattice: Lattice
    sector: Sector = Sector()
    target: AnyTarget = Ground()

    def __post_init__(self) -> None:
        s = self.sector
        allowed = {Hubbard: ("n_dn", "n_up"), Heisenberg: ("sz",), SpinlessTV: ("n",)}[type(self.model)]
        if wrong := [k for k in ("n_dn", "n_up", "sz", "n") if k not in allowed and getattr(s, k) is not None]:
            raise ValueError(f"A {type(self.model).__name__} sector is fixed by {allowed}, not {wrong}.")

    @property
    def identity(self) -> dict[str, Any]:
        """Canonical key without the fields at their default."""
        return _without_defaults(self)

    @property
    def slug(self) -> str:
        """Readable prefix of the run directory, for example `hubbard-square4x4-ppbc-n8_8-ground`."""
        bc = "".join("p" if p else "o" for p in self.lattice.periodic) + "bc"
        size = "x".join(map(str, self.lattice.shape))
        s = self.sector
        if s.n_dn is not None:
            sector = f"n{s.n_dn}_{s.n_up}"
        elif s.sz is not None:
            sector = f"sz{s.sz:g}"
        else:
            sector = "all"
        return "-".join((type(self.model).__name__.lower(), f"{self.lattice.kind}{size}", bc, sector, type(self.target).__name__.lower()))

    @property
    def dimension(self) -> int:
        """Dimension of the sector."""
        n, s = self.lattice.n_sites, self.sector
        if isinstance(self.model, Hubbard):
            return 4**n if s.n_dn is None else comb(n, s.n_dn) * comb(n, s.n_up)
        if isinstance(self.model, SpinlessTV):
            return 2**n if s.n is None else comb(n, s.n)
        return 2**n if s.sz is None else comb(n, round(n / 2 + s.sz))


@dataclass(frozen=True)
class ExactResult:
    r"""Stored result of a `Problem`, with total energies in units of $t$ or $J$.

    `energies` holds the computed levels (the ground energy alone for `Ground`). `degeneracy`
    counts states within `1e-9` relative of `energy`, symmetry-equivalent blocks included but
    not a degeneracy inside one block. `blocks` lists each block solved (`name`, `dimension`,
    `multiplicity`, `energy`); a unique-ground plan need not span the sector. `observables`
    holds ground-state values such as the Hubbard `double_occupancy` per site, and `thermal`
    holds `beta`, `energy`, `free_energy`, `entropy` for `Thermal`.
    """

    problem: Problem
    energy: float
    energies: np.ndarray
    degeneracy: int
    dimension: int
    blocks: tuple[dict[str, Any], ...]
    observables: dict[str, float]
    thermal: dict[str, np.ndarray]
    metrics: dict[str, Any] = field(repr=False)
    run: Run = field(repr=False)

    @classmethod
    def from_run(cls, run: Run) -> ExactResult:
        """Read a complete run of the store."""
        metrics = run.metrics
        arrays = run.load_arrays() if run.arrays_path.is_file() else {}
        energy = float(metrics["energy"])
        return cls(
            problem=run.load_config(Problem),
            energy=energy,
            energies=np.asarray(arrays.get("energies", [energy])),
            degeneracy=int(metrics.get("degeneracy", 1)),
            dimension=int(metrics["dimension"]),
            blocks=tuple(metrics.get("blocks", ())),
            observables=dict(metrics.get("observables", {})),
            thermal={k: arrays[k] for k in ("beta", "energy", "free_energy", "entropy") if k in arrays},
            metrics=metrics,
            run=run,
        )


def _hamiltonian(problem: Problem) -> Any:
    """Build the problem's Hamiltonian with the library operators."""
    import jax

    from ..lattice import rectangular_hopping
    from ..operator.hubbard import Hubbard as HubbardOperator
    from ..operator.spin import SpinHamiltonian
    from ..operator.terms import fermion_density_density_word, fermion_quadratic_word

    model, lattice = problem.model, problem.lattice
    with jax.enable_x64():
        if isinstance(model, Hubbard):
            hopping = rectangular_hopping(lattice.shape, model.t, pbc=lattice.periodic)
            return HubbardOperator(hopping - model.mu * jax.numpy.eye(lattice.n_sites), model.U)
        if isinstance(model, SpinlessTV):
            hopping = rectangular_hopping(lattice.shape, model.t, pbc=lattice.periodic)
            return fermion_quadratic_word(hopping) + fermion_density_density_word(model.V * lattice.bonds(1))
        exchange = -(model.J * lattice.bonds(1) + model.J2 * lattice.bonds(2))
        return SpinHamiltonian.xxz_exchange(exchange, exchange, pauli=False)


def _symmetric_lattice(problem: Problem) -> Any:
    """`PeriodicLattice` for a symmetry plan, or `None` when the problem is solved in the full sector."""
    lattice, s = problem.lattice, problem.sector
    usable = (
        isinstance(problem.model, Hubbard)
        and isinstance(problem.target, Ground)
        and s.n_dn is not None
        and all(lattice.periodic)
        and min(lattice.shape) > 2
    )
    if not usable:
        return None
    from ..lattice import PeriodicLattice

    return PeriodicLattice.chain(*lattice.shape) if lattice.kind == "chain" else PeriodicLattice.square(*lattice.shape)


def _degeneracy(levels: np.ndarray, weights: np.ndarray | None = None) -> int:
    """Count the levels within `1e-9` relative of the lowest."""
    weights = np.ones(len(levels), dtype=int) if weights is None else weights
    tied = levels - levels.min() < 1e-9 * max(1.0, abs(float(levels.min())))
    return int(weights[tied].sum())


def _double_occupancy(basis: Any, psi: np.ndarray) -> float:
    """Mean of $\\langle n_{i\\downarrow} n_{i\\uparrow} \\rangle$ over sites in a fermion basis."""
    from .quspin_bridge import basis_occupations

    occ = basis_occupations(basis)
    n = occ.shape[1] // 2
    return float(np.abs(psi) ** 2 @ (occ[:, :n] * occ[:, n:]).mean(axis=1))


@functools.lru_cache(maxsize=1)
def _backend(n_sites: int, n_dn: int, n_up: int, sectors: tuple) -> Any:
    """The backend of the last geometry solved, so that a scan of the couplings reuses its matrices.

    QuSpin's matrices depend only on the lattice, the counts and the sectors; building them takes
    nearly all of a large solve (about 900 s of 950 s per block of the half-filled 4 x 4 square).
    One backend is kept, holding the matrices of its sectors until a different geometry is solved.
    """
    from .quspin_bridge import QuSpinEDBackend

    return QuSpinEDBackend(n_sites, n_dn, n_up, sectors=sectors)


def _solve_blocks(problem: Problem, lattice: Any) -> tuple[dict, dict]:
    """Ground state of a Hubbard problem over the symmetry blocks of `plan`."""
    import jax

    from ..vqs.matter_backend import EffectiveHubbardHamiltonian
    from .symmetry import plan

    model, s = problem.model, problem.sector
    counts = (s.n_dn, s.n_up)
    with jax.enable_x64():
        H = EffectiveHubbardHamiltonian.from_hopping(lattice.hopping_matrix(t=model.t), U=model.U)
        H = copy.replace(H, const_shift=jax.numpy.asarray(-model.mu * sum(counts)))
        try:
            sectors, kind = plan(H, lattice=lattice, n_particles=counts, unique_ground=True), "unique_ground"
        except ValueError:
            sectors, kind = plan(H, lattice=lattice, n_particles=counts), "complete"
        backend = _backend(lattice.n_sites, *counts, tuple(sectors))
        state, moments = backend.solve_ground(H, tol=1e-10)
    blocks = [
        {"name": e.sector.name, "dimension": e.dimension, "multiplicity": e.sector.multiplicity, "energy": e.energy}
        for e in state.energies
    ]
    levels = np.array([b["energy"] for b in blocks])
    metrics = {
        "energy": float(levels.min()),
        "degeneracy": _degeneracy(levels, np.array([b["multiplicity"] for b in blocks])),
        "blocks": blocks,
        "ground_block": state.sector.name,
        "observables": {"double_occupancy": float(np.mean(np.diag(np.asarray(moments.nn_du))))},
        "solver": "QuSpinEDBackend",
        "plan": kind,
    }
    return metrics, {}


def _solve_full(problem: Problem) -> tuple[dict, dict]:
    """Solve in the whole sector at fixed particle numbers or $S^z$, without spatial symmetries."""
    from .quspin_bridge import quspin_ground_state, to_quspin_hamiltonian

    s, target, n = problem.sector, problem.target, problem.lattice.n_sites
    if isinstance(problem.model, Hubbard):
        kwargs: dict[str, Any] = {"n_particles": None if s.n_dn is None else (s.n_dn, s.n_up)}
    elif isinstance(problem.model, SpinlessTV):
        kwargs = {"spinful": False, "n_particles": s.n}
    else:
        kwargs = {"Nup": None if s.sz is None else round(n / 2 + s.sz)}
    H = to_quspin_hamiltonian(_hamiltonian(problem), **kwargs)
    dim = int(H.Ns)
    metrics: dict[str, Any] = {}
    if isinstance(target, Spectrum | Thermal):
        if dim > MAX_DENSE:
            raise ValueError(f"A full spectrum of {dim} states exceeds MAX_DENSE={MAX_DENSE}.")
        levels = np.asarray(H.eigvalsh(), dtype=float)
        metrics["solver"] = "QuSpin dense eigh"
    else:
        # A few levels beyond the requested ones resolve the degeneracy of the ground state.
        k = min(dim, target.k if isinstance(target, Lowest) else 6)
        levels, vecs = quspin_ground_state(H, k=k, tol=1e-10)
        levels, vecs = np.atleast_1d(levels).astype(float), np.reshape(vecs, (dim, -1))
        metrics["solver"] = "QuSpin dense eigh" if dim <= max(64, k + 1) else "QuSpin ARPACK eigsh"
        if isinstance(problem.model, Hubbard):
            metrics["observables"] = {"double_occupancy": _double_occupancy(H.basis, vecs[:, 0])}
    metrics |= {
        "energy": float(levels[0]),
        "degeneracy": _degeneracy(levels),
        "blocks": [{"name": "full sector", "dimension": dim, "multiplicity": 1, "energy": float(levels[0])}],
    }
    arrays: dict[str, np.ndarray] = {}
    if not isinstance(target, Ground):
        arrays["energies"] = levels
    if isinstance(target, Thermal):
        from scipy.special import logsumexp

        beta = np.asarray(target.betas)
        shifted = levels - levels[0]
        log_z = logsumexp(-beta[:, None] * shifted, axis=1)
        weights = np.exp(-beta[:, None] * shifted - log_z[:, None])
        energy = weights @ levels
        free = levels[0] - log_z / beta
        arrays |= {"beta": beta, "energy": energy, "free_energy": free, "entropy": beta * (energy - free)}
    return metrics, arrays


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def solve_problem(problem: Problem, run: Run | None = None) -> tuple[dict[str, Any], dict[str, np.ndarray] | None]:
    r"""Solve `problem` with QuSpin and return `(metrics, arrays)`, as `sweep(problems, solve_problem, root=...)` expects.

    A Hubbard ground state at fixed $(N_\downarrow, N_\uparrow)$ on a periodic lattice with every
    length above two is solved over the blocks of `plan(..., unique_ground=True)` with
    `QuSpinEDBackend`, or over the complete plan when the unique-singlet criterion fails.
    Everything else is solved in the whole sector: ARPACK (dense below 65 states) for `Ground`
    and `Lowest`, dense `eigh` for `Spectrum` and `Thermal`. `run` is unused.
    """
    from importlib.metadata import version

    start = perf_counter()
    lattice = _symmetric_lattice(problem)
    metrics, arrays = _solve_blocks(problem, lattice) if lattice is not None else _solve_full(problem)
    metrics |= {
        "dimension": problem.dimension,
        "wall_s": perf_counter() - start,
        "quspin": version("quspin"),
        "date": _now(),
    }
    return metrics, arrays or None


def exact(problem: Problem, *, root: str | Path | None = None, force: bool = False) -> ExactResult:
    """Return the stored result of `problem`, solving and storing it first if it is missing.

    `root` defaults to `experiment.data_root("ed")`, that is `$GAUSSIANX_DATA/ed`. With
    `force`, solve again and replace the stored result, imported or not.
    """
    root = data_root("ed") if root is None else Path(root)

    def compute(run: Run) -> tuple[dict[str, Any], dict[str, np.ndarray] | None]:
        run.arrays_path.unlink(missing_ok=True)  # no arrays of an earlier result survive
        return solve_problem(problem, run)

    return ExactResult.from_run(cache_or_run(problem, compute, root=root, force=force))


def import_result(
    problem: Problem,
    path: str | Path,
    parse: Callable[[bytes], tuple[Mapping[str, Any], Mapping[str, Any] | None]],
    *,
    source: str,
    root: str | Path | None = None,
    force: bool = False,
) -> ExactResult:
    """Store a result computed elsewhere as the run of `problem`.

    `parse` turns the bytes of the file into `(metrics, arrays)` in the layout `exact` stores,
    with at least `energy` and `dimension`. The run records `source`, the file name and the
    file's `sha256`, never a directory, so stored provenance names no machine. A stored result of the same problem is kept unless `force` is set.
    """
    root = data_root("ed") if root is None else Path(root)
    path = Path(path).absolute()

    def compute(run: Run) -> tuple[dict[str, Any], Mapping[str, Any] | None]:
        run.arrays_path.unlink(missing_ok=True)
        raw = path.read_bytes()
        metrics, arrays = parse(raw)
        return {
            **metrics,
            "source": source,
            "file": path.name,
            "sha256": hashlib.sha256(raw).hexdigest(),
            "imported": _now(),
        }, arrays

    return ExactResult.from_run(cache_or_run(problem, compute, root=root, force=force))


__all__ = [
    "AnyModel",
    "AnyTarget",
    "ExactResult",
    "Ground",
    "Heisenberg",
    "Hubbard",
    "Lattice",
    "Lowest",
    "Model",
    "Problem",
    "Sector",
    "Spectrum",
    "Target",
    "Thermal",
    "exact",
    "import_result",
    "solve_problem",
]
