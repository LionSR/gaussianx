r"""Shared store of exact-diagonalization results, keyed by the physical problem.

A `Problem` names the model and its couplings, the lattice, the Hilbert-space sector and what
to compute. Its canonical JSON encoding is the key of an ordinary `gaussianx.experiment.Run`
under `experiment.data_root("ed")`, that is `$GAUSSIANX_DATA/ed/` or `runs/ed/` when the
variable is unset. `exact` returns the stored result when the run exists and otherwise solves
the problem with QuSpin and stores it:

```python
from gaussianx.ed import Hubbard, Lattice, Problem, Sector, exact

problem = Problem(
    model=Hubbard(U=4.0),
    lattice=Lattice.square(4, 4),
    sector=Sector(n_dn=8, n_up=8),
)
result = exact(problem)  # E0 = -13.62185 t on the half-filled periodic 4 x 4 square
```

The key holds physics only. Integer couplings are stored as floats, $-0$ as $0$, sequences as
tuples, and fields at their default value are left out of the encoding, so a field added later
with a default keeps every existing key. For the same reason a default must never change. Solver, tolerances, library versions, wall time, peak
memory and provenance go to `metrics.json` of the run. Arrays (spectra, thermal curves,
eigenvectors) go through `Run.save_arrays`.

Conventions:

- `Hubbard`: $H = -t \sum_{\langle ij \rangle \sigma} c^\dagger_{i\sigma} c_{j\sigma}
  + U \sum_i n_{i\downarrow} n_{i\uparrow} - \mu \sum_{i\sigma} n_{i\sigma}$.
- `Heisenberg`: $H = J \sum_{\langle ij \rangle} \mathbf{S}_i \cdot \mathbf{S}_j
  + J_2 \sum_{\langle\langle ij \rangle\rangle} \mathbf{S}_i \cdot \mathbf{S}_j$ with spin-1/2
  operators $\mathbf{S} = \boldsymbol{\sigma}/2$; next-nearest neighbors are $i, i+2$ on a
  chain and the two diagonals on a square.
- `Lattice` sites are numbered row-major, $x L_y + y$. Every unordered pair of neighbors is
  one bond, so a periodic axis of length two has a single bond. On short periodic axes a
  next-nearest-neighbor pair can coincide with a nearest-neighbor pair (a ring of three)
  and then carries both $J$ and $J_2$.
- Energies are total energies in units of $t$ or $J$.

Run many problems, or one shard of them per Slurm array task, with
`experiment.sweep(problems, solve_problem, root=experiment.data_root("ed"))`. Store a result
computed elsewhere with `import_result`, which records the source, the original path and the
SHA-256 of the file instead of solving.
"""

from __future__ import annotations

import hashlib
import platform
import subprocess
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from functools import cache
from math import comb, prod
from pathlib import Path
from time import perf_counter
from typing import Any, Literal, NamedTuple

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
    r"""Spin-1/2 Fermi-Hubbard model with nearest-neighbor hopping `t`, repulsion `U` and chemical potential `mu`."""

    U: float
    t: float = 1.0
    mu: float = 0.0


class Heisenberg(Model):
    r"""Spin-1/2 Heisenberg model with nearest-neighbor exchange `J` and next-nearest-neighbor exchange `J2`."""

    J: float = 1.0
    J2: float = 0.0


AnyModel = Hubbard | Heisenberg


class Lattice(_Key):
    r"""Chain or square lattice with one boundary condition per axis.

    Use `Lattice.chain(L)` or `Lattice.square(Lx, Ly)`; `boundary="open"` or a tuple such as
    `("open", "periodic")` for a cylinder open along the first axis.
    """

    kind: Literal["chain", "square"]
    shape: tuple[int, ...]
    boundary: tuple[Boundary, ...]

    def __post_init__(self) -> None:
        _canonicalize(self)
        rank = {"chain": 1, "square": 2}[self.kind]
        if len(self.shape) != rank or len(self.boundary) != rank:
            raise ValueError(f"A {self.kind} needs {rank} lengths and boundaries, got {self.shape}, {self.boundary}.")
        if min(self.shape) < 1:
            raise ValueError(f"Lattice lengths must be positive, got {self.shape}.")

    @classmethod
    def chain(cls, length: int, boundary: Boundary = "periodic") -> Lattice:
        """Chain of `length` sites."""
        return cls(kind="chain", shape=(length,), boundary=(boundary,))

    @classmethod
    def square(cls, lx: int, ly: int, boundary: Boundary | tuple[Boundary, Boundary] = "periodic") -> Lattice:
        """Square lattice of `lx * ly` sites, numbered `x * ly + y`."""
        bc = (boundary, boundary) if isinstance(boundary, str) else tuple(boundary)
        return cls(kind="square", shape=(lx, ly), boundary=bc)

    @property
    def n_sites(self) -> int:
        """Number of sites."""
        return prod(self.shape)

    @property
    def periodic(self) -> tuple[bool, ...]:
        """Whether each axis is periodic."""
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
    r"""Hilbert-space sector; `Sector()` is the whole space.

    Attributes
    ----------
    n_dn, n_up : int or None
        Fermion numbers $N_\downarrow$, $N_\uparrow$ (both or neither).
    sz : float or None
        Total $S^z$ of a spin model, a multiple of 1/2.
    momentum : tuple[int, ...] or None
        Lattice momentum in units of $2\pi/L$ per axis. Reserved; `exact` does not resolve it yet.
    irrep : str or None
        Point-group irrep label. Reserved; `exact` does not resolve it yet.
    """

    n_dn: int | None = None
    n_up: int | None = None
    sz: float | None = None
    momentum: tuple[int, ...] | None = None
    irrep: str | None = None

    def __post_init__(self) -> None:
        _canonicalize(self)
        if (self.n_dn is None) != (self.n_up is None):
            raise ValueError("Give both n_dn and n_up, or neither.")
        if self.sz is not None and (2 * self.sz) % 1:
            raise ValueError(f"sz must be a multiple of 1/2, got {self.sz}.")


class Target(Choice):
    """What `exact` computes."""

    def __post_init__(self) -> None:
        _canonicalize(self)


class Ground(Target):
    """Ground-state energy, its degeneracy in the sector and the energy of every symmetry block solved."""


class Lowest(Target):
    """The `k` lowest levels of the sector."""

    k: int

    def __post_init__(self) -> None:
        _canonicalize(self)
        if self.k < 1:
            raise ValueError(f"k must be positive, got {self.k}.")


class Spectrum(Target):
    """Every level of the sector, by dense diagonalization."""


class Thermal(Target):
    r"""Full spectrum and the canonical energy, free energy and entropy (nats) at each inverse temperature."""

    betas: tuple[float, ...]

    def __post_init__(self) -> None:
        _canonicalize(self)
        if not self.betas or min(self.betas) <= 0:
            raise ValueError("Thermal needs at least one positive inverse temperature.")


AnyTarget = Ground | Lowest | Spectrum | Thermal


class Problem(_Key):
    """Exact-diagonalization problem: the content address of its result in the store."""

    model: AnyModel
    lattice: Lattice
    sector: Sector = Sector()
    target: AnyTarget = Ground()

    def __post_init__(self) -> None:
        n, s = self.lattice.n_sites, self.sector
        if isinstance(self.model, Hubbard):
            if s.sz is not None:
                raise ValueError("A Hubbard sector is fixed by n_dn and n_up, not sz.")
            if s.n_dn is not None and not (0 <= s.n_dn <= n and 0 <= s.n_up <= n):
                raise ValueError(f"Invalid fermion numbers ({s.n_dn}, {s.n_up}) for {n} sites.")
        elif s.n_dn is not None:
            raise ValueError("A spin sector is fixed by sz, not by fermion numbers.")
        elif s.sz is not None and not (abs(s.sz) <= n / 2 and (n / 2 + s.sz) % 1 == 0):
            raise ValueError(f"sz={s.sz} is not reachable with {n} spins 1/2.")

    @property
    def identity(self) -> dict[str, Any]:
        """Canonical key: fields at their default are left out, so adding a field with a default keeps old keys."""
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
        return 2**n if s.sz is None else comb(n, round(n / 2 + s.sz))


def _arrays(run: Run) -> dict[str, np.ndarray]:
    """Arrays of a run, or none when it stored none."""
    return run.load_arrays() if run.arrays_path.is_file() else {}


class Block(NamedTuple):
    """Lowest energy of one symmetry block, with its dimension and the number of equivalent blocks."""

    name: str
    dimension: int
    multiplicity: int
    energy: float


@dataclass(frozen=True)
class ExactResult:
    r"""Stored result of a `Problem`.

    Attributes
    ----------
    problem : Problem
        The key.
    energy : float
        Ground-state energy of the sector (total, in units of $t$ or $J$).
    energies : numpy.ndarray
        Levels in increasing order: the ground energy alone for `Ground`, otherwise the levels computed.
    degeneracy : int
        Number of states within `1e-9` relative of `energy` in the sector, symmetry-equivalent
        blocks included. A degeneracy inside one symmetry block is missed for `Ground` on a
        symmetry plan; `degeneracy_lower_bound` is true when every computed level is degenerate.
    dimension : int
        Dimension of the sector.
    blocks : tuple[Block, ...]
        Every symmetry block solved, or the whole sector as one block. A plan with
        `unique_ground=True` keeps only the blocks that can hold a unique ground state, so
        its blocks need not span the sector.
    observables : dict[str, float]
        Ground-state expectation values, such as `double_occupancy` per site for `Hubbard`,
        when a ground vector was computed (`Ground`, `Lowest`, or `vectors=True`); empty for
        an import that recorded none.
    thermal : dict[str, numpy.ndarray]
        `beta`, `energy`, `free_energy`, `entropy` for `Thermal`, otherwise empty.
    metrics : dict
        Everything in `metrics.json`, provenance included.
    run : Run
        The run directory.
    """

    problem: Problem
    energy: float
    energies: np.ndarray
    degeneracy: int
    dimension: int
    blocks: tuple[Block, ...]
    observables: dict[str, float]
    thermal: dict[str, np.ndarray]
    metrics: dict[str, Any] = field(repr=False)
    run: Run = field(repr=False)

    @property
    def degeneracy_lower_bound(self) -> bool:
        """Whether every computed level is degenerate with the ground state, so `degeneracy` may be larger."""
        return bool(self.metrics.get("degeneracy_lower_bound", False))

    @classmethod
    def from_run(cls, run: Run) -> ExactResult:
        """Read a complete run of the store."""
        if not run.complete:
            raise FileNotFoundError(f"{run.path} holds no complete result.")
        metrics = run.metrics
        arrays = _arrays(run)
        energy = float(metrics["energy"])
        thermal = {k: arrays[k] for k in ("beta", "thermal_energy", "free_energy", "entropy") if k in arrays}
        if "thermal_energy" in thermal:
            thermal["energy"] = thermal.pop("thermal_energy")
        return cls(
            problem=run.load_config(Problem),
            energy=energy,
            energies=np.asarray(arrays.get("energies", [energy])),
            degeneracy=int(metrics.get("degeneracy", 1)),
            dimension=int(metrics["dimension"]),
            blocks=tuple(Block(**b) for b in metrics.get("blocks", ())),
            observables=dict(metrics.get("observables", {})),
            thermal=thermal,
            metrics=metrics,
            run=run,
        )

    def vectors(self) -> tuple[np.ndarray, np.ndarray]:
        """Return the stored eigenvectors `(D, k)` and the QuSpin integer states `(D,)` of their basis."""
        arrays = _arrays(self.run)
        if "vectors" not in arrays:
            raise LookupError(f"No eigenvectors stored for {self.run.path.name}; call exact(..., vectors=True).")
        return arrays["vectors"], arrays["basis_states"]


def _hamiltonian(problem: Problem) -> Any:
    """Build the problem's Hamiltonian with the library operators."""
    import jax

    from ..lattice import rectangular_hopping
    from ..operator.hubbard import Hubbard as HubbardOperator
    from ..operator.spin import SpinHamiltonian

    model, lattice = problem.model, problem.lattice
    with jax.enable_x64():
        if isinstance(model, Hubbard):
            hopping = rectangular_hopping(lattice.shape, model.t, pbc=lattice.periodic)
            return HubbardOperator(hopping - model.mu * jax.numpy.eye(lattice.n_sites), model.U)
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


def _degeneracy(levels: np.ndarray, weights: np.ndarray | None = None) -> tuple[int, bool]:
    """Count the levels within `1e-9` relative of the lowest; flag when all of them are."""
    weights = np.ones(len(levels), dtype=int) if weights is None else weights
    tied = levels - levels.min() < 1e-9 * max(1.0, abs(float(levels.min())))
    return int(weights[tied].sum()), bool(tied.all())


def _double_occupancy(basis: Any, psi: np.ndarray) -> float:
    """Mean of $\\langle n_{i\\downarrow} n_{i\\uparrow} \\rangle$ over sites in a fermion basis."""
    from .quspin_bridge import basis_occupations

    occ = basis_occupations(basis)
    n = occ.shape[1] // 2
    return float(np.abs(psi) ** 2 @ (occ[:, :n] * occ[:, n:]).mean(axis=1))


def _solve_blocks(problem: Problem, lattice: Any, *, tol: float, config: Any, vectors: bool) -> tuple[dict, dict]:
    """Ground state of a Hubbard problem over the symmetry blocks of `plan`."""
    import copy

    import jax

    from ..vqs.matter_backend import EffectiveHubbardHamiltonian
    from .quspin_bridge import QuSpinEDBackend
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
        backend = QuSpinEDBackend(lattice.n_sites, *counts, sectors=sectors, config=config)
        state, moments = backend.solve_ground(H, tol=tol)
    blocks = [
        Block(e.sector.name, e.dimension, e.sector.multiplicity, e.energy)._asdict() for e in state.energies
    ]
    levels = np.array([b["energy"] for b in blocks])
    degeneracy, _ = _degeneracy(levels, np.array([b["multiplicity"] for b in blocks]))
    metrics = {
        "energy": min(levels),
        "degeneracy": degeneracy,
        "blocks": blocks,
        "ground_block": state.sector.name,
        "observables": {"double_occupancy": float(np.mean(np.diag(np.asarray(moments.nn_du))))},
        "solver": f"QuSpinEDBackend over plan(unique_ground={kind == 'unique_ground'})",
        "plan": kind,
    }
    arrays = {}
    if vectors:
        full, psi = backend._lift(state)
        arrays = {"vectors": np.asarray(psi)[:, None], "basis_states": np.asarray(full.basis.states)}
    return metrics, arrays


def _solve_full(problem: Problem, *, tol: float, vectors: bool) -> tuple[dict, dict]:
    """Solve in the whole sector at fixed particle numbers or $S^z$, without spatial symmetries."""
    from .quspin_bridge import quspin_ground_state, to_quspin_hamiltonian

    s, target, n = problem.sector, problem.target, problem.lattice.n_sites
    kwargs: dict[str, Any] = (
        {"n_particles": None if s.n_dn is None else (s.n_dn, s.n_up)}
        if isinstance(problem.model, Hubbard)
        else {"Nup": None if s.sz is None else round(n / 2 + s.sz)}
    )
    H = to_quspin_hamiltonian(_hamiltonian(problem), **kwargs)
    dim = int(H.Ns)
    if isinstance(target, Spectrum | Thermal):
        if dim > MAX_DENSE:
            raise ValueError(f"A full spectrum of {dim} states exceeds MAX_DENSE={MAX_DENSE}.")
        levels, vecs = H.eigh() if vectors else (H.eigvalsh(), None)
        solver = "QuSpin dense eigh"
    else:
        # A few levels beyond the requested ones resolve the degeneracy of the ground state.
        k = min(dim, target.k if isinstance(target, Lowest) else 6)
        levels, vecs = quspin_ground_state(H, k=k, tol=tol)
        levels, vecs = np.atleast_1d(levels), np.reshape(vecs, (dim, -1))
        solver = "QuSpin dense eigh" if dim <= max(64, k + 1) else "QuSpin ARPACK eigsh"
    levels = np.asarray(levels, dtype=float)
    degeneracy, bound = _degeneracy(levels)
    metrics: dict[str, Any] = {
        "energy": float(levels[0]),
        "degeneracy": degeneracy,
        "degeneracy_lower_bound": bound and len(levels) < dim,
        "blocks": [Block("full sector", dim, 1, float(levels[0]))._asdict()],
        "solver": solver,
    }
    if isinstance(problem.model, Hubbard) and vecs is not None:
        metrics["observables"] = {"double_occupancy": _double_occupancy(H.basis, vecs[:, 0])}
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
        arrays |= {"beta": beta, "thermal_energy": energy, "free_energy": free, "entropy": beta * (energy - free)}
    if vectors:
        keep = vecs[:, :degeneracy] if isinstance(target, Ground) else vecs
        arrays |= {"vectors": np.asarray(keep), "basis_states": np.asarray(H.basis.states)}
    return metrics, arrays


def _provenance() -> dict[str, Any]:
    """Library versions, source revision, host and time; none of it enters the key."""
    return {
        **_software(),
        "host": platform.node(),
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
    }


@cache
def _software() -> dict[str, Any]:
    """Library versions and source revision, constant within a process."""
    from importlib.metadata import PackageNotFoundError, version

    libraries = {}
    for name in ("gaussianx", "quspin", "netket", "numpy", "scipy"):
        try:
            libraries[name] = version(name)
        except PackageNotFoundError:
            pass
    # A revision only for a source checkout of gaussianx, not for a repository it is installed in.
    source = Path(__file__).resolve().parents[3]
    rev = None
    if (source / ".git").exists() and (source / "src" / "gaussianx").is_dir():
        try:
            rev = subprocess.run(
                ["git", "describe", "--always", "--dirty", "--abbrev=12"],
                cwd=source,
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            pass
    return {"libraries": libraries, "rev": rev}


def _peak_rss_bytes() -> int:
    """Peak resident memory of this process so far (`ru_maxrss` is in bytes on macOS, KiB on Linux)."""
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def solve_problem(
    problem: Problem,
    run: Run | None = None,
    *,
    vectors: bool = False,
    tol: float = 1e-10,
    config: Any = None,
) -> tuple[dict[str, Any], dict[str, np.ndarray] | None]:
    r"""Solve `problem` with QuSpin and return `(metrics, arrays)` for `cache_or_run` or `sweep`.

    A Hubbard ground state at fixed $(N_\downarrow, N_\uparrow)$ on a periodic lattice with
    every length above two is solved over the blocks of `plan(..., unique_ground=True)` with
    `QuSpinEDBackend`, or over the complete plan when the unique-singlet criterion fails.
    Everything else is solved in the whole sector: ARPACK (dense below 65 states) for
    `Ground` and `Lowest`, dense `eigh` for `Spectrum` and `Thermal`.

    Parameters
    ----------
    problem : Problem
        The problem.
    run : Run or None
        Unused; present so that `sweep(problems, solve_problem, root=...)` works.
    vectors : bool
        Also return the eigenvectors and the QuSpin states of their basis.
    tol : float
        ARPACK tolerance, recorded in the metrics.
    config : QuSpinEDConfig or None
        Settings of `QuSpinEDBackend` for a symmetry plan.
    """
    del run
    if problem.sector.momentum is not None or problem.sector.irrep is not None:
        raise NotImplementedError("exact does not resolve momentum or irrep sectors yet; omit them.")
    start = perf_counter()
    lattice = _symmetric_lattice(problem)
    if lattice is not None:
        metrics, arrays = _solve_blocks(problem, lattice, tol=tol, config=config, vectors=vectors)
    else:
        metrics, arrays = _solve_full(problem, tol=tol, vectors=vectors)
    metrics |= {
        "energy_per_site": metrics["energy"] / problem.lattice.n_sites,
        "dimension": problem.dimension,
        "source": "gaussianx.ed.exact",
        "tol": tol,
        "vectors": vectors,
        "wall_s": perf_counter() - start,
        "peak_rss_bytes": _peak_rss_bytes(),
        **_provenance(),
    }
    return metrics, arrays or None


def exact(
    problem: Problem,
    *,
    root: str | Path | None = None,
    vectors: bool = False,
    force: bool = False,
    tol: float = 1e-10,
    config: Any = None,
) -> ExactResult:
    r"""Return the stored result of `problem`, solving and storing it first if it is missing.

    Parameters
    ----------
    problem : Problem
        Model, lattice, sector and target.
    root : str or Path or None
        Store directory; defaults to `experiment.data_root("ed")`.
    vectors : bool
        Store eigenvectors as well. A computed result without them is solved again; an
        imported one raises `ValueError` unless `force` is set.
    force : bool
        Solve again even if the result is stored, replacing an imported result.
    tol, config
        Passed to `solve_problem`; they do not enter the key, so a stored result is returned
        whatever settings it was solved with (they are in `metrics`).

    Returns
    -------
    ExactResult
        The result read back from the run directory.
    """
    root = data_root("ed") if root is None else Path(root)
    run = Run.of(problem, root)
    stored = run.metrics if run.complete else {}
    redo = force or (vectors and bool(stored) and not stored.get("vectors"))
    if redo and not force and stored.get("source") != "gaussianx.ed.exact":
        raise ValueError(
            f"{run.path.name} holds an imported result without eigenvectors; pass force=True to replace it by a solve."
        )

    def compute(run: Run) -> tuple[dict[str, Any], dict[str, np.ndarray] | None]:
        run.arrays_path.unlink(missing_ok=True)  # no arrays of an earlier solve survive
        return solve_problem(problem, run, vectors=vectors, tol=tol, config=config)

    cache_or_run(problem, compute, root=root, force=redo)
    return ExactResult.from_run(run)


def import_result(
    problem: Problem,
    path: str | Path,
    parse: Callable[[bytes], tuple[Mapping[str, Any], Mapping[str, Any] | None]],
    *,
    source: str,
    root: str | Path | None = None,
    force: bool = False,
) -> ExactResult:
    r"""Store a result computed elsewhere as the run of `problem`.

    `parse` turns the bytes of the file into `(metrics, arrays)` with at least `energy` and
    `dimension` in the metrics, and optionally `degeneracy`, `blocks` (mappings with `name`,
    `dimension`, `multiplicity`, `energy`), `observables` and the arrays that `exact` stores.
    The run records `source`, the absolute `path` and the file's `sha256`. A stored result of
    the same problem, computed or imported, is kept unless `force` is set.
    """
    root = data_root("ed") if root is None else Path(root)
    path = Path(path).absolute()

    def compute(run: Run) -> tuple[dict[str, Any], Mapping[str, Any] | None]:
        run.arrays_path.unlink(missing_ok=True)  # no arrays of an earlier result survive
        raw = path.read_bytes()
        metrics, arrays = parse(raw)
        missing = {"energy", "dimension"} - set(metrics)
        if missing:
            raise ValueError(f"parse returned no {sorted(missing)} for {path}.")
        if int(metrics["dimension"]) != problem.dimension:
            raise ValueError(f"{path} has dimension {metrics['dimension']}, the problem {problem.dimension}.")
        return {
            **metrics,
            "source": source,
            "path": str(path),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "imported": datetime.now(UTC).isoformat(timespec="seconds"),
        }, arrays

    run = cache_or_run(problem, compute, root=root, force=force)
    return ExactResult.from_run(run)


__all__ = [
    "AnyModel",
    "AnyTarget",
    "Block",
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
