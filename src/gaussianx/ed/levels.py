r"""Exact levels and ground states of the problems in the reference library.

`exact(problem)` returns the stored result of a `reference.Problem`, or diagonalizes and stores
it. The sector is split into the blocks of a commuting group of lattice symmetries and of the
global spin flip. Blocks that complex conjugation or inversion maps onto each other are solved once.
"""

from __future__ import annotations

import copy
import functools
import warnings
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter
from typing import Any

import jax
import numpy as np

from ..experiment import replace
from ..lattice import PeriodicLattice
from ..reference import Heisenberg, Hubbard, Ising, Problem, Result, Sector, SpinlessTV, lookup, merge_levels, save
from ..vqs.matter_backend import EffectiveHubbardHamiltonian
from .quspin_bridge import (
    QuSpinEDBackend,
    QuSpinOperatorSpec,
    basis_occupations,
    build_quspin_basis,
    operator_sum_to_quspin_spec,
    quspin_ground_state,
    to_quspin_hamiltonian,
)
from .sectors import _generators, _powers
from .symmetry import plan

# The integer workspace of LAPACK's `heevd` overflows above 32766 states.
MAX_DENSE = 30_000
# For a ground state, blocks of more states use ARPACK.
DENSE_GROUND = 2_000
# States this close to the lowest, relative to its energy, are candidates for the same level.
NEAR = 1e-8


def _ground_level(levels: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The lowest of `levels`, with its multiplicity and averages."""
    return {k: v[:1] for k, v in merge_levels(levels).items()}


def _lowest_states(matrix: Any) -> tuple[np.ndarray, np.ndarray]:
    """The states of the lowest level of a sparse matrix and one above it, found one after another."""
    energy: list[float] = []
    vectors = np.empty((matrix.shape[0], 0))
    while len(energy) < 2 or energy[-1] - energy[0] < NEAR * max(1.0, abs(energy[0])):
        lowest, psi = quspin_ground_state(matrix, tol=1e-12, below=vectors)
        energy.append(float(lowest))
        vectors = np.column_stack([vectors, psi])
    return np.array(energy), vectors


def _site_maps(problem: Problem) -> list[np.ndarray]:
    """Lattice symmetries of the Hamiltonian. A chiral term keeps those that preserve the orientation."""
    maps = problem.lattice.symmetries()
    if not getattr(problem.model, "Jc", 0.0):
        return maps
    triangles = problem.lattice.triangles()

    def cycles(t):  # each triple from its smallest site on, in the same orientation
        return {tuple(np.roll(row, -row.argmin())) for row in t}

    return [p for p in maps if cycles(p[triangles]) == cycles(triangles)]


def _commuting_generators(maps: list[np.ndarray]) -> list[tuple[np.ndarray, int]]:
    """Independent generators, with their orders, of a commuting group built from `maps` in the given order."""
    group = np.arange(len(maps[0]))[None]
    for p in maps:
        if np.array_equal(p[group], group[:, p]) and not np.any(np.all(group == p, axis=1)):
            group = np.unique(_powers(p)[:, group].reshape(-1, len(p)), axis=0)
    return [(group[a], order) for a, order in _generators(group, len(group))]


def _blocks(problem: Problem, sector: Sector) -> Iterator[tuple[dict[str, tuple[np.ndarray, int]], int, bool]]:
    """QuSpin blocks that span the sector, the number of equal blocks each stands for, and whether it is real."""
    model, maps = problem.model, _site_maps(problem)
    generators = _commuting_generators(maps)
    # Complex conjugation relates q and -q for a real Hamiltonian. A chiral one needs a map that
    # inverts the whole group, as inversion does with the translations but not with a rotation.
    real = not getattr(model, "Jc", 0.0)
    paired = real or any(all(np.array_equal(p[g], np.argsort(g)[p]) for g, _ in generators) for p in maps)
    flips = (
        isinstance(model, Hubbard) and sector.n_dn == sector.n_up
        or isinstance(model, Heisenberg) and sector.sz == 0
        or isinstance(model, Ising) and model.hz == 0
    )
    if flips:
        generators.append((-np.arange(1, problem.lattice.n_sites + 1), 2))
    for q in product(*(range(order) for _, order in generators)):
        conjugate = tuple(-k % order for k, (_, order) in zip(q, generators, strict=True))
        if q <= conjugate or not paired:
            blocks = {f"g{i}": (p, k) for i, ((p, _), k) in enumerate(zip(generators, q, strict=True))}
            yield blocks, 1 + (paired and q != conjugate), real and q == conjugate


def _observables(problem: Problem, spec: QuSpinOperatorSpec, basis: Any, vectors: np.ndarray) -> dict[str, np.ndarray]:
    """Expectation values in every column of `vectors`, those of two sites averaged over each class of pairs."""
    model, n = problem.model, problem.lattice.n_sites
    classes = problem.lattice.pair_classes()
    pairs = [np.argwhere(classes == c) for c in range(classes.max() + 1)]
    density = np.abs(vectors) ** 2
    occupation = basis_occupations(basis).astype(float)
    # Rows that hold about a million numbers: products with them stay in the cache and run in threads.
    step = 1 + 2**20 // vectors.shape[1]

    def diagonal(values: np.ndarray) -> np.ndarray:
        """Averages of a product of two site-diagonal operators with these eigenvalues."""
        return density.T @ np.stack([(values[:, p[:, 0]] * values[:, p[:, 1]]).mean(axis=1) for p in pairs], axis=1)

    def average(static: list[list[Any]]) -> np.ndarray:
        matrix = to_quspin_hamiltonian(copy.replace(spec, static=static), basis=basis, dtype=vectors.dtype).tocsr()

        def of_rows(start: int) -> np.ndarray:
            rows = slice(start, start + step)
            return np.einsum("sl,sl->l", vectors[rows].conj(), matrix[rows] @ vectors).real

        with ThreadPoolExecutor() as pool:
            return sum(pool.map(of_rows, range(0, len(vectors), step)))

    def off_diagonal(*strings: str, on_site: np.ndarray) -> np.ndarray:
        """Averages of a sum of two-site strings, with the eigenvalues `on_site` where both sites agree."""
        columns = []
        for p in pairs:
            if p[0, 0] == p[0, 1]:
                columns.append(on_site[:, p[:, 0]].mean(axis=1) @ density)
            else:
                rows = [[1.0 / len(p), int(i), int(j)] for i, j in p]
                columns.append(average([[string, rows] for string in strings]))
        return np.stack(columns, axis=1)

    def one_site(string: str) -> np.ndarray:
        return average([[string, [[1.0 / n, i] for i in range(n)]]])

    ones = np.ones_like(occupation)
    if isinstance(model, Ising):
        return {
            "x": one_site("x"),
            # Without a field along z the blocks are even or odd under the spin flip, which reverses z.
            "z": one_site("z") if model.hz else np.zeros(vectors.shape[1]),
            "xx": off_diagonal("xx", on_site=ones),
            "yy": off_diagonal("yy", on_site=ones),
            "zz": diagonal(2 * occupation - 1),
        }
    if isinstance(model, Heisenberg):
        return {"szsz": diagonal(occupation - 0.5), "sxsx": off_diagonal("xx", on_site=ones / 4)}
    if isinstance(model, SpinlessTV):
        return {"nn": diagonal(occupation), "one_body": off_diagonal("+-", on_site=occupation)}
    down, up = occupation[:, :n], occupation[:, n:]
    return {
        "double_occupancy": (down * up).mean(axis=1) @ density,
        "nn": diagonal(down + up),
        "szsz": diagonal((up - down) / 2),
        "one_body": off_diagonal("+-|", "|+-", on_site=down + up),
    }


def _solve_sector(problem: Problem, sector: Sector, spec: QuSpinOperatorSpec) -> dict[str, np.ndarray]:
    """Levels of one sector: all of them, or those that may be its ground state."""
    from scipy.linalg import eigh

    n = problem.lattice.n_sites
    if isinstance(problem.model, Hubbard):
        numbers: dict[str, Any] = {"n_particles": (sector.n_dn, sector.n_up)}
    elif isinstance(problem.model, SpinlessTV):
        numbers = {"n_particles": sector.n}
    else:
        numbers = {"Nup": None if sector.sz is None else round(n / 2 + sector.sz)}
    parts, states = [], 0
    for blocks, equal, real in _blocks(problem, sector):
        basis = build_quspin_basis(spec, blocks=blocks, **numbers)
        size = int(basis.Ns)
        states += equal * size
        if not size:
            continue
        matrix = to_quspin_hamiltonian(spec, basis=basis, dtype=np.float64 if real else np.complex128).tocsr()
        if size <= DENSE_GROUND or problem.target == "thermal":
            if size > MAX_DENSE:
                raise ValueError(f"A symmetry block of {size} states exceeds MAX_DENSE = {MAX_DENSE}.")
            energy, vectors = eigh(matrix.toarray(), overwrite_a=True, check_finite=False, driver="evd")
        else:
            energy, vectors = _lowest_states(matrix)
        if problem.target == "ground":
            near = energy - energy[0] < NEAR * max(1.0, abs(energy[0]))
            energy, vectors = energy[near], vectors[:, near]
        # LAPACK returns the vectors in Fortran order, which SciPy would copy for every sparse product.
        vectors = np.ascontiguousarray(vectors)
        parts.append(
            {"energy": energy, "multiplicity": np.full(len(energy), equal)} | _observables(problem, spec, basis, vectors)
        )
    if states != replace(problem, sector=sector).dimension:
        raise ArithmeticError(f"The symmetry blocks hold {states} states, not {replace(problem, sector=sector).dimension}.")
    return merge_levels({k: np.concatenate([part[k] for part in parts]) for k in parts[0]})


def _sectors(problem: Problem) -> Iterator[tuple[Sector, Sector | None]]:
    """The sectors of fixed numbers of the whole Hilbert space, each with the one that the spin flip maps it to."""
    n = problem.lattice.n_sites
    if isinstance(problem.model, Hubbard):
        for n_dn, n_up in product(range(n + 1), repeat=2):
            if n_dn <= n_up:
                yield Sector(n_dn=n_dn, n_up=n_up), None if n_dn == n_up else Sector(n_dn=n_up, n_up=n_dn)
    elif isinstance(problem.model, SpinlessTV):
        for k in range(n + 1):
            yield Sector(n=k), None
    else:
        for up in range((n + 1) // 2, n + 1):
            sz = up - n / 2
            yield Sector(sz=sz), Sector(sz=-sz) if sz else None


def _solve_levels(problem: Problem) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Solve the blocks of the sector, or of every sector of the whole Hilbert space."""
    n, pauli, numbers = problem.lattice.n_sites, isinstance(problem.model, Ising), problem.model.numbers
    spec = operator_sum_to_quspin_spec(problem.hamiltonian(), n_sites=n, pauli=pauli)
    with warnings.catch_warnings():
        # Blocks with the characters +1 and -1 are real up to rounding errors in QuSpin's phases.
        warnings.filterwarnings("ignore", message="attempting to use real type")
        if problem.sector != Sector() or not numbers:
            arrays = _solve_sector(problem, problem.sector, spec)
        else:
            parts = []
            for sector, mirrored in _sectors(problem):
                levels = _solve_sector(problem, sector, spec)
                for s in filter(None, (sector, mirrored)):
                    parts.append(levels | {k: np.full(len(levels["energy"]), getattr(s, k)) for k in numbers})
            arrays = {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}
    return (_ground_level(arrays) if problem.target == "ground" else arrays), {}


def _square_or_chain(problem: Problem) -> PeriodicLattice | None:
    """The lattice for a plan over the full space group, which large Hubbard ground states need."""
    lattice, s = problem.lattice, problem.sector
    usable = (
        isinstance(problem.model, Hubbard)
        and problem.target == "ground"
        and s.n_dn is not None
        and not problem.model.tp
        and all(lattice.periodic)
        and not lattice.shift
        and min(lattice.shape) > 2
        and problem.dimension > DENSE_GROUND * lattice.n_sites
    )
    if not usable:
        return None
    return PeriodicLattice.hypercube(lattice.shape) if lattice.kind == "square" else PeriodicLattice.chain(*lattice.shape)


@functools.lru_cache(maxsize=1)
def _backend(n_sites: int, n_dn: int, n_up: int, sectors: tuple) -> QuSpinEDBackend:
    """The backend of the last geometry solved, so that a scan of the couplings reuses its matrices.

    QuSpin's matrices depend only on the lattice, the numbers and the sectors. Building them takes
    nearly all of a large solve (about 900 s of 950 s per block of the half-filled 4 x 4 square).
    One backend is kept, holding the matrices of its sectors until a different geometry is solved.
    """
    return QuSpinEDBackend(n_sites, n_dn, n_up, sectors=sectors)


def _solve_plan(problem: Problem, lattice: PeriodicLattice) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Ground state of a Hubbard problem over the space-group blocks of `plan`."""
    model, labels = problem.model, problem.lattice.pair_classes()
    counts = (problem.sector.n_dn, problem.sector.n_up)

    def average(matrix: Any) -> np.ndarray:
        return np.bincount(labels.ravel(), np.asarray(matrix).real.ravel()) / np.bincount(labels.ravel())

    with jax.enable_x64():
        H = EffectiveHubbardHamiltonian.from_hopping(lattice.hopping_matrix(t=model.t), U=model.U)
        H = copy.replace(H, const_shift=jax.numpy.asarray(-model.mu * sum(counts)))
        try:
            sectors, kind = plan(H, lattice=lattice, n_particles=counts, unique_ground=True), "unique_ground"
        except ValueError:
            sectors, kind = plan(H, lattice=lattice, n_particles=counts), "complete"
        backend = _backend(lattice.n_sites, *counts, tuple(sectors))
        found, level = backend.ground_level(H, near=NEAR)
        parts = []
        for energy, state in level:
            # The averages over classes of pairs are the same in every row of an irreducible representation.
            moments = backend.moments(state)
            parts.append(
                {
                    "energy": energy,
                    "multiplicity": state.sector.multiplicity,
                    "double_occupancy": float(moments.double_occ),
                    "nn": average(moments.density_density),
                    "szsz": average(moments.spin_spin) / 4,
                    "one_body": average(moments.one_rdm),
                }
            )
    blocks = [
        {"name": e.sector.name, "dimension": e.dimension, "multiplicity": e.sector.multiplicity, "energy": e.energy}
        for e in found
    ]
    return _ground_level({k: np.stack([part[k] for part in parts]) for k in parts[0]}), {"blocks": blocks, "plan": kind}


def solve_problem(problem: Problem) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    r"""Diagonalize `problem` with QuSpin and return `(arrays, metrics)` for `reference.save`.

    All levels come from dense diagonalization of blocks of at most `MAX_DENSE` states. A ground
    state uses ARPACK in blocks of more than `DENSE_GROUND` states. A Hubbard ground state on a
    larger periodic chain or square is solved over the space-group blocks of `plan`.
    """
    lattice = _square_or_chain(problem)
    return _solve_levels(problem) if lattice is None else _solve_plan(problem, lattice)


def exact(problem: Problem, *, root: str | Path | None = None, force: bool = False) -> Result:
    """The stored result of `problem`, diagonalized and stored first if the library does not have it.

    `root` defaults to `reference.library_root()`. With `force`, solve again and replace the result.
    """
    if not force and (stored := lookup(problem, root=root)) is not None:
        return stored
    from importlib.metadata import version

    start = perf_counter()
    arrays, metrics = solve_problem(problem)
    source = f"gaussianx.ed with QuSpin {version('quspin')}"
    return save(problem, arrays, method="ed", source=source, root=root, wall_s=perf_counter() - start, **metrics)


__all__ = ["exact", "solve_problem"]
