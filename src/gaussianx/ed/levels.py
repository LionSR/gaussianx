r"""Exact levels and ground states of the problems in the reference library.

`exact(problem)` returns the stored result of a `reference.Problem`, or diagonalizes and stores
it. `ftlm(problem)` does the same with an estimate of all levels, for the thermodynamics of
sectors that are too large to diagonalize in full.

The sector is split into the blocks of a commuting group of lattice symmetries and of the
global spin flip. Blocks that complex conjugation or another lattice symmetry, such as a
rotation, maps onto each other are solved once.
"""

from __future__ import annotations

import copy
import functools
import warnings
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from itertools import product
from pathlib import Path
from time import perf_counter
from typing import Any

import jax
import numpy as np

from ..experiment import replace
from ..lattice import PeriodicLattice
from ..reference import PAIRS, Heisenberg, Hubbard, Ising, Problem, Result, Sector, SpinlessTV, lookup, merge_levels, save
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
# Unless every level is wanted, blocks of more states use ARPACK or random vectors.
DENSE_GROUND = 2_000
# States of each block that `ftlm` does not sample.
LOWEST = 6
# States this close to the lowest, relative to its energy, are candidates for the same level.
NEAR = 1e-8


def _concatenate(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    return {k: np.concatenate([part[k] for part in parts]) for k in parts[0]}


def _ground_level(levels: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The lowest of `levels`, with its multiplicity and averages."""
    return {k: v[:1] for k, v in merge_levels(levels).items()}


def _lowest_states(matrix: Any, k: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The `k` lowest states of a QuSpin matrix, or those of its lowest level and one above it."""
    from threadpoolctl import threadpool_limits

    operator, solve = matrix.aslinearoperator(), functools.partial(quspin_ground_state, tol=1e-12)
    with threadpool_limits(1, "blas"):  # its threads would compete with those of QuSpin's matrix products
        if k is not None:
            return solve(operator, k=k)
        energy: list[float] = []
        vectors = np.empty((operator.shape[0], 0))
        while len(energy) < 2 or energy[-1] - energy[0] < NEAR * max(1.0, abs(energy[0])):
            lowest, psi = solve(operator, below=vectors)  # which finds states of the same energy one after another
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


def _commuting_group(maps: list[np.ndarray]) -> np.ndarray:
    """Elements of a commuting group built from `maps` in the given order, one permutation of the sites per row."""
    group = np.arange(len(maps[0]))[None]
    for p in maps:
        if np.array_equal(p[group], group[:, p]) and not np.any(np.all(group == p, axis=1)):
            group = np.unique(_powers(p)[:, group].reshape(-1, len(p)), axis=0)
    return group


def _character_maps(maps: list[np.ndarray], generators: list[tuple[np.ndarray, int]]) -> list[np.ndarray]:
    r"""How the lattice symmetries that normalize the group permute its characters.

    A symmetry $p$ maps the block in which every generator $g_i$ is $e^{-2\pi i \theta_i}$ onto the
    block with the phases $M \theta$, where $p^{-1} g_i p = \prod_j g_j^{M_{ij}}$. Both have the same levels.
    """
    space = [(g, order) for g, order in generators if g[0] >= 0]  # without the spin flip, which commutes with all maps
    words = {}
    for powers in product(*(range(order) for _, order in space)):
        element = np.arange(len(maps[0]))
        for (g, _), power in zip(space, powers, strict=True):
            element = _powers(g)[power][element]
        words[element.tobytes()] = powers
    out = []
    for p in maps:
        rows = [words.get(np.argsort(p)[g[p]].tobytes()) for g, _ in space]
        if None not in rows:
            image = np.eye(len(generators))
            image[: len(space), : len(space)] = rows
            out.append(image)
    return out


def _blocks(problem: Problem, sector: Sector) -> Iterator[tuple[dict[str, tuple[np.ndarray, int]], int, bool]]:
    """QuSpin blocks that span the sector, the number of equal blocks each stands for, and whether it is real."""
    model, maps = problem.model, _site_maps(problem)
    group = _commuting_group(maps)
    generators = [(group[a], order) for a, order in _generators(group, len(group))]
    flips = (
        isinstance(model, Hubbard) and sector.n_dn == sector.n_up
        or isinstance(model, Heisenberg) and sector.sz == 0
        or isinstance(model, Ising) and model.hz == 0
    )
    if flips:
        generators.append((-np.arange(1, problem.lattice.n_sites + 1), 2))
    images = _character_maps(maps, generators)
    real = not getattr(model, "Jc", 0.0)
    if real:  # complex conjugation maps q to -q
        images.append(-np.eye(len(generators)))
    orders = np.array([order for _, order in generators])
    for q in product(*(range(order) for order in orders)):
        equal, new = {q}, [q]
        while new:
            found = {tuple(np.rint(image @ (k / orders) * orders).astype(int) % orders) for k in new for image in images}
            new = list(found - equal)
            equal |= found
        if q == min(equal):
            blocks = {f"g{i}": (p, k) for i, ((p, _), k) in enumerate(zip(generators, q, strict=True))}
            yield blocks, len(equal), real and not np.any(2 * np.array(q) % orders)


def _matrix(spec: QuSpinOperatorSpec, basis: Any, dtype: Any) -> Any:
    with warnings.catch_warnings():
        # Blocks with the characters +1 and -1 are real up to rounding errors in QuSpin's phases.
        warnings.filterwarnings("ignore", message="attempting to use real type")
        return to_quspin_hamiltonian(spec, basis=basis, dtype=dtype)


def _observables(problem: Problem, spec: QuSpinOperatorSpec, basis: Any, dtype: Any) -> Iterator[tuple[str, Iterator[Any]]]:
    """Names of the observables, each with its operators, one per class of pairs for those of two sites.

    An operator is the array of its eigenvalues if it is diagonal in the basis, and a QuSpin matrix otherwise.
    """
    model, n = problem.model, problem.lattice.n_sites
    classes = problem.lattice.pair_classes()
    pairs = [np.argwhere(classes == c) for c in range(classes.max() + 1)]
    occupation = basis_occupations(basis).astype(float)
    # Exchanging two sites conjugates an expectation value, of which only the real part is used. So one order of
    # each pair counts twice, chosen alike for all pairs that the group relates, unless it relates both orders.
    group = _commuting_group(_site_maps(problem))
    orbit = (n * group[:, :, None] + group[:, None, :]).min(axis=0)
    weight = 1.0 + np.sign(orbit.T - orbit)

    def matrix(*strings: str, rows: list[list[Any]]) -> Any:
        return _matrix(copy.replace(spec, static=[[s, rows] for s in strings]), basis, dtype)

    def diagonal(values: np.ndarray) -> Iterator[np.ndarray]:
        """Means over each class of the products of two site-diagonal operators with these eigenvalues."""
        return (((values @ (classes == c)) * values).sum(axis=1) / len(p) for c, p in enumerate(pairs))

    def off_diagonal(*strings: str, on_site: float | np.ndarray) -> Iterator[Any]:
        """Means over each class of sums of two-site strings, with the eigenvalues `on_site` where both sites agree."""
        for p in pairs:
            if p[0, 0] == p[0, 1]:
                yield np.broadcast_to(on_site, (len(occupation), n))[:, p[:, 0]].mean(axis=1)
            else:
                yield matrix(*strings, rows=[[weight[i, j] / len(p), int(i), int(j)] for i, j in p if weight[i, j]])

    def one_site(string: str) -> Iterator[Any]:
        return iter([matrix(string, rows=[[1.0 / n, i] for i in range(n)])])

    if isinstance(model, Ising):
        yield "x", one_site("x")
        # Without a field along z the blocks are even or odd under the spin flip, which reverses z.
        yield "z", one_site("z") if model.hz else iter([np.zeros(len(occupation))])
        yield "xx", off_diagonal("xx", on_site=1.0)
        yield "yy", off_diagonal("yy", on_site=1.0)
        yield "zz", diagonal(2 * occupation - 1)
    elif isinstance(model, Heisenberg):
        yield "szsz", diagonal(occupation - 0.5)
        yield "sxsx", off_diagonal("xx", on_site=0.25)
    elif isinstance(model, SpinlessTV):
        yield "nn", diagonal(occupation)
        yield "one_body", off_diagonal("+-", on_site=occupation)
    else:
        down, up = occupation[:, :n], occupation[:, n:]
        yield "double_occupancy", iter([(down * up).mean(axis=1)])
        yield "nn", diagonal(down + up)
        yield "szsz", diagonal((up - down) / 2)
        yield "one_body", off_diagonal("+-|", "|+-", on_site=down + up)


def _by_level(columns: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Arrays of the library from averages with one column per operator: only observables of two sites keep that axis."""
    return {k: v if k in PAIRS else v[:, 0] for k, v in columns.items()}


def _in_eigenstates(observables: Iterator[tuple[str, Iterator[Any]]], vectors: np.ndarray) -> dict[str, np.ndarray]:
    """Expectation values in every column of `vectors`."""
    density = np.abs(vectors) ** 2
    # Rows that hold about a million numbers: products with them stay in the cache and run in threads.
    step = 1 + 2**20 // vectors.shape[1]

    def average(operator: Any) -> np.ndarray:
        if isinstance(operator, np.ndarray):
            return operator @ density
        matrix = operator.tocsr()

        def of_rows(start: int) -> np.ndarray:
            rows = slice(start, start + step)
            return np.einsum("sl,sl->l", vectors[rows].conj(), matrix[rows] @ vectors).real

        with ThreadPoolExecutor() as pool:
            return sum(pool.map(of_rows, range(0, len(vectors), step)))

    return _by_level({name: np.stack([average(a) for a in operators], axis=1) for name, operators in observables})


def _symmetry_blocks(problem: Problem, sector: Sector) -> Iterator[tuple[Any, int, Any, Iterator[tuple[str, Iterator[Any]]]]]:
    """Size, number of equal blocks, QuSpin Hamiltonian and observables of each symmetry block of a sector."""
    n = problem.lattice.n_sites
    spec = operator_sum_to_quspin_spec(problem.hamiltonian(), n_sites=n, pauli=isinstance(problem.model, Ising))
    if isinstance(problem.model, Hubbard):
        numbers: dict[str, Any] = {"n_particles": (sector.n_dn, sector.n_up)}
    elif isinstance(problem.model, SpinlessTV):
        numbers = {"n_particles": sector.n}
    else:
        numbers = {"Nup": None if sector.sz is None else round(n / 2 + sector.sz)}
    states = 0
    for blocks, equal, real in _blocks(problem, sector):
        basis = build_quspin_basis(spec, blocks=blocks, **numbers)
        states += equal * int(basis.Ns)
        if basis.Ns:
            dtype = np.float64 if real else np.complex128
            yield int(basis.Ns), equal, _matrix(spec, basis, dtype), _observables(problem, spec, basis, dtype)
    if states != replace(problem, sector=sector).dimension:
        raise ArithmeticError(f"The symmetry blocks hold {states} states, not {replace(problem, sector=sector).dimension}.")


def _all_states(size: int, matrix: Any) -> tuple[np.ndarray, np.ndarray]:
    """Every eigenvalue and eigenvector of a block."""
    from scipy.linalg import eigh

    if size > MAX_DENSE:
        raise ValueError(f"A symmetry block of {size} states exceeds MAX_DENSE = {MAX_DENSE}.")
    energy, vectors = eigh(matrix.toarray(), overwrite_a=True, check_finite=False, driver="evd")
    # LAPACK returns the vectors in Fortran order, which SciPy would copy for every sparse product.
    return energy, np.ascontiguousarray(vectors)


def _solve_sector(problem: Problem, sector: Sector) -> dict[str, np.ndarray]:
    """Levels of one sector: all of them, or those that may be its ground state."""
    parts = []
    for size, equal, matrix, observables in _symmetry_blocks(problem, sector):
        dense = size <= DENSE_GROUND or problem.target == "thermal"
        energy, vectors = _all_states(size, matrix) if dense else _lowest_states(matrix)
        if problem.target == "ground":
            near = energy - energy[0] < NEAR * max(1.0, abs(energy[0]))
            energy, vectors = energy[near], np.ascontiguousarray(vectors[:, near])
        parts.append(
            {"energy": energy, "multiplicity": np.full(len(energy), equal)} | _in_eigenstates(observables, vectors)
        )
    return merge_levels(_concatenate(parts))


def _start_vectors(matrix: Any, rng: np.random.Generator, vectors: int) -> tuple[np.ndarray, np.ndarray]:
    """The lowest energies of a block, and as columns their states and random vectors orthogonal to them."""
    energy, lowest = _lowest_states(matrix, k=LOWEST)
    start = rng.normal(size=(len(lowest), vectors))
    if np.iscomplexobj(lowest):
        start = start + 1j * rng.normal(size=start.shape)
    start -= lowest @ (lowest.conj().T @ start)
    return energy, np.concatenate([lowest, start / np.linalg.norm(start, axis=0)], axis=1)


def _sample_block(
    size: int, matrix: Any, observables: Iterator[tuple[str, Iterator[Any]]], rng: np.random.Generator, *, vectors: int, steps: int
) -> Iterator[dict[str, np.ndarray]]:
    """The `LOWEST` states of a block, and the Ritz values of every random vector orthogonal to them."""
    from quspin.tools.lanczos import lanczos_full
    from threadpoolctl import threadpool_limits

    lanczos = threadpool_limits.wrap(limits=1, user_api="blas")(lanczos_full)  # as in `_lowest_states`
    lowest, start = _start_vectors(matrix, rng, vectors)
    # One matrix at a time is built, applied to all vectors and freed. Diagonal operators stay arrays of eigenvalues.
    images = {k: [a if isinstance(a, np.ndarray) else a.dot(start) for a in operators] for k, operators in observables}
    bounds = np.cumsum([len(operators) for operators in images.values()])[:-1]

    def levels(s: int, energy: np.ndarray, ritz: np.ndarray, krylov: np.ndarray) -> dict[str, np.ndarray]:
        """Ritz values, their weights in the start vector `s`, and the averages of the observables."""
        columns = [a * start[:, s] if a.ndim == 1 else a[:, s] for operators in images.values() for a in operators]
        products = (krylov @ np.stack(columns, axis=1).conj()).real
        # Ritz vectors without overlap with the start vector are rounding errors of the Lanczos recursion.
        kept = np.abs(ritz[0]) > 1e-14
        overlap = ritz[0, kept, None]
        averages = np.split(ritz[:, kept].T @ products / overlap, bounds, axis=1)
        return {"energy": energy[kept], "multiplicity": overlap[:, 0] ** 2} | _by_level(dict(zip(images, averages, strict=True)))

    for s in range(LOWEST):
        yield levels(s, lowest[[s]], np.ones((1, 1)), start[None, :, s]) | {"sample": np.array([-1])}
    for s in range(vectors):
        out = levels(LOWEST + s, *lanczos(matrix, start[:, LOWEST + s], min(steps, size - 1)))
        out["multiplicity"] *= (size - LOWEST) / vectors
        yield out | {"sample": np.full(len(out["energy"]), s)}


def _sample_sector(problem: Problem, sector: Sector, *, vectors: int, steps: int, seed: int) -> dict[str, np.ndarray]:
    """Every level of the small blocks of one sector, and the lowest states and random samples of the others."""
    numbers = (sector.n_dn, sector.n_up, sector.n, sector.sz)
    rng = np.random.default_rng([seed, *(round(2 * x) for x in numbers if x is not None)])
    exact, sampled = [], []
    for size, equal, matrix, observables in _symmetry_blocks(problem, sector):
        if size <= DENSE_GROUND:
            energy, states = _all_states(size, matrix)
            exact.append({"energy": energy, "multiplicity": np.full(size, equal)} | _in_eigenstates(observables, states))
        else:
            block = _sample_block(size, matrix, observables, rng, vectors=vectors, steps=steps)
            sampled += [part | {"multiplicity": equal * part["multiplicity"]} for part in block]
    if exact:
        levels = merge_levels(_concatenate(exact))
        sampled.append(levels | {"sample": np.full(len(levels["energy"]), -1)})
    return _concatenate(sampled)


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


def _of_every_sector(problem: Problem, solve: Callable[[Sector], dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """The arrays `solve` returns for the sector of `problem`, or for every sector of the whole Hilbert space."""
    numbers = problem.model.numbers
    if problem.sector != Sector() or not numbers:
        return solve(problem.sector)
    parts = []
    for sector, mirrored in _sectors(problem):
        levels = solve(sector)
        for s in filter(None, (sector, mirrored)):
            parts.append(levels | {k: np.full(len(levels["energy"]), getattr(s, k)) for k in numbers})
    return _concatenate(parts)


def _solve_levels(problem: Problem) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Solve the blocks of the sector, or of every sector of the whole Hilbert space."""
    arrays = _of_every_sector(problem, functools.partial(_solve_sector, problem))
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


def ftlm(
    problem: Problem, *, vectors: int = 10, steps: int = 100, seed: int = 0, root: str | Path | None = None, force: bool = False
) -> Result:
    r"""Estimate every level of a `thermal` problem by the finite-temperature Lanczos method, and store the result.

    In each symmetry block the `LOWEST` states are computed exactly. The trace over the $D$ others
    is an average over $R$ = `vectors` random vectors $|r\rangle$ orthogonal to them,

    $$
    \mathrm{tr}'(e^{-\beta H} A) \approx \frac{D}{R} \sum_{r,j} e^{-\beta E_{rj}}
    \langle r | \psi_{rj} \rangle \langle \psi_{rj} | A | r \rangle ,
    $$

    where $E_{rj}$ and $\psi_{rj}$ are the Ritz values and vectors after `steps` Lanczos steps from
    $|r\rangle$. Each of them is stored as a level with the multiplicity
    $D |\langle r | \psi_{rj} \rangle|^2 / R$, which is not an integer, and with the index of its random vector
    in `sample`. `Result.thermal` then also returns standard errors. Small blocks are diagonalized
    in full. The method is reviewed by Prelovšek and Bonča ([arXiv:1111.5931](https://arxiv.org/abs/1111.5931)).
    The exact states, which make low temperatures accurate, are those of the orthogonalized method
    of Morita and Tohyama ([arXiv:1911.09266](https://arxiv.org/abs/1911.09266)).

    The method of the stored result is `"ftlm"`. A stored result is returned whatever its number of
    vectors and steps, which are in `metrics`: solve again with `force` to change them. The whole
    Hilbert space is put together from the results of its sectors, which are stored as well, so
    that separate jobs can compute them. All sectors need the same number of vectors.
    """
    if problem.target != "thermal" or vectors < 2:
        raise ValueError("The finite-temperature Lanczos method needs target='thermal' and at least two random vectors.")
    if not force and (stored := lookup(problem, "ftlm", root=root)) is not None:
        return stored
    from importlib.metadata import version

    start = perf_counter()
    options = {"vectors": vectors, "steps": steps, "seed": seed}

    def solve(sector: Sector) -> dict[str, np.ndarray]:
        if sector == problem.sector:
            return _sample_sector(problem, sector, **options)
        part = ftlm(replace(problem, sector=sector), **options, root=root, force=force)
        if part.metrics["vectors"] != vectors:  # the errors need the same number in every sector
            raise ValueError(f"{part.run.path.name} is stored with {part.metrics['vectors']} random vectors, not {vectors}.")
        return {k: v for k, v in part.arrays.items() if k not in ("pair_class", "position")}

    arrays = _of_every_sector(problem, solve)
    source = f"gaussianx.ed with QuSpin {version('quspin')}"
    return save(problem, arrays, method="ftlm", source=source, root=root, wall_s=perf_counter() - start, **options)


__all__ = ["exact", "ftlm", "solve_problem"]
