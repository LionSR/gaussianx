"""Layer-0 lattice geometries, Bravais reciprocal grids, and tight-binding hoppings.

Provides:

- `Lattice`: finite crystals with a basis, open or periodic axes, and hopping
  specified by neighbor shell or by oriented unit-cell bonds.
- `site_values`, `coupling_matrix`, `power_law_coupling`, and `laplacian`: site fields,
  short-range and power-law exchange interactions, and spring matrices in lattice site order.
- `PeriodicLattice`: periodic 1D, 2D (rectangular or Betts-tilted supercell), and
  arbitrary $d$-dimensional hypercubic Bravais lattices with exact unitary DFT matrices,
  inversion symmetry tables, bond lists, sublattice signs, adjacency matrices,
  Peierls-dressed hopping matrices, and tight-binding dispersions.
- `square_disk_cover`: a finite cover of disk-shaped observation regions on a square lattice.
- `dispersion_cubic`: $d$-dimensional hypercubic tight-binding dispersion.
- `chain_branch_sqrt`, `chain_decay_ratio`: branch square root of the infinite-chain Green's function and its
  ratio between neighbouring sites.
- `open_chain_hopping`: 1D open-boundary tridiagonal hopping matrix.
- `rectangular_hopping`: open, cylindrical, or periodic hopping on a rectangular grid.
- `even_folded_chain_hopping`: even-parity folded $(L + 1)$-site impurity-bath hopping.
- `translation_perms`, `space_group_perms`: site inverse-permutation tables of lattice
  translations and space groups; `space_group_irrep` adds the characters of a 2D space-group irrep.

Layer-0 purity: imports only stdlib, `numpy`, and `jax`.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from functools import cached_property
from itertools import permutations as _itertools_permutations
from itertools import product as _itertools_product
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from . import _lattice

type Hopping = complex | Sequence[complex | Array] | np.ndarray | Array
type Coupling = float | Sequence[float | Array] | np.ndarray | Array


def _wrap_angle_pi(q: np.ndarray) -> np.ndarray:
    r"""Wrap momentum components into $(-\pi, \pi]$."""
    out = (q + np.pi) % (2.0 * np.pi) - np.pi
    out = np.where(np.isclose(out, -np.pi, atol=1e-12), np.pi, out)
    out = np.where(np.isclose(out, 0.0, atol=1e-12), 0.0, out)
    return out


def _hermitian(size, source, target, amplitude):
    r"""Scatter all directed amplitudes at once, including any leading batch axes."""
    matrix = jnp.zeros((*amplitude.shape[:-1], size, size), dtype=amplitude.dtype)
    matrix = matrix.at[..., target, source].add(amplitude)
    return matrix.at[..., source, target].add(amplitude.conj())


def _peierls_factors(vectors, A_vec):
    count, dim = vectors.shape
    if A_vec is None:
        return jnp.ones(count, dtype=complex)
    potential = jnp.asarray(A_vec)
    if potential.ndim == 0:
        potential = jnp.broadcast_to(potential, (dim,))
    if potential.shape != (dim,) or jnp.iscomplexobj(potential):
        raise ValueError(f"Supply a real vector potential of shape ({dim},).")
    return jnp.exp(1j * (jnp.asarray(vectors, dtype=float) @ potential))


def _cast_hopping(amps, dtype):
    if dtype is None:
        return amps
    if not jnp.issubdtype(dtype, jnp.inexact):
        raise ValueError("Hopping requires a floating or complex dtype.")
    if jnp.iscomplexobj(amps) and not jnp.issubdtype(dtype, jnp.complexfloating):
        raise ValueError("Complex hopping requires a complex dtype.")
    return amps.astype(dtype)


@dataclass(frozen=True, eq=False)
class Lattice:
    r"""A finite lattice of unit cells with one or more sites per cell.

    The basis index varies fastest. Path `e` joins `sources[e]` to `targets[e]`.
    Its unit-cell bond `b = edge_bonds[e]` has Cartesian displacement
    `bond_vectors[b]` and weight `bond_weights[b]`.
    """

    name: str
    primitive_vectors: np.ndarray
    basis: np.ndarray
    pbc: np.ndarray
    bond_basis: np.ndarray
    bond_offsets: np.ndarray
    bond_shells: np.ndarray | None
    bond_weights: np.ndarray
    sources: np.ndarray
    targets: np.ndarray
    edge_bonds: np.ndarray
    _grid: _lattice.CellGrid

    @classmethod
    def rectangular(cls, shape, *, pbc=True, shells: int = 1) -> Lattice:
        r"""Unit spacing along each axis, one site per cell, row-major site order.

        For a cylinder open along $x$, use `pbc=(False, True)`. On a square
        lattice `shells=2` includes the axial and diagonal bonds.
        """
        return cls.from_unit_cell(np.eye(len(shape)), shape, pbc=pbc, shells=shells)

    @classmethod
    def from_unit_cell(
        cls,
        primitive_vectors,
        supercell,
        *,
        basis=None,
        pbc=True,
        shells: int | None = None,
        bonds=None,
        atol: float = 1e-6,
        name: str | None = None,
    ) -> Lattice:
        r"""Repeat a unit cell over a finite region.

        Parameters
        ----------
        primitive_vectors : array_like
            Primitive vectors as rows of a square matrix $A$.
        supercell : array_like
            Cell counts along each axis or a matrix of integer periods as rows.
        basis : array_like, optional
            Fractional coordinates $f_b$. Site $b$ in cell $n$ lies at
            $(n+f_b)A$. The default is one site at the origin.
        pbc : bool or sequence of bool
            Periodic axes. Open faces cut bonds. Tilted cells require all axes
            to be periodic.
        shells : int, optional
            Number of neighbor shells in order of increasing distance.
            The default is one shell. Shortest paths between distinct sites
            share unit weight. Periodic paths back to the same site are omitted.
        bonds : iterable, optional
            Alternative to `shells`. Each `(source, target, offset)` connects
            two basis sites across an integer cell offset. Every listed path
            and its adjoint contribute at full weight in each cell.
        atol : float
            Absolute tolerance for grouping bond lengths into shells.
        name : str, optional
            Lattice name.
        """
        primitive, basis = _lattice.unit_cell(primitive_vectors, basis)
        dim = len(primitive)
        boundary = np.asarray(pbc)
        if boundary.dtype.kind != "b" or boundary.shape not in ((), (dim,)):
            raise ValueError("pbc must be a boolean or one boolean per axis.")
        boundary = np.broadcast_to(boundary, (dim,)).copy()
        grid = _lattice.CellGrid.create(supercell, dim)
        if grid.adjugate is not None and not boundary.all():
            raise ValueError(
                "Tilted supercells require periodic boundaries on all axes."
            )

        if bonds is None:
            order = 1 if shells is None else shells
            pairs, offsets, orders = _lattice.neighbor_shells(
                primitive, basis, order, atol
            )
        else:
            if shells is not None:
                raise ValueError("Specify either shells or bonds.")
            pairs, offsets = _lattice.oriented_bonds(bonds, len(basis), dim)
            orders = None
        start, end, paths, weights = _lattice.realize(
            grid, boundary, pairs, offsets, orders
        )
        return cls(
            name=name or f"crystal_{len(grid.coords)}_{len(basis)}",
            primitive_vectors=primitive,
            basis=basis,
            pbc=boundary,
            bond_basis=pairs,
            bond_offsets=offsets,
            bond_shells=orders,
            bond_weights=weights,
            sources=len(basis) * start + pairs[paths, 0],
            targets=len(basis) * end + pairs[paths, 1],
            edge_bonds=paths,
            _grid=grid,
        )

    @property
    def dim(self) -> int:
        return len(self.primitive_vectors)

    @property
    def n_cells(self) -> int:
        return len(self.cells)

    @property
    def n_basis(self) -> int:
        return len(self.basis)

    @property
    def n_sites(self) -> int:
        return self.n_cells * self.n_basis

    @property
    def supercell(self) -> np.ndarray:
        r"""Integer supercell vectors in the primitive basis, one per row."""
        return self._grid.periods

    @property
    def cells(self) -> np.ndarray:
        r"""Integer cell representatives in site order."""
        return self._grid.coords

    @cached_property
    def cell_coords(self) -> np.ndarray:
        return np.repeat(self.cells, self.n_basis, axis=0)

    @cached_property
    def basis_index(self) -> np.ndarray:
        return np.tile(np.arange(self.n_basis), self.n_cells)

    @cached_property
    def positions(self) -> np.ndarray:
        r"""Cartesian positions in site order."""
        return (
            self.cell_coords + self.basis[self.basis_index]
        ) @ self.primitive_vectors

    @cached_property
    def bond_vectors(self) -> np.ndarray:
        r"""Cartesian bond displacements before periodic wrapping."""
        i, j = self.bond_basis.T
        return (
            self.bond_offsets + (self.basis[j] - self.basis[i])
        ) @ self.primitive_vectors

    @cached_property
    def reciprocal_vectors(self) -> np.ndarray:
        r"""Rows $b_j$ satisfying $a_i \cdot b_j=2\pi\delta_{ij}$."""
        return 2.0 * np.pi * np.linalg.inv(self.primitive_vectors).T

    def _require_periodic(self) -> None:
        if not self.pbc.all():
            raise ValueError(
                "This operation requires periodic boundaries in every direction."
            )

    @cached_property
    def _reciprocal(self):
        return self._grid.reciprocal() if self.pbc.all() else (None, None)

    @property
    def q_grid(self) -> np.ndarray | None:
        r"""Dimensionless phases $q_i=a_i\cdot k$ in $(-\pi,\pi]$ for periodic crystals."""
        return self._reciprocal[0]

    @property
    def q_neg_idx(self) -> np.ndarray | None:
        r"""Permutation taking $q$ to $-q$ modulo reciprocal lattice vectors."""
        return self._reciprocal[1]

    @property
    def q_idx_zero(self) -> int | None:
        return 0 if self.pbc.all() else None

    @cached_property
    def momenta(self) -> np.ndarray | None:
        r"""Cartesian momenta corresponding to `q_grid`, or `None` with open axes."""
        if self.q_grid is None:
            return None
        return self.q_grid @ (self.reciprocal_vectors / (2 * np.pi))

    @cached_property
    def smallest_q_indices(self) -> tuple[int, ...]:
        r"""Indices of the shortest nonzero Cartesian momenta on the grid."""
        if self.momenta is None or self.n_cells == 1:
            return ()
        lengths = np.linalg.norm(self.momenta[1:], axis=1)
        shortest = np.isclose(lengths, lengths.min(), rtol=1e-10, atol=0)
        return tuple((1 + np.flatnonzero(shortest)).tolist())

    @property
    def F_qr(self) -> Array | None:
        r"""Unitary Fourier matrix from site order to `(momentum, basis)` order.

        $F_{(k,b),(n,c)}=\delta_{bc}e^{-ik\cdot r_{n,c}}/\sqrt{N_c}$
        for $N_c$ cells. The matrix is dense and computed on request.
        """
        if self.q_grid is None:
            return None
        phase = self.q_grid @ (self.cell_coords + self.basis[self.basis_index]).T
        waves = np.exp(-1j * phase) / math.sqrt(self.n_cells)
        mask = np.arange(self.n_basis)[:, None] == self.basis_index
        return jnp.asarray(
            (waves[:, None, :] * mask).reshape(self.n_sites, self.n_sites)
        )

    def peierls_factors(self, A_vec: Array | None = None) -> Array:
        r"""Return $\exp(i A\cdot d)$ for each unwrapped bond vector $d$."""
        return _peierls_factors(self.bond_vectors, A_vec)

    def _bond_values(self, t, A_vec, dtype):
        t = jnp.asarray(t)
        count = len(self.bond_offsets)
        if t.ndim == 0:
            t = jnp.broadcast_to(t, (count,))
        elif self.bond_shells is not None and t.shape == (self.bond_shells[-1],):
            t = t[self.bond_shells - 1]
        elif t.shape not in ((count,), (self.n_cells, count)):
            raise ValueError(
                "Expected a scalar, one value per shell or bond, or "
                f"an array of shape ({self.n_cells}, {count}) in cell and bond order."
            )
        t = t.astype(jnp.result_type(t, 1.0))
        if A_vec is not None:
            t = t * self.peierls_factors(A_vec)
        t = _cast_hopping(t, dtype)
        return t * jnp.asarray(self.bond_weights, dtype=t.real.dtype)

    def edge_values(
        self, strengths: Hopping, *, A_vec: Array | None = None, dtype=None
    ) -> Array:
        r"""Weighted strengths in the order of `sources` and `targets`.

        Accept a scalar, a vector in shell or bond order, or a matrix with
        one row per source cell and one column per unit-cell bond. The
        optional vector potential contributes a Peierls phase. The result
        excludes the minus sign of the hopping Hamiltonian.
        """
        values = self._bond_values(strengths, A_vec, dtype)
        if values.ndim == 1:
            return values[self.edge_bonds]
        return values[self.sources // self.n_basis, self.edge_bonds]

    def pairing_matrix(self, pairing: Hopping) -> Array:
        r"""Antisymmetric spinless pairing on oriented bonds.

        For a path from $i$ to $j$, the coefficient of $c_i^\dagger c_j^\dagger$
        is $w\Delta$. Reversing the path changes the sign. Use explicit
        `bonds` to choose the orientation. As in `hopping_matrix`, amplitudes
        can vary by source cell. The result satisfies $D^T=-D$.
        """
        delta = self.edge_values(pairing)
        D = jnp.zeros((self.n_sites, self.n_sites), dtype=delta.dtype)
        D = D.at[self.sources, self.targets].add(delta)
        return D - D.T

    def hopping_matrix(
        self,
        t: Hopping = 1.0,
        A_vec: Array | None = None,
        dtype=None,
    ) -> Array:
        r"""Hermitian hopping matrix in site order.

        A path of displacement $d$ and weight $w$ contributes
        $-wt\exp(iA\cdot d)$ at `[target, source]` and its conjugate at
        `[source, target]`. The hopping `t` can be a scalar, a sequence in
        shell order or a sequence in `bond_offsets` order. An array of shape
        `(n_cells, len(bond_offsets))` sets each hopping by source cell and
        bond. Open faces remove paths without changing the array indices.
        """
        amps = -self.edge_values(t, A_vec=A_vec, dtype=dtype)
        return _hermitian(self.n_sites, self.sources, self.targets, amps)

    def apply_hopping(
        self, x: Array, t: Hopping = 1.0, A_vec: Array | None = None
    ) -> Array:
        r"""Apply the kinetic term directly to a vector or a block of orbitals.

        For `x` of shape `(n_sites,)` or `(..., n_sites, n_orbitals)`, the result
        equals `hopping_matrix(t, A_vec) @ x`. Storage per orbital scales with
        the number of sites and bonds.
        """
        x = jnp.asarray(x)
        vector = x.ndim == 1
        if vector:
            x = x[:, None]
        if x.ndim < 2 or x.shape[-2] != self.n_sites:
            raise ValueError(
                f"Expected a vector or orbital matrix with {self.n_sites} rows."
            )
        i, j = self.sources, self.targets
        a = -self.edge_values(t, A_vec=A_vec)[:, None]
        y = jnp.zeros_like(x, dtype=jnp.result_type(x, a))
        y = y.at[..., j, :].add(a * x[..., i, :])
        y = y.at[..., i, :].add(a.conj() * x[..., j, :])
        return y[:, 0] if vector else y

    def bloch_hopping(
        self,
        k,
        t: Hopping = 1.0,
        A_vec: Array | None = None,
        dtype=None,
    ) -> Array:
        r"""Bloch matrices at Cartesian momenta `k` of shape `(..., dim)`.

        The transform $F H F^\dagger$ uses $F_{k,r}\propto e^{-ik\cdot r}$.
        Each directed hopping therefore acquires $e^{-ik\cdot d}$ including
        the basis displacement. The last two axes index the target and source
        sites within a cell. Use cell-independent strengths in shell or
        bond order. For spatially varying hopping use `hopping_matrix`.
        """
        self._require_periodic()
        k = jnp.asarray(k)
        if k.shape[-1:] != (self.dim,) or jnp.iscomplexobj(k):
            raise ValueError(
                f"Supply real Cartesian momenta of shape (..., {self.dim})."
            )
        amps = -self._bond_values(t, A_vec, dtype)
        if amps.ndim != 1:
            raise ValueError("Bloch hopping requires the same bonds in every cell.")
        phases = jnp.exp(-1j * (k @ self.bond_vectors.T))
        values = phases * amps
        if dtype is not None:
            values = values.astype(jnp.result_type(dtype, 1j))
        return _hermitian(self.n_basis, *self.bond_basis.T, values)

    def bloch_pairing(self, k, pairing: Hopping) -> Array:
        r"""Pairing blocks at Cartesian momenta `k` of shape `(..., dim)`.

        Both halves of $(c_k, c_{-k}^\dagger)$ transform with the phases
        $F_{k,r}\propto e^{-ik\cdot r}$ of `F_qr`, so the block is the diagonal
        part of $F D F^\dagger$ for the matrix $D$ of `pairing_matrix`. It
        satisfies $D(k)^T=-D(-k)$. Use cell-independent strengths.
        """
        self._require_periodic()
        delta = self._bond_values(pairing, None, None)
        if delta.ndim != 1:
            raise ValueError("Bloch pairing requires the same bonds in every cell.")
        waves = jnp.exp(1j * (jnp.asarray(k) @ self.bond_vectors.T))
        source, target = self.bond_basis.T
        D = jnp.zeros((*waves.shape[:-1], self.n_basis, self.n_basis), jnp.result_type(waves, delta))
        D = D.at[..., source, target].add(delta * waves)
        return D.at[..., target, source].add(-delta * waves.conj())

    def dispersion(
        self,
        t: Hopping = 1.0,
        mu: float | Array = 0.0,
        *,
        A_vec: Array | None = None,
    ) -> Array:
        r"""Band energies minus $\mu$ in `q_grid` order, shape `(n_cells, n_basis)`."""
        self._require_periodic()
        blocks = self.bloch_hopping(self.momenta, t, A_vec)
        energies = (
            blocks[..., 0].real if self.n_basis == 1 else jnp.linalg.eigvalsh(blocks)
        )
        return energies - jnp.asarray(mu)

    def adjacency_matrix(self, dtype=None) -> Array:
        r"""Symmetric adjacency matrix with the same path weights as the hopping."""
        adjacency = jnp.rint(self.hopping_matrix(t=-1.0))
        return adjacency if dtype is None else adjacency.astype(dtype)

    def edges(self, *, shell: int | None = None) -> np.ndarray:
        r"""Distinct undirected pairs $i<j$. Shell 1 denotes nearest neighbors."""
        mask = self.sources != self.targets
        if shell is not None:
            if self.bond_shells is None:
                raise ValueError("Explicit bonds have no shell index.")
            mask &= self.bond_shells[self.edge_bonds] == shell
        pairs = np.column_stack((self.sources[mask], self.targets[mask]))
        return np.unique(np.sort(pairs, axis=1), axis=0)

    @cached_property
    def _bipartition(self) -> np.ndarray | None:
        return bipartition(self.n_sites, self.sources, self.targets)

    @property
    def is_bipartite(self) -> bool:
        r"""Whether all bonds join opposite sublattices, including wrapped bonds."""
        return self._bipartition is not None

    def sublattice_signs(self) -> np.ndarray:
        r"""Staggered signs on a bipartite lattice.

        The first site of each connected component has sign $+1$. An odd
        cycle, including a path wrapping back to its source, raises `ValueError`.
        """
        if self._bipartition is None:
            raise ValueError("An odd cycle prevents a bipartite sign assignment.")
        return self._bipartition

    def site_index(self, cell, basis=0):
        r"""Site indices for integer cell coordinates and basis indices, without wrapping."""
        cell, basis = np.asarray(cell), np.asarray(basis)
        if cell.shape[-1:] != (self.dim,):
            raise ValueError(f"Expected cell coordinates of shape (..., {self.dim}).")
        cell = _lattice.integers(cell, cell.shape, "Cell coordinates")
        basis = _lattice.integers(basis, basis.shape, "Basis indices")
        ids = self._grid.indices(cell)
        if np.any(self.cells[ids] != cell) or np.any(
            (basis < 0) | (basis >= self.n_basis)
        ):
            raise ValueError("Cell or basis index outside the lattice.")
        result = ids * self.n_basis + basis
        return int(result) if result.ndim == 0 else result

    def position_index(self, position, *, atol: float = 1e-6):
        r"""Site indices for Cartesian positions within distance `atol` of a unique site."""
        points = np.asarray(position, dtype=float)
        if points.shape[-1:] != (self.dim,):
            raise ValueError(f"Supply positions of shape (..., {self.dim}).")
        if not np.isfinite(atol) or atol < 0 or not np.isfinite(points).all():
            raise ValueError(
                "Supply finite positions and a finite nonnegative tolerance."
            )

        # A Cartesian ball maps to fractional half-widths bounded by the
        # column norms of the inverse. Usually there is at most one candidate
        # cell per basis site, even when resolving the whole lattice at once.
        inverse = np.linalg.inv(self.primitive_vectors)
        if atol * np.linalg.norm(inverse, axis=0).max() < 0.5:
            cells = np.rint((points @ inverse)[..., None, :] - self.basis).astype(
                np.int64
            )
            indices = self._grid.indices(cells)
            candidates = indices * self.n_basis + np.arange(self.n_basis)
            delta = self.positions[candidates] - points[..., None, :]
            matches = np.all(self.cells[indices] == cells, axis=-1) & (
                np.linalg.norm(delta, axis=-1) <= atol
            )
            if np.any(matches.sum(axis=-1) != 1):
                raise ValueError("Each position must match exactly one lattice site.")
            ids = np.sum(candidates * matches, axis=-1)
        else:
            ids = np.empty(points.shape[:-1], dtype=np.int64)
            for index in np.ndindex(ids.shape):
                distance = np.linalg.norm(self.positions - points[index], axis=1)
                matches = np.flatnonzero(distance <= atol)
                if len(matches) != 1:
                    raise ValueError(
                        f"Position {points[index]} matches {len(matches)} lattice sites."
                    )
                ids[index] = matches[0]
        return int(ids) if ids.ndim == 0 else ids

    def translate(self, displacement: tuple[int, ...]) -> np.ndarray:
        r"""Site reached from each site by an integer cell displacement, preserving basis."""
        self._require_periodic()
        delta = _lattice.integers(displacement, (self.dim,), "Displacement")
        cells = self._grid.indices(self.cells + delta)
        return (self.n_basis * cells[:, None] + np.arange(self.n_basis)).ravel()

    def momentum_index(self, k) -> int:
        r"""Index of the nearest grid point in wrapped primitive phases, given Cartesian `k`."""
        self._require_periodic()
        q = self.primitive_vectors @ np.asarray(k, dtype=float)
        return int(np.argmin(np.linalg.norm(_wrap_angle_pi(self.q_grid - q), axis=1)))


@dataclass(frozen=True, eq=False)
class PeriodicLattice:
    """Periodic 1D, 2D (rectangular or Betts-tilted), or $d$-dimensional Bravais lattice with exact BZ grid."""

    name: str
    n_sites: int
    dim: int
    coords: np.ndarray  # (N, dim) integer coordinates
    q_grid: np.ndarray  # (N, dim) BZ momenta in (-π, π]^dim
    q_idx_zero: int
    q_idx_pi: int | None
    q_neg_idx: np.ndarray  # (N,) mapping q -> -q
    smallest_q_indices: tuple[int, ...]
    bond_dirs: np.ndarray  # (n_dirs, dim) directed nearest-neighbor vectors
    pos_bond_dirs: np.ndarray  # (n_pos, dim) positive bond vectors (e.g. +x, +y)
    neighbors: np.ndarray  # (N, n_dirs) destination site for each directed bond
    pos_neighbors: np.ndarray  # (N, n_pos) neighbor for +x (, +y, ...)
    neg_neighbors: np.ndarray  # (N, n_pos) neighbor for -x (, -y, ...)
    F_qr: Array  # (N, N) unitary DFT matrix F[q, j] = exp(-i q · r_j) / sqrt(N)
    is_dimer: bool = False  # True for single-bond 2-site dimer (1 undirected bond)

    @classmethod
    def dimer(cls) -> PeriodicLattice:
        r"""2-site 1D single-bond dimer (1 undirected bond, $q \in \{0, \pi\}$)."""
        coords = np.array([[0], [1]], dtype=np.int64)
        q_grid = np.array([[0.0], [np.pi]], dtype=np.float64)
        pos_bond_dirs = np.array([[1]], dtype=np.int64)
        # Single undirected bond: periodic 1-dir bond d=+1 (wrapping 0->1 and 1->0)
        # gives H_kin = -t (c_1† c_0 + c_0† c_1) with 1 - cos(q·1).
        neighbors = np.array([[1], [0]], dtype=np.int64)
        pos_neighbors = np.array([[1], [0]], dtype=np.int64)
        neg_neighbors = np.array([[1], [0]], dtype=np.int64)
        bond_dirs_1 = np.array([[1]], dtype=np.int64)
        return cls._finalize(
            name="dimer_2",
            coords=coords,
            q_grid=q_grid,
            bond_dirs=bond_dirs_1,
            pos_bond_dirs=pos_bond_dirs,
            neighbors=neighbors,
            pos_neighbors=pos_neighbors,
            neg_neighbors=neg_neighbors,
            is_dimer=True,
        )

    @classmethod
    def chain(cls, n_sites: int) -> PeriodicLattice:
        r"""1D periodic chain of $N$ sites (`n_sites` $\ge 2$; `n_sites=2` is a 1-bond dimer)."""
        if n_sites == 2:
            return cls.dimer()
        if n_sites < 2:
            raise ValueError("Require n_sites >= 2.")
        coords = np.arange(n_sites, dtype=np.int64)[:, None]
        q_vals = _wrap_angle_pi(2.0 * np.pi * np.arange(n_sites, dtype=np.float64) / n_sites)
        q_grid = q_vals[:, None]
        bond_dirs = np.array([[1], [-1]], dtype=np.int64)
        pos_bond_dirs = np.array([[1]], dtype=np.int64)
        idx = np.arange(n_sites, dtype=np.int64)
        p_nb = ((idx + 1) % n_sites)[:, None]
        n_nb = ((idx - 1) % n_sites)[:, None]
        neighbors = np.concatenate([p_nb, n_nb], axis=1)
        return cls._finalize(
            name=f"chain_{n_sites}",
            coords=coords,
            q_grid=q_grid,
            bond_dirs=bond_dirs,
            pos_bond_dirs=pos_bond_dirs,
            neighbors=neighbors,
            pos_neighbors=p_nb,
            neg_neighbors=n_nb,
        )

    @classmethod
    def from_supercell(
        cls,
        T1: tuple[int, int],
        T2: tuple[int, int],
        *,
        name: str | None = None,
    ) -> PeriodicLattice:
        """Construct an arbitrary 2D periodic Bravais cluster from integer supercell vectors."""
        T = np.array([[T1[0], T2[0]], [T1[1], T2[1]]], dtype=np.int64)
        det = int(T[0, 0] * T[1, 1] - T[0, 1] * T[1, 0])
        N = abs(det)
        if N < 2:
            raise ValueError(f"Supercell determinant must satisfy |det| >= 2, got {det}.")
        sign_det = 1 if det > 0 else -1
        # Exact integer adjugate: adj(T) @ T = det * I -> (sign_det * adj(T)) @ T = N * I
        adj = sign_det * np.array([[T[1, 1], -T[0, 1]], [-T[1, 0], T[0, 0]]], dtype=np.int64)

        def canonical_key(rx: int, ry: int) -> tuple[int, int]:
            u0 = int((adj[0, 0] * rx + adj[0, 1] * ry) % N)
            u1 = int((adj[1, 0] * rx + adj[1, 1] * ry) % N)
            return (u0, u1)

        # Enumerate all N distinct sites in a compact integer box around origin
        bound = max(abs(T1[0]) + abs(T2[0]), abs(T1[1]) + abs(T2[1])) + 1
        key_to_site: dict[tuple[int, int], int] = {}
        coords_list: list[tuple[int, int]] = []
        # Sort candidate points by distance from origin so coordinates are clean & canonical
        candidates = [
            (rx, ry)
            for rx in range(-bound, bound + 1)
            for ry in range(-bound, bound + 1)
        ]
        candidates.sort(key=lambda p: (p[0] * p[0] + p[1] * p[1], p[0] < 0, p[1] < 0, p[0], p[1]))
        for rx, ry in candidates:
            k = canonical_key(rx, ry)
            if k not in key_to_site:
                key_to_site[k] = len(coords_list)
                coords_list.append((rx, ry))
                if len(coords_list) == N:
                    break
        if len(coords_list) != N:
            raise RuntimeError(f"Failed to enumerate {N} sites for supercell {T1}, {T2}.")
        coords = np.asarray(coords_list, dtype=np.int64)

        # Build directed nearest-neighbor table for (+x, -x, +y, -y)
        bond_dirs = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=np.int64)
        pos_bond_dirs = np.array([[1, 0], [0, 1]], dtype=np.int64)
        neighbors = np.zeros((N, 4), dtype=np.int64)
        for i in range(N):
            rx, ry = int(coords[i, 0]), int(coords[i, 1])
            for d_idx, (dx, dy) in enumerate(bond_dirs):
                neighbors[i, d_idx] = key_to_site[canonical_key(rx + int(dx), ry + int(dy))]
        pos_neighbors = neighbors[:, [0, 2]]
        neg_neighbors = neighbors[:, [1, 3]]

        # Exact reciprocal momenta q = 2π (T^{-1})^T m = (2π / N) (sign_det * adj(T)^T) m
        # Unique momenta correspond to integer m modulo T^T (i.e. B_int @ m mod N).
        B_int = adj.T  # columns of T^{-T} * N
        q_keys: set[tuple[int, int]] = set()
        q_list: list[np.ndarray] = []
        m_bound = N + 1
        m_cands = [
            (m0, m1)
            for m0 in range(-m_bound, m_bound + 1)
            for m1 in range(-m_bound, m_bound + 1)
        ]
        m_cands.sort(key=lambda p: (p[0] * p[0] + p[1] * p[1], p[0], p[1]))
        for m0, m1 in m_cands:
            num0 = int((B_int[0, 0] * m0 + B_int[0, 1] * m1) % N)
            num1 = int((B_int[1, 0] * m0 + B_int[1, 1] * m1) % N)
            if (num0, num1) not in q_keys:
                q_keys.add((num0, num1))
                q_vec = _wrap_angle_pi(2.0 * np.pi * np.array([num0, num1], dtype=np.float64) / N)
                q_list.append(q_vec)
                if len(q_list) == N:
                    break
        if len(q_list) != N:
            raise RuntimeError(f"Failed to enumerate {N} reciprocal momenta.")
        q_grid = np.asarray(q_list, dtype=np.float64)
        # Canonical ordering: (0,0) first, then by |q|^2, then lexicographically
        order = sorted(
            range(N),
            key=lambda idx: (
                round(float(np.dot(q_grid[idx], q_grid[idx])), 10),
                round(float(q_grid[idx, 0]), 10),
                round(float(q_grid[idx, 1]), 10),
            ),
        )
        q_grid = q_grid[order]
        label = name or f"tilted_{N}_{T1[0]}_{T1[1]}_{T2[0]}_{T2[1]}"
        return cls._finalize(
            name=label,
            coords=coords,
            q_grid=q_grid,
            bond_dirs=bond_dirs,
            pos_bond_dirs=pos_bond_dirs,
            neighbors=neighbors,
            pos_neighbors=pos_neighbors,
            neg_neighbors=neg_neighbors,
        )

    @classmethod
    def square(cls, lx: int, ly: int) -> PeriodicLattice:
        r"""Periodic $L_x \times L_y$ lattice with the row-major order of `hypercube` and `operator.Hubbard.square`."""
        return cls.hypercube((lx, ly), name=f"square_{lx}x{ly}")

    @classmethod
    def hypercube(
        cls,
        shape: tuple[int, ...],
        *,
        name: str | None = None,
    ) -> PeriodicLattice:
        """Arbitrary $d$-dimensional periodic hypercubic lattice (1D, 2D, 3D, ...).

        Orders both real-space sites and reciprocal momenta in row-major (`C`) order
        so `hypercube(shape).dispersion(J, mu)` matches `dispersion_cubic(shape, mu, J)`
        element-for-element.
        """
        dims = tuple(int(L) for L in shape)
        if not dims or any(L < 1 for L in dims):
            raise ValueError(f"Hypercube shape must have positive integer extents, got {shape!r}.")
        N = math.prod(dims)
        if N < 2:
            raise ValueError(f"Hypercube must have at least 2 sites, got shape {shape!r}.")
        d = len(dims)

        # Row-major integer coordinates and wrapped BZ momenta
        grids = np.meshgrid(*[np.arange(L, dtype=np.int64) for L in dims], indexing="ij")
        coords = np.stack([g.ravel() for g in grids], axis=-1)

        q_axes = [_wrap_angle_pi(2.0 * np.pi * np.arange(L, dtype=np.float64) / L) for L in dims]
        q_grids = np.meshgrid(*q_axes, indexing="ij")
        q_grid = np.stack([q.ravel() for q in q_grids], axis=-1)

        # Directed bond vectors: (+e_0, -e_0, +e_1, -e_1, ...)
        pos_bond_dirs = np.eye(d, dtype=np.int64)
        bond_dirs = np.zeros((2 * d, d), dtype=np.int64)
        for axis in range(d):
            bond_dirs[2 * axis, axis] = 1
            bond_dirs[2 * axis + 1, axis] = -1

        # Row-major strides for O(N * d) neighbor table construction
        strides = np.ones(d, dtype=np.int64)
        for axis in range(d - 2, -1, -1):
            strides[axis] = strides[axis + 1] * dims[axis + 1]

        neighbors = np.zeros((N, 2 * d), dtype=np.int64)
        for axis, L in enumerate(dims):
            c_plus = coords.copy()
            c_plus[:, axis] = (c_plus[:, axis] + 1) % L
            neighbors[:, 2 * axis] = c_plus @ strides

            c_minus = coords.copy()
            c_minus[:, axis] = (c_minus[:, axis] - 1) % L
            neighbors[:, 2 * axis + 1] = c_minus @ strides

        pos_neighbors = neighbors[:, 0::2]
        neg_neighbors = neighbors[:, 1::2]
        label = name or ("hypercube_" + "x".join(str(L) for L in dims))
        return cls._finalize(
            name=label,
            coords=coords,
            q_grid=q_grid,
            bond_dirs=bond_dirs,
            pos_bond_dirs=pos_bond_dirs,
            neighbors=neighbors,
            pos_neighbors=pos_neighbors,
            neg_neighbors=neg_neighbors,
        )

    @classmethod
    def tilted_8(cls) -> PeriodicLattice:
        r"""8-site tilted $2\sqrt{2} \times 2\sqrt{2}$ Betts square cluster ($T_1 = (2, 2)$, $T_2 = (2, -2)$; `2101.03495` Fig. 5)."""
        return cls.from_supercell((2, 2), (2, -2), name="tilted_8")

    @classmethod
    def tilted_10(cls) -> PeriodicLattice:
        r"""10-site tilted $\sqrt{10} \times \sqrt{10}$ Betts square cluster ($T_1 = (3, 1)$, $T_2 = (-1, 3)$; closed shell at half filling)."""
        return cls.from_supercell((3, 1), (-1, 3), name="tilted_10")

    @classmethod
    def _finalize(
        cls,
        *,
        name: str,
        coords: np.ndarray,
        q_grid: np.ndarray,
        bond_dirs: np.ndarray,
        pos_bond_dirs: np.ndarray,
        neighbors: np.ndarray,
        pos_neighbors: np.ndarray,
        neg_neighbors: np.ndarray,
        is_dimer: bool = False,
    ) -> PeriodicLattice:
        N, dim = coords.shape
        # Locate q = 0 and q = (π, ..., π)
        norms = np.linalg.norm(q_grid, axis=1)
        q_idx_zero = int(np.argmin(norms))
        if norms[q_idx_zero] > 1e-10:
            raise RuntimeError("Reciprocal grid missing q = 0.")

        pi_vec = np.full(dim, np.pi, dtype=np.float64)
        pi_dists = np.linalg.norm(_wrap_angle_pi(q_grid - pi_vec[None, :]), axis=1)
        q_idx_pi = int(np.argmin(pi_dists)) if float(np.min(pi_dists)) < 1e-10 else None

        # Exact q -> -q permutation
        q_neg_idx = np.zeros(N, dtype=np.int64)
        for i in range(N):
            neg_q = _wrap_angle_pi(-q_grid[i])
            dists = np.linalg.norm(_wrap_angle_pi(q_grid - neg_q[None, :]), axis=1)
            j = int(np.argmin(dists))
            if dists[j] > 1e-10:
                raise RuntimeError(f"Reciprocal grid not inversion symmetric for q={q_grid[i]}.")
            q_neg_idx[i] = j

        # Smallest nonzero |q| shell
        nonzero = [i for i in range(N) if i != q_idx_zero]
        if nonzero:
            min_norm = min(float(norms[i]) for i in nonzero)
            smallest_q = tuple(i for i in nonzero if abs(float(norms[i]) - min_norm) < 1e-8)
        else:
            smallest_q = ()

        # Unitary DFT matrix F[q, j] = exp(-i q · r_j) / sqrt(N)
        phases = q_grid @ coords.T  # (N, N)
        F_np = np.exp(-1j * phases) / math.sqrt(N)
        if float(np.max(np.abs(F_np @ F_np.conj().T - np.eye(N)))) > 1e-11:
            raise RuntimeError(f"Fourier matrix is not unitary for lattice {name}.")

        return cls(
            name=name,
            n_sites=N,
            dim=dim,
            coords=coords,
            q_grid=q_grid,
            q_idx_zero=q_idx_zero,
            q_idx_pi=q_idx_pi,
            q_neg_idx=q_neg_idx,
            smallest_q_indices=smallest_q,
            bond_dirs=bond_dirs,
            pos_bond_dirs=pos_bond_dirs,
            neighbors=neighbors,
            pos_neighbors=pos_neighbors,
            neg_neighbors=neg_neighbors,
            F_qr=jnp.asarray(F_np, dtype=complex),
            is_dimer=is_dimer,
        )

    def peierls_factors(self, A_vec: Array | None = None) -> Array:
        r"""Return $\exp(i A \cdot d)$ for each directed bond $d$, with shape `(n_dirs,)`."""
        return _peierls_factors(self.bond_dirs, A_vec)

    def translation_order(self, displacement: tuple[int, ...]) -> int:
        r"""Least positive $k$ for which $k$ copies of the displacement give a period."""
        p = self.translate(displacement)
        i = 0
        for k in range(1, self.n_sites + 1):
            i = p[i]
            if i == 0:
                return k
        raise ValueError("The translation must be a permutation.")

    def translate(self, displacement: tuple[int, ...]) -> np.ndarray:
        r"""Indices of $r+d$ for every site $r$, including tilted periodic cells."""
        if len(displacement) != self.dim:
            raise ValueError("The displacement must have one component per lattice axis.")
        sites = np.arange(self.n_sites)
        for axis, distance in enumerate(displacement):
            neighbors = self.pos_neighbors if distance >= 0 else self.neg_neighbors
            for _ in range(abs(distance)):
                sites = neighbors[sites, axis]
        return sites

    def edges(self) -> np.ndarray:
        """Distinct undirected nearest-neighbor pairs $i < j$, shape `(n_edges, 2)`.

        Each pair appears once, also where two directed bonds join the same sites
        (a length-two axis); a length-one axis contributes none.
        """
        src = np.repeat(np.arange(self.n_sites), self.pos_neighbors.shape[1])
        pairs = np.sort(np.stack([src, self.pos_neighbors.ravel()], axis=1), axis=1)
        _, first = np.unique(pairs, axis=0, return_index=True)
        pairs = pairs[np.sort(first)]
        return pairs[pairs[:, 0] != pairs[:, 1]]

    def sublattice_signs(self) -> np.ndarray:
        r"""Checkerboard signs $(-1)^{\sum_\alpha r_\alpha}$ of the site coordinates, shape `(N,)`.

        Neighbors have opposite signs everywhere only if `is_bipartite`.
        """
        return 1.0 - 2.0 * (self.coords.sum(axis=1) % 2)

    @property
    def is_bipartite(self) -> bool:
        """Whether `sublattice_signs` alternates across every bond, boundary bonds included."""
        signs = self.sublattice_signs()
        return bool(np.all(signs[self.neighbors] == -signs[:, None]))

    def displaced_hopping(self, displacement: tuple[int, ...], t: float | Array = 1.) -> Array:
        r"""Hermitian hopping along a displacement, including the reverse process.

        For a lattice vector $d$ return $-t\sum_i |i+d\rangle\langle i|$
        plus its adjoint. A half-period displacement counts both bonds at
        their common endpoints. The positive displacement carries $-t$,
        so a complex amplitude and its conjugate specify opposite phases.
        """
        if jnp.ndim(t):
            raise ValueError("Supply a scalar amplitude for a displaced bond.")
        i = jnp.arange(self.n_sites)
        j = jnp.asarray(self.translate(displacement))
        matrix = jnp.zeros((self.n_sites, self.n_sites), dtype=jnp.result_type(t, 1.))
        return matrix.at[j, i].add(-t).at[i, j].add(-jnp.conj(t))

    def adjacency_matrix(self, dtype=jnp.float64, *, double_bonds: bool = True) -> Array:
        """Build `(N, N)` symmetric nearest-neighbor adjacency matrix.

        On an axis of length two the neighbors at $+1$ and $-1$ are the same site.
        By default both bonds count, as in `hopping_matrix` and `dispersion`, giving
        an entry 2 (and a length-one axis a diagonal 2). With `double_bonds=False`
        every pair of `edges` has entry 1.
        """
        N = self.n_sites
        adj = jnp.zeros((N, N), dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        if not double_bonds:
            i, j = self.edges().T
            return adj.at[i, j].set(one).at[j, i].set(one)
        if self.is_dimer:
            return adj.at[1, 0].set(one).at[0, 1].set(one)
        src = jnp.arange(N, dtype=jnp.int32)
        for d_idx in range(self.bond_dirs.shape[0]):
            dst = jnp.asarray(self.neighbors[:, d_idx], dtype=jnp.int32)
            adj = adj.at[dst, src].add(one)
        return adj

    def _forward_hopping(self, t, A_vec):
        t = jnp.asarray(t)
        t = t.astype(jnp.result_type(t, jnp.float64))
        if t.ndim == 0:
            t = jnp.broadcast_to(t, (self.dim,))
        elif t.shape != (len(self.bond_dirs),):
            raise ValueError(
                f"Expected scalar hopping or one value per direction, got {t.shape}."
            )
        elif not self.is_dimer:
            # bond_dirs lists (+x, -x, +y, -y, ...).
            t = (t[::2] + t[1::2].conj()) / 2
        if A_vec is not None:
            t = t * _peierls_factors(self.pos_bond_dirs, A_vec)
        return t

    def hopping_matrix(
        self,
        t: Hopping = 1.0,
        A_vec: Array | None = None,
        dtype=None,
    ) -> Array:
        r"""Hermitian nearest-neighbor hopping in site order.

        A positive step $d$ carries $-t\exp(i A\cdot d)$ and the reverse
        step carries its conjugate. For an array in `bond_dirs` order,
        the forward amplitude is $(t_d+t_{-d}^*)/2$. Each positive step
        counts once per site, except on the single-bond `dimer`.
        """
        amps = _cast_hopping(-self._forward_hopping(t, A_vec), dtype)
        if self.is_dimer:
            return _hermitian(2, 0, 1, amps[0])
        src = np.arange(self.n_sites)[:, None]
        return _hermitian(self.n_sites, src, self.pos_neighbors, amps)

    def dispersion(
        self,
        J: Hopping = 1.0,
        mu: float | Array = 0.0,
        *,
        A_vec: Array | None = None,
    ) -> Array:
        r"""Tight-binding energies in `q_grid` order.

        Each positive direction contributes
        $-2\mathrm{Re}[J_d\exp(i(A-q)\cdot d)]$. For the single-bond
        dimer, real hopping gives $-J\cos q-\mu$. A phase on its only
        bond can be gauged away, giving the levels $-\mu\pm |J|$ in
        increasing order for complex hopping.
        """
        t = self._forward_hopping(J, A_vec)
        if self.is_dimer:
            hop = jnp.abs(t[0]) if jnp.iscomplexobj(t) else t[0]
            return hop * jnp.array([-1, 1]) - jnp.asarray(mu)
        qd = self.q_grid @ self.pos_bond_dirs.T
        band = jnp.asarray(np.cos(qd)) @ t.real
        if jnp.iscomplexobj(t):
            band += jnp.asarray(np.sin(qd)) @ t.imag
        return -2 * band - jnp.asarray(mu)

    def momentum_index(self, q) -> int:
        r"""Index of the point of `self.q_grid` nearest to `q` modulo $2\pi$ per component."""
        return int(np.argmin(np.linalg.norm(_wrap_angle_pi(self.q_grid - np.asarray(q)), axis=1)))

    def momentum_to_real_matrix(self, v_q: Array) -> Array:
        """Convert an inversion-even momentum spectrum $v_q$ to a real symmetric `(N, N)` matrix."""
        F = jnp.asarray(self.F_qr, dtype=jnp.complex128)
        return jnp.real(jnp.einsum("qi,q,qj->ij", F.conj(), v_q, F))

    def real_to_momentum_corr(self, C_ij: Array) -> Array:
        r"""Return the structure factor $\frac{1}{N} \sum_{i, j} \exp\bigl(i q \cdot (r_i - r_j)\bigr) C_{ij}$ of shape `(N,)`."""
        F = jnp.asarray(self.F_qr, dtype=jnp.complex128)
        return jnp.real(jnp.einsum("qi,ij,qj->q", F.conj(), C_ij, F))

    def symmetrize_q(self, arr_q: Array) -> Array:
        """Enforce exact inversion symmetry $f_q = f_{-q}$ along axis 0."""
        idx = jnp.asarray(self.q_neg_idx, dtype=jnp.int32)
        return 0.5 * (arr_q + arr_q[idx])

    def correlation_length(self, S_q: Array, center: int) -> Array:
        r"""Ornstein–Zernike length $\sqrt{S_Q / \bar S - 1}\, / |\delta q|$ of a structure factor that peaks at $Q$.

        `center` is the index of $Q$ in `q_grid`, and $\bar S$ the mean of `S_q` over the grid
        points nearest to $Q$, at the distance $|\delta q|$. The length is zero without a peak.
        """
        steps = self.q_grid[list(self.smallest_q_indices)]
        nearest = np.array([self.momentum_index(self.q_grid[center] + step) for step in steps])
        ratio = S_q[center] / jnp.maximum(jnp.mean(S_q[nearest]), 1e-14)
        return jnp.sqrt(jnp.maximum(ratio - 1.0, 0.0)) / float(np.linalg.norm(steps[0]))


def bipartition(n_sites: int, sources: np.ndarray, targets: np.ndarray) -> np.ndarray | None:
    r"""Signs $\pm 1$ of the sites that alternate along every bond, or `None` if the bonds contain an odd cycle.

    Bond `k` joins the sites `sources[k]` and `targets[k]`. The first site of each connected
    component has sign $+1$. The array is read-only.
    """
    neighbors = [[] for _ in range(n_sites)]
    for i, j in zip(sources, targets, strict=True):
        neighbors[i].append(j)
        neighbors[j].append(i)
    signs = np.zeros(n_sites)
    for root in range(n_sites):
        if signs[root]:
            continue
        signs[root] = 1.0
        stack = [root]
        while stack:
            i = stack.pop()
            for j in neighbors[i]:
                if signs[j] == signs[i]:
                    return None
                if not signs[j]:
                    signs[j] = -signs[i]
                    stack.append(j)
    signs.setflags(write=False)
    return signs


def site_values(lattice: Lattice | PeriodicLattice, values: Coupling) -> Array:
    r"""Expand a real scalar, basis vector or site vector in lattice site order.

    A vector of length `lattice.n_basis` repeats in every unit cell.
    """
    x = jnp.asarray(values)
    if jnp.iscomplexobj(x):
        raise ValueError("Site values must be real.")
    x = x.astype(jnp.result_type(x, 1.0))
    if isinstance(lattice, Lattice) and x.shape == (lattice.n_basis,):
        return x[lattice.basis_index]
    if x.shape not in ((), (lattice.n_sites,)):
        raise ValueError("Expected a scalar, one value per basis site or one per site.")
    return jnp.broadcast_to(x, (lattice.n_sites,))


def coupling_matrix(lattice: Lattice | PeriodicLattice, J: Coupling = 1.0) -> Array:
    r"""Real symmetric couplings between distinct sites.

    Each path contributes $+wJ$ to a pair. For a `Lattice`, strengths follow
    the same cell, shell and bond conventions as `Lattice.edge_values`.
    For a `PeriodicLattice`, opposite directions are
    averaged. The diagonal is zero.
    """
    J = jnp.asarray(J)
    if jnp.iscomplexobj(J):
        raise ValueError("Pair couplings must be real.")
    matrix = -lattice.hopping_matrix(t=J)
    return matrix.at[jnp.diag_indices(lattice.n_sites)].set(0)


def laplacian(lattice: Lattice | PeriodicLattice, coupling: Coupling = 1.0) -> Array:
    r"""Weighted Laplacian $L$ with $x^T L x=\sum_{i<j} K_{ij}(x_i-x_j)^2$."""
    K = coupling_matrix(lattice, coupling)
    return jnp.diag(K.sum(axis=1)) - K


def power_law_coupling(
    positions: Lattice | Array | np.ndarray,
    exponent: float | Array = 3.0,
    strength: float | Array = 1.0,
    *,
    cutoff: float | None = None,
    dtype=None,
) -> Array:
    r"""Pairwise power-law interaction matrix $K_{ij} = J / \|\mathbf{r}_i - \mathbf{r}_j\|^\alpha$ with zero diagonal.

    Parameters
    ----------
    positions : Lattice or Array
        Open `Lattice` (all axes non-periodic, using `positions.positions`) or
        real coordinates of shape `(N,)` in 1D or `(..., N, dim)` in `dim`
        spatial dimensions.
    exponent : float or Array
        Power-law decay exponent $\alpha$ (for example `3.0` for dipolar or
        `6.0` for van der Waals interactions).
    strength : float or Array
        Overall real prefactor $J$, broadcastable with any leading batch axes.
    cutoff : float, optional
        Positive Euclidean distance cutoff; pairs with $r_{ij} > \mathrm{cutoff}$
        are set to zero.
    dtype : dtype, optional
        Floating output dtype; defaults to the promoted real dtype of the inputs.

    Returns
    -------
    Array
        Real symmetric matrix of shape `(..., N, N)` with zero diagonal.
    """
    if isinstance(positions, Lattice):
        if positions.pbc.any():
            raise ValueError(
                "power_law_coupling uses open Euclidean distances and requires all lattice axes to be open."
            )
        coords = jnp.asarray(positions.positions)
    else:
        coords = jnp.asarray(positions)
        if jnp.iscomplexobj(coords):
            raise ValueError("Site positions must be real.")
        if coords.ndim == 0:
            raise ValueError("Expected 1D positions (N,) or coordinates (..., N, dim).")
        if coords.ndim == 1:
            coords = coords[:, None]
        elif coords.shape[-1] == 0:
            raise ValueError("Spatial dimension must be positive.")

    alpha = jnp.asarray(exponent)
    scale = jnp.asarray(strength)
    if jnp.iscomplexobj(alpha) or jnp.iscomplexobj(scale):
        raise ValueError("Exponent and strength must be real.")

    out_dtype = jnp.result_type(coords, alpha, scale, 1.0) if dtype is None else dtype
    if not jnp.issubdtype(out_dtype, jnp.floating):
        raise ValueError("Power-law couplings require a real floating dtype.")

    coords = coords.astype(out_dtype)
    alpha = alpha.astype(out_dtype)
    scale = scale.astype(out_dtype)

    n = coords.shape[-2]
    diff = coords[..., :, None, :] - coords[..., None, :, :]
    dist_sq = jnp.sum(diff * diff, axis=-1)
    eye = jnp.eye(n, dtype=bool)
    safe_sq = jnp.where(eye, jnp.asarray(1.0, dtype=out_dtype), dist_sq)
    dist = jnp.sqrt(safe_sq)
    mask = ~eye
    if cutoff is not None:
        cut = jnp.asarray(cutoff)
        if jnp.iscomplexobj(cut) or cut.ndim != 0:
            raise ValueError("Distance cutoff must be a real scalar.")
        if not isinstance(cut, jax.core.Tracer) and not (float(cut) > 0.0):
            raise ValueError("Distance cutoff must be positive.")
        mask = mask & (dist <= cut.astype(out_dtype))
    values = scale[..., None, None] * (dist ** (-alpha[..., None, None]))
    return jnp.where(mask, values, jnp.asarray(0.0, dtype=out_dtype))


def dispersion_cubic(
    shape: tuple[int, ...],
    mu: float = 0.0,
    J: float = 1.0,
    *,
    double_bonds: bool = True,
    dtype=jnp.float64,
) -> Array:
    r"""Non-interacting $d$-dimensional hypercubic dispersion $\varepsilon_k = -2 J \sum_{\alpha=1}^{d} \cos(2\pi k_\alpha / N_\alpha) - \mu$.

    The formula counts the neighbors at $+1$ and $-1$ separately on every axis. With
    `double_bonds=False` an axis of length two has the single bond $-J \cos k_\alpha$ and
    an axis of length one none, as in `rectangular_hopping(shape, J, pbc=True)`.
    """
    eps = np.full(shape, -mu, dtype=np.float64)
    for axis, L in enumerate(shape):
        k_axis = 2.0 * np.pi * np.arange(L) / L
        view = [1] * len(shape)
        view[axis] = L
        bonds = 2.0 if double_bonds else min(L - 1.0, 2.0)
        eps = eps - bonds * J * np.cos(k_axis).reshape(view)
    return jnp.asarray(eps.ravel(), dtype=dtype)


def circulant_matrix(kernel: Array) -> Array:
    r"""Expand a translation-invariant real-space kernel $f(\mathbf{r})$ into the matrix $f(\mathbf{r}_i - \mathbf{r}_j)$.

    `kernel` has one axis per lattice direction in FFT order, the layout returned by
    `jnp.fft.ifftn`. Sites of the `(N, N)` result are indexed row-major.
    """
    coords = jnp.indices(kernel.shape).reshape(kernel.ndim, -1)
    return kernel[tuple(coords[:, :, None] - coords[:, None, :])]


def chain_branch_sqrt(z: Array | complex | float, J: float | Array = 1.0) -> Array:
    r"""Branch square root $s(z) = \sqrt{z - 2J}\sqrt{z + 2J}$ of the infinite chain $\omega(k) = -2J\cos k$.

    It gives the Green's function between sites a distance $r$ apart,

    $$
    G_r(z) = \int_{-\pi}^{\pi}\frac{dk}{2\pi}\frac{e^{ikr}}{z + 2J\cos k}
    = \frac{1}{s(z)}\left(\frac{s(z) - z}{2J}\right)^{|r|},
    $$

    analytic off the cut $[-2J, 2J]$. A real `z` is evaluated at $z + i0^+$, the retarded
    side. The continuation through the cut to the second Riemann sheet has $s \to -s$.
    """
    z = jnp.asarray(z) + 0j
    return jnp.sqrt(z - 2.0 * J) * jnp.sqrt(z + 2.0 * J)


def chain_decay_ratio(z: Array | complex, root: Array | complex, J: float | Array = 1.0) -> Array:
    r"""Ratio $y = (s - z)/2J$ of the Green's functions $G_{r+1}/G_r$ of the infinite chain, for a given root $s$.

    `root` is either square root of $z^2 - 4J^2$, on the first sheet `chain_branch_sqrt`, where $|y| < 1$. The ratio is
    evaluated as $-2J/(z + s)$ where $s - z$ cancels.
    """
    outer, inner = z + root, z - root
    large = jnp.abs(outer) >= jnp.abs(inner)
    return jnp.where(large, -2.0 * J / jnp.where(large, outer, 1.0), -inner / (2.0 * J))


def open_chain_hopping(N: int, t: float | Array = 1.0, *, dtype=jnp.float64) -> Array:
    r"""Build the `(N, N)` open-boundary tridiagonal nearest-neighbor hopping matrix with $-t$ on the $\pm 1$ diagonals."""
    if N < 1:
        raise ValueError(f"Require N >= 1, got {N}.")
    if N == 1:
        return jnp.zeros((1, 1), dtype=dtype)
    off = jnp.full((N - 1,), -jnp.asarray(t, dtype=dtype), dtype=dtype)
    return jnp.diag(off, k=1) + jnp.diag(off, k=-1)


def twist_vector(periods, indices, order: int) -> np.ndarray:
    r"""Uniform Peierls vector for a mesh of twisted boundary conditions.

    With integer primitive periods as rows of $P$, solve
    $P A = 2\pi k/m$, where `indices` is the integer vector $k$
    and `order` is $m$. Compute the numerator of $|\det P|P^{-1}k$
    in integers before multiplying by the common phase. This preserves
    equal and opposite components exactly, so the resulting hopping
    has the same site permutations on different machines.
    """
    p, k = np.asarray(periods), np.asarray(indices)
    if (p.ndim != 2 or not p.size or p.shape[0] != p.shape[1] or k.shape != p.shape[:1]
            or not np.issubdtype(p.dtype, np.integer) or not np.issubdtype(k.dtype, np.integer)
            or not isinstance(order, (int, np.integer)) or order < 1):
        raise ValueError("Provide a square integer period matrix, integer indices and a positive order.")
    size = int(round(abs(np.linalg.det(p))))
    if not size:
        raise ValueError("The period vectors must be linearly independent.")
    target = k.astype(np.int64) * size
    numerators = np.rint(np.linalg.solve(p, target)).astype(np.int64)
    if not np.array_equal(p @ numerators, target):
        raise ArithmeticError("Could not recover integer reciprocal coordinates.")
    return numerators * (2*np.pi / (order*size))


def rectangular_hopping(
    shape: tuple[int, ...],
    t: float | Array = 1.0,
    *,
    pbc: bool | tuple[bool, ...] = False,
    double_bonds: bool = False,
    dtype=jnp.float64,
) -> Array:
    r"""Nearest-neighbor hopping $-t$ on an $L_1 \times \cdots \times L_d$ grid with a boundary condition per axis.

    Sites are indexed row-major (`x * Ly + y` in 2D). `pbc` is one flag for all axes or one
    per axis, so `pbc=(False, True)` is a cylinder open along the first axis. A periodic
    axis of length two has one bond, or with `double_bonds=True` two (hopping $-2t$, as in
    `PeriodicLattice.hypercube(shape).hopping_matrix(t)`). An axis of length one has none.
    """
    periodic = (pbc,) * len(shape) if isinstance(pbc, bool) else tuple(pbc)
    if len(periodic) != len(shape):
        raise ValueError(f"Require one boundary flag per axis, got {periodic} for shape {shape}.")
    N = math.prod(shape)
    H = jnp.zeros((N, N), dtype=dtype)
    for axis, (L, wrap) in enumerate(zip(shape, periodic)):
        h = open_chain_hopping(L, t, dtype=dtype)
        if wrap and (L > 2 or (L == 2 and double_bonds)):
            h = h.at[0, L - 1].add(h[0, 1]).at[L - 1, 0].add(h[0, 1])
        before = jnp.eye(math.prod(shape[:axis]), dtype=dtype)
        after = jnp.eye(math.prod(shape[axis + 1 :]), dtype=dtype)
        H = H + jnp.kron(jnp.kron(before, h), after)
    return H


def even_folded_chain_hopping(L: int, t: float | Array = 1.0, *, dtype=jnp.float64) -> Array:
    r"""Build the `(L + 1, L + 1)` even-parity folded bath hopping matrix ($h_{0, 1} = -\sqrt{2}\,t$, $h_{l, l+1} = -t$)."""
    if L < 0:
        raise ValueError(f"Require L >= 0, got {L}.")
    if L == 0:
        return jnp.zeros((1, 1), dtype=dtype)
    t_arr = jnp.asarray(t, dtype=dtype)
    off = jnp.full((L,), -t_arr, dtype=dtype).at[0].set(-math.sqrt(2.0) * t_arr)
    return jnp.diag(off, k=1) + jnp.diag(off, k=-1)


def two_lead_hopping(
    L_lead: int,
    t: float | Array = 1.0,
    *,
    mu_L: float | Array = 0.0,
    mu_R: float | Array = 0.0,
    folded: bool = False,
    t_direct: float | Array = 0.0,
    dtype=jnp.float64,
) -> Array:
    r"""Build the `(2 * L_lead, 2 * L_lead)` two-lead open-chain hopping matrix.

    Left lead occupies sites `0 .. L_lead - 1` (onsite shift $-\mu_L$, contact at
    `L_lead - 1`); right lead occupies `L_lead .. 2 * L_lead - 1` (onsite shift
    $-\mu_R$, contact at `L_lead`). When `folded=True` and `L_lead >= 2`, uses
    `even_folded_chain_hopping` mirrored onto the contact sites. Optional
    `t_direct` adds a direct bridge $-t_{\mathrm{direct}}$ between `L_lead - 1`
    and `L_lead`.
    """
    if L_lead < 1:
        raise ValueError(f"Require L_lead >= 1, got {L_lead}.")
    if folded and L_lead >= 2:
        h_R = even_folded_chain_hopping(L_lead - 1, t=t, dtype=dtype)
        h_L = h_R[::-1, ::-1]
    else:
        h_single = open_chain_hopping(L_lead, t=t, dtype=dtype)
        h_L = h_single
        h_R = h_single
    eye_L = jnp.eye(L_lead, dtype=dtype)
    zeros_L = jnp.zeros((L_lead, L_lead), dtype=dtype)
    h = jnp.block(
        [
            [h_L - jnp.asarray(mu_L, dtype=dtype) * eye_L, zeros_L],
            [zeros_L, h_R - jnp.asarray(mu_R, dtype=dtype) * eye_L],
        ]
    )
    if not isinstance(t_direct, (int, float)) or t_direct != 0.0:
        j_L, j_R = L_lead - 1, L_lead
        td = jnp.asarray(t_direct, dtype=dtype)
        h = h.at[j_L, j_R].set(-td).at[j_R, j_L].set(-td)
    return h


def square_disk_cover(radius: float, *, subdivisions: int = 32) -> Iterator[np.ndarray]:
    r"""Cover the square-lattice windows cut out by a disk with unknown centre.

    Every open or closed disk of the given radius has a representative, up
    to translation, reflection and interchange of axes.
    The cover can include additional subsets. Thus a uniform bound on the
    cover holds for every centre, while its extrema need not be attained.

    Parameters
    ----------
    radius : float
        Disk radius in lattice units, a positive multiple of 1/2.
    subdivisions : int
        Split each side of the half-unit square into this many parts.
        Larger values reduce the number of ambiguous sites in a box.
        The enumeration is exponential in the number of such sites.

    Yields
    ------
    numpy.ndarray
        One integer coordinate pair per site, in lexicographic order.
        Each distinct list is returned once.

    Notes
    -----
    Reduce the centre to $0\le y\le x\le 1/2$. For a box of candidate
    centres the nearest and furthest points from any site are corners.
    Include every subset of sites whose squared distances straddle the
    threshold. All comparisons use integer coordinates. The origin is
    treated separately to avoid an artificial multiplicity of ties.
    """
    if not all(v == int(v) and v > 0 for v in (2 * radius, subdivisions)):
        raise ValueError("Provide a positive multiple of 1/2 and a positive number of subdivisions.")
    diameter, n = int(2 * radius), int(subdivisions)
    r = (diameter + 1) // 2
    if 8 * n**2 * (r + 1)**2 > np.iinfo(np.int64).max:
        raise ValueError("The scaled squared distances must fit in int64.")
    sites = np.mgrid[-r : r + 1, -r : r + 1].reshape(2, -1).T.astype(np.int64)
    squared = 4 * (sites**2).sum(axis=1)
    boundary = squared == diameter**2
    # For |p| = radius and x > 0, inclusion is decided by
    # 2 p · (x,y) - x² - y². Test p · (1,t) at t = 0 and 1.
    inside = boundary & (sites[:, 0] >= 1) & (sites.sum(axis=1) >= 1)
    outside = boundary & (sites[:, 0] <= 0) & (sites.sum(axis=1) <= 0)
    seen = set()
    for mask in (squared < diameter**2, squared <= diameter**2):
        if mask.tobytes() not in seen:
            seen.add(mask.tobytes())
            yield sites[mask]
    for i in range(n):
        for j in range(i + 1):
            p = 2 * n * sites - np.array([i, j])
            nearest = ((p - (sites > 0)) ** 2).sum(axis=1)
            furthest = ((p - (sites <= 0)) ** 2).sum(axis=1)
            mask = (furthest < (n * diameter) ** 2) | inside
            possible = (nearest <= (n * diameter) ** 2) & ~outside
            unknown = np.flatnonzero(possible & ~mask)
            for selection in _itertools_product((False, True), repeat=len(unknown)):
                mask[unknown] = selection
                key = mask.tobytes()
                if key not in seen:
                    seen.add(key)
                    yield sites[mask]


def _translation_inverse_perms(lattice: PeriodicLattice) -> np.ndarray:
    r"""Return `(N, N)` integer table `inv_perm[a, i]` such that $(P_a v)_i = v_{\mathrm{inv\_perm}[a, i]}$.

    Uses `lattice.F_qr`, `lattice.q_grid`, and `lattice.coords` so it works identically on
    1D chains, 2D rectangular/Betts tilted supercells, and arbitrary $d$-D hypercubes.
    """
    N = lattice.n_sites
    F = np.asarray(lattice.F_qr, dtype=np.complex128)  # F[q, j] = exp(-i q · r_j) / sqrt(N)
    # P^{(a)}_{i, j} = (F^\dagger diag(exp(-i q · r_a)) F)_{i, j} = delta(r_i, r_j + r_a mod T)
    phases = np.exp(-1j * (lattice.q_grid @ lattice.coords.T))  # (N_q, N_a)
    inv_perm = np.zeros((N, N), dtype=np.int32)
    for a in range(N):
        P_a = (F.conj().T * phases[:, a][None, :]) @ F
        # Column j has a 1 at i = pi_a(j); row i has a 1 at j = pi_a^{-1}(i).
        inv_perm[a] = np.argmax(P_a.real, axis=1).astype(np.int32)
    return inv_perm


def _deduplicate_perms(perms_list: list[np.ndarray]) -> np.ndarray:
    """Return unique permutation rows in order, keeping the identity row first if present."""
    seen: set[tuple[int, ...]] = set()
    unique: list[np.ndarray] = []
    n = int(perms_list[0].shape[0])
    ident = tuple(range(n))
    for p in perms_list:
        key = tuple(int(x) for x in p)
        if key not in seen:
            seen.add(key)
            unique.append(np.asarray(p, dtype=np.int32))
    # Place identity first if present
    for idx, p in enumerate(unique):
        if tuple(int(x) for x in p) == ident:
            if idx != 0:
                unique[0], unique[idx] = unique[idx], unique[0]
            break
    return np.stack(unique, axis=0)


def translation_perms(lattice: PeriodicLattice | Lattice) -> Array:
    r"""Return translation inverse-permutations with shape `(n_cells, n_sites)`.

    Row `a` satisfies $(P_a v)_i = v_{\mathrm{perms}[a, i]}$ for lattice shift
    $\mathbf{r}_a$. For `PeriodicLattice`, `n_cells == n_sites`.
    """
    if isinstance(lattice, Lattice):
        lattice._require_periodic()
        perms = np.empty((lattice.n_cells, lattice.n_sites), dtype=np.int32)
        for cell, displacement in enumerate(lattice.cells):
            perms[cell] = lattice.translate(tuple(-displacement))
        return jnp.asarray(perms)
    return jnp.asarray(_translation_inverse_perms(lattice), dtype=jnp.int32)


def _point_group_inverse_perms(lattice: PeriodicLattice) -> np.ndarray:
    r"""Enumerate all exact orthogonal integer point-group inverse permutations of `lattice`."""
    n = lattice.n_sites
    d = lattice.dim
    coords = np.asarray(lattice.coords, dtype=np.float64)
    q_grid = np.asarray(lattice.q_grid, dtype=np.float64)
    adj = np.asarray(lattice.adjacency_matrix(), dtype=np.float64)

    # Precompute E[j, q] = exp(-i q · r_j) / sqrt(N); E @ E^\dagger = I_N.
    E = np.exp(-1j * (coords @ q_grid.T)) / math.sqrt(n)  # (N, N)
    E_H = E.conj().T  # (N, N)

    pg_perms: list[np.ndarray] = [np.arange(n, dtype=np.int32)]
    if d <= 3:
        for perm in _itertools_permutations(range(d)):
            for signs in _itertools_product((-1, 1), repeat=d):
                R = np.zeros((d, d), dtype=np.float64)
                for row_i, (col_j, sgn) in enumerate(zip(perm, signs, strict=True)):
                    R[row_i, col_j] = float(sgn)
                r_rot = coords @ R.T  # (N, d)
                E_rot = np.exp(-1j * (r_rot @ q_grid.T)) / math.sqrt(n)
                # Overlap M[j, i] = (1/N) sum_q exp(-i q · (R r_j - r_i))
                M = (E_rot @ E_H).real
                dst = np.argmax(M, axis=1)
                scores = M[np.arange(n), dst]
                if not np.all(scores > 1.0 - 1.0e-7):
                    continue
                if len(set(int(x) for x in dst)) != n:
                    continue
                inv_p = np.empty(n, dtype=np.int32)
                inv_p[dst] = np.arange(n, dtype=np.int32)
                # Verify exact lattice bond preservation P_R A P_R^T == A
                if not np.allclose(adj[inv_p[:, None], inv_p[None, :]], adj, atol=1.0e-8):
                    continue
                pg_perms.append(inv_p)
    return _deduplicate_perms(pg_perms)


def space_group_perms(
    lattice: PeriodicLattice,
    *,
    point_group: bool = True,
) -> Array:
    r"""Return the faithful space-group site inverse-permutation table `(Q, N)` for `lattice`.

    Combines all $N$ lattice translations $T_{\mathbf{r}}$ with all exact lattice-preserving
    point-group operations ($D_1$ in 1D, $D_4$/$D_2$ in 2D, $O_h$ subgroups in 3D, including
    Betts-tilted supercells such as `tilted_8` and `tilted_10`). Set `point_group=False`
    to return translations only.
    """
    trans = _translation_inverse_perms(lattice)
    if not point_group:
        return jnp.asarray(_deduplicate_perms(list(trans)), dtype=jnp.int32)
    pg = _point_group_inverse_perms(lattice)
    composed = [p[t] for t in trans for p in pg]
    return jnp.asarray(_deduplicate_perms(composed), dtype=jnp.int32)


def space_group_irrep(
    Lx: int,
    Ly: int,
    *,
    irrep: str = "A1",
    kx: int = 0,
    ky: int = 0,
    point_group: bool = True,
) -> tuple[Array, Array]:
    r"""Build `(perms, weights)` for a 2D periodic lattice space-group irrep $(T_{\mathbf{r}} \times D_4 \text{ or } D_2)$.

    Supports $D_4$ 1D irreps (`"A1"`, `"A2"`, `"B1"`, `"B2"`) when `Lx == Ly` and
    $D_2$ 1D irreps (`"A1"`, `"A2"`, `"B1"`, `"B2"`) when `Lx != Ly` (with
    $k_x, k_y \in \{0, L/2\}$ for non-trivial point-group stars).
    """
    N = Lx * Ly
    if point_group and Lx == Ly:
        pg_ops = [
            (lambda x, y: (x, y), {"A1": 1.0, "A2": 1.0, "B1": 1.0, "B2": 1.0}),
            (lambda x, y: ((-y) % Lx, x), {"A1": 1.0, "A2": 1.0, "B1": -1.0, "B2": -1.0}),
            (lambda x, y: ((-x) % Lx, (-y) % Ly), {"A1": 1.0, "A2": 1.0, "B1": 1.0, "B2": 1.0}),
            (lambda x, y: (y, (-x) % Ly), {"A1": 1.0, "A2": 1.0, "B1": -1.0, "B2": -1.0}),
            (lambda x, y: (x, (-y) % Ly), {"A1": 1.0, "A2": -1.0, "B1": 1.0, "B2": -1.0}),
            (lambda x, y: ((-x) % Lx, y), {"A1": 1.0, "A2": -1.0, "B1": 1.0, "B2": -1.0}),
            (lambda x, y: (y, x), {"A1": 1.0, "A2": -1.0, "B1": -1.0, "B2": 1.0}),
            (lambda x, y: ((-y) % Lx, (-x) % Ly), {"A1": 1.0, "A2": -1.0, "B1": -1.0, "B2": 1.0}),
        ]
    elif point_group:
        pg_ops = [
            (lambda x, y: (x, y), {"A1": 1.0, "A2": 1.0, "B1": 1.0, "B2": 1.0}),
            (lambda x, y: ((-x) % Lx, (-y) % Ly), {"A1": 1.0, "A2": 1.0, "B1": -1.0, "B2": -1.0}),
            (lambda x, y: (x, (-y) % Ly), {"A1": 1.0, "A2": -1.0, "B1": 1.0, "B2": -1.0}),
            (lambda x, y: ((-x) % Lx, y), {"A1": 1.0, "A2": -1.0, "B1": -1.0, "B2": 1.0}),
        ]
    else:
        pg_ops = [(lambda x, y: (x, y), {"A1": 1.0, "A2": 1.0, "B1": 1.0, "B2": 1.0})]

    if irrep not in pg_ops[0][1]:
        raise ValueError(f"Unknown irrep {irrep!r}; expected one of 'A1', 'A2', 'B1', 'B2'.")

    # Deduplicate permutations while accumulating their character weights
    perm_map: dict[tuple[int, ...], complex] = {}
    total_g = Lx * Ly * len(pg_ops)
    for rx in range(Lx):
        for ry in range(Ly):
            t_char = complex(
                math.cos(2.0 * math.pi * (kx * rx / Lx + ky * ry / Ly)),
                math.sin(2.0 * math.pi * (kx * rx / Lx + ky * ry / Ly)),
            )
            for pg_fn, chars in pg_ops:
                chi_pg = chars[irrep]
                # Inverse permutation inv_p[dst] = src so U_rot[dst] = U[inv_p[dst]] represents g |U>
                inv_p = [0] * N
                for x in range(Lx):
                    for y in range(Ly):
                        gx, gy = pg_fn(x, y)
                        dx, dy = (gx + rx) % Lx, (gy + ry) % Ly
                        inv_p[dx * Ly + dy] = x * Ly + y
                key = tuple(inv_p)
                perm_map[key] = perm_map.get(key, 0.0 + 0.0j) + (t_char * chi_pg) / float(total_g)

    perms_arr = np.asarray(list(perm_map.keys()), dtype=np.int32)
    weights_raw = np.asarray(list(perm_map.values()), dtype=np.complex128)
    if np.max(np.abs(weights_raw.imag)) < 1e-13:
        weights_out = jnp.asarray(weights_raw.real, dtype=jnp.float64)
    else:
        weights_out = jnp.asarray(weights_raw, dtype=jnp.complex128)
    return jnp.asarray(perms_arr, dtype=jnp.int32), weights_out


__all__ = [
    "chain_branch_sqrt",
    "chain_decay_ratio",
    "Lattice",
    "PeriodicLattice",
    "bipartition",
    "circulant_matrix",
    "coupling_matrix",
    "dispersion_cubic",
    "even_folded_chain_hopping",
    "laplacian",
    "open_chain_hopping",
    "power_law_coupling",
    "rectangular_hopping",
    "site_values",
    "space_group_irrep",
    "space_group_perms",
    "translation_perms",
    "twist_vector",
    "two_lead_hopping",
    "square_disk_cover",
]
