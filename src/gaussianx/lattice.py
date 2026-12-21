"""Layer-0 lattice geometries, Bravais reciprocal grids, and tight-binding hoppings.

Provides:

- `Lattice`: arbitrary primitive vectors, multi-site unit cells,
  open/mixed/periodic boundaries, automatic neighbor shells or colored custom bonds,
  real-space hopping, and site lookup. Fully periodic instances also provide tilted
  supercells, Bloch hopping matrices, band energies, and translation permutations.
- `PeriodicLattice`: periodic 1D, 2D (rectangular or Betts-tilted supercell), and
  arbitrary $d$-dimensional hypercubic Bravais lattices with exact unitary DFT matrices,
  inversion symmetry tables, bond lists, sublattice signs, adjacency matrices,
  Peierls-dressed hopping matrices, and tight-binding dispersions.
- `square_disk_cover`: a finite cover of disk-shaped observation regions on a square lattice.
- `dispersion_cubic`: $d$-dimensional hypercubic tight-binding dispersion.
- `chain_branch_sqrt`: branch square root of the infinite-chain Green's function.
- `open_chain_hopping`: 1D open-boundary tridiagonal hopping matrix.
- `rectangular_hopping`: open, cylindrical, or periodic hopping on a rectangular grid.
- `even_folded_chain_hopping`: even-parity folded $(L + 1)$-site impurity-bath hopping.
- `translation_perms`, `square_d4_perms`, `space_group_perms`: site inverse-permutation tables of
  lattice translations, point groups and space groups; `space_group_irrep` adds the characters of
  a 2D space-group irrep.

Layer-0 purity: imports only stdlib, `numpy`, and `jax`.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, replace
from itertools import permutations as _itertools_permutations
from itertools import product as _itertools_product
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array


def _wrap_angle_pi(q: np.ndarray) -> np.ndarray:
    r"""Wrap momentum components into $(-\pi, \pi]$."""
    out = (q + np.pi) % (2.0 * np.pi) - np.pi
    out = np.where(np.isclose(out, -np.pi, atol=1e-12), np.pi, out)
    out = np.where(np.isclose(out, 0.0, atol=1e-12), 0.0, out)
    return out


def _integer_supercell(supercell, dim: int) -> np.ndarray:
    raw = np.asarray(supercell)
    if raw.shape == (dim,):
        raw = np.diag(raw)
    if raw.shape != (dim, dim) or not np.all(np.isfinite(raw)) or not np.all(raw == np.rint(raw)):
        raise ValueError(f"The supercell must be {dim} integer periods or a ({dim}, {dim}) integer matrix.")
    return np.asarray(np.rint(raw), dtype=np.int64)


def _quotient_data(supercell: np.ndarray) -> tuple[int, np.ndarray]:
    size = int(round(abs(np.linalg.det(supercell))))
    if size == 0:
        raise ValueError("The supercell vectors must be linearly independent.")
    adjugate = np.rint(size * np.linalg.inv(supercell)).astype(np.int64)
    if not np.array_equal(supercell @ adjugate, size * np.eye(supercell.shape[0], dtype=np.int64)):
        raise ArithmeticError("Could not construct the exact integer supercell adjugate.")
    return size, adjugate


def _quotient_key(coords: np.ndarray, adjugate: np.ndarray, size: int) -> np.ndarray:
    return np.asarray(coords @ adjugate, dtype=np.int64) % size


def _quotient_cells(supercell: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dim = supercell.shape[0]
    size, adjugate = _quotient_data(supercell)
    if np.array_equal(supercell, np.diag(np.diag(supercell))) and np.all(np.diag(supercell) > 0):
        cells = np.asarray(
            list(_itertools_product(*(range(int(L)) for L in np.diag(supercell)))),
            dtype=np.int64,
        ).reshape(size, dim)
        return cells, _quotient_key(cells, adjugate, size), adjugate
    bound = int(np.sum(np.abs(supercell)))
    candidates = np.asarray(
        list(_itertools_product(range(-bound, bound + 1), repeat=dim)), dtype=np.int64
    )
    candidates = sorted(candidates, key=lambda r: (int(r @ r), tuple(int(x) for x in r)))
    keys = _quotient_key(np.asarray(candidates), adjugate, size)
    seen: set[tuple[int, ...]] = set()
    cells: list[np.ndarray] = []
    cell_keys: list[tuple[int, ...]] = []
    for coord, key in zip(candidates, keys, strict=True):
        key_tuple = tuple(int(x) for x in key)
        if key_tuple not in seen:
            seen.add(key_tuple)
            cells.append(np.asarray(coord, dtype=np.int64))
            cell_keys.append(key_tuple)
            if len(cells) == size:
                break
    if len(cells) != size:
        raise RuntimeError(f"Failed to enumerate {size} supercell sites.")
    return np.asarray(cells, dtype=np.int64), np.asarray(cell_keys, dtype=np.int64), adjugate


def _reciprocal_grid(supercell: np.ndarray) -> np.ndarray:
    dim = supercell.shape[0]
    size, adjugate = _quotient_data(supercell)
    bound = int(np.sum(np.abs(supercell)))
    candidates = np.asarray(
        list(_itertools_product(range(-bound, bound + 1), repeat=dim)), dtype=np.int64
    )
    keys = _quotient_key(candidates, adjugate, size)
    seen: set[tuple[int, ...]] = set()
    momenta: list[np.ndarray] = []
    for key in keys:
        key_tuple = tuple(int(x) for x in key)
        if key_tuple not in seen:
            seen.add(key_tuple)
            momenta.append(_wrap_angle_pi(2.0 * np.pi * np.asarray(key, dtype=np.float64) / size))
            if len(momenta) == size:
                break
    if len(momenta) != size:
        raise RuntimeError(f"Failed to enumerate {size} reciprocal momenta.")
    return np.asarray(momenta, dtype=np.float64)


def _automatic_bonds(
    primitive: np.ndarray,
    basis: np.ndarray,
    max_neighbor_order: int,
    distance_atol: float,
) -> tuple[list[tuple[int, int, tuple[int, ...]]], np.ndarray]:
    if max_neighbor_order < 1:
        raise ValueError("The maximum neighbor order must be positive.")
    dim = primitive.shape[0]
    n_basis = basis.shape[0]
    candidates: dict[tuple[int, int, tuple[int, ...]], float] = {}
    for source in range(n_basis):
        for target in range(n_basis):
            for offset in _itertools_product(range(-max_neighbor_order, max_neighbor_order + 1), repeat=dim):
                if source == target and not any(offset):
                    continue
                bond = (source, target, tuple(int(x) for x in offset))
                reverse = (target, source, tuple(-int(x) for x in offset))
                if reverse < bond:
                    continue
                fractional = np.asarray(offset) + basis[target] - basis[source]
                candidates[bond] = float(np.linalg.norm(fractional @ primitive))
    distances = sorted(candidates.values())
    shells: list[float] = []
    for distance in distances:
        if not shells or abs(distance - shells[-1]) > distance_atol:
            shells.append(distance)
        if len(shells) == max_neighbor_order:
            break
    if not shells:
        raise ValueError("Could not find any neighbor bonds in this unit cell.")
    cutoff = shells[-1]
    selected = [(bond, distance) for bond, distance in candidates.items() if distance <= cutoff + distance_atol]
    selected.sort(key=lambda item: (item[1], item[0]))
    bonds = [bond for bond, _ in selected]
    colors = np.asarray(
        [next(i for i, shell in enumerate(shells) if abs(distance - shell) <= distance_atol) for _, distance in selected],
        dtype=np.int64,
    )
    return bonds, colors


@dataclass(frozen=True, eq=False)
class Lattice:
    r"""A lattice with an arbitrary unit cell, bond graph, and boundary conditions.

    Primitive vectors and integer supercell vectors are rows. Basis coordinates are
    fractional, and a bond `(source, target, offset)` connects `source` in cell $n$ to
    `target` in cell $n+\mathrm{offset}$. Sites are ordered by cell and then basis index.
    For fully periodic instances, dimensionless momenta $q$ satisfy $q_\alpha=a_\alpha\cdot k$ for primitive vector
    $a_\alpha$; `momenta` stores the corresponding Cartesian vectors $k$.
    """

    name: str
    n_cells: int
    n_basis: int
    n_sites: int
    dim: int
    primitive_vectors: np.ndarray  # (dim, dim) primitive vectors as rows
    reciprocal_vectors: np.ndarray  # (dim, dim) reciprocal vectors as rows
    supercell: np.ndarray  # (dim, dim) integer periodicity vectors as rows
    basis: np.ndarray  # (n_basis, dim) fractional coordinates
    cells: np.ndarray  # (n_cells, dim) integer cell representatives
    cell_coords: np.ndarray  # (n_sites, dim) cell coordinate of every site
    basis_index: np.ndarray  # (n_sites,) basis index of every site
    positions: np.ndarray  # (n_sites, dim) Cartesian positions
    bond_basis: np.ndarray  # (n_bonds, 2) source and target basis indices
    bond_offsets: np.ndarray  # (n_bonds, dim) integer target-cell offsets
    bond_vectors: np.ndarray  # (n_bonds, dim) Cartesian source-to-target displacements
    sources: np.ndarray  # (n_edges,) source site of every realized edge
    targets: np.ndarray  # (n_edges,) target site of every realized edge
    edge_bonds: np.ndarray  # (n_edges,) unit-cell bond template for every realized edge
    q_grid: np.ndarray | None  # (n_cells, dim) dimensionless momenta in (-pi, pi]^dim
    momenta: np.ndarray | None  # (n_cells, dim) Cartesian momenta
    q_idx_zero: int | None
    q_neg_idx: np.ndarray | None  # (n_cells,) mapping q -> -q
    smallest_q_indices: tuple[int, ...]
    F_qr: Array | None  # (n_cells, n_sites), exp(-i q . r) / sqrt(n_cells)
    pbc: np.ndarray | None = None  # (dim,) boundary flag per primitive direction
    bond_colors: np.ndarray | None = None  # (n_bonds,) integer bond color

    @classmethod
    def from_unit_cell(
        cls,
        primitive_vectors,
        *,
        bonds,
        supercell,
        basis=None,
        name: str | None = None,
    ) -> "Lattice":
        r"""Construct a finite periodic crystal from its unit cell and bond graph.

        Parameters
        ----------
        primitive_vectors
            Full-rank `(dim, dim)` array whose rows are real-space primitive vectors.
        bonds
            Iterable of `(source_basis, target_basis, cell_offset)` triples. Each triple
            denotes one oriented bond in the home cell; real-space hopping includes its
            Hermitian reverse. Repeating a bond represents its multiplicity.
        supercell
            One integer period per primitive direction, or a full integer matrix whose
            rows are periodicity vectors. Its absolute determinant is the cell count.
        basis
            Optional `(n_basis, dim)` fractional unit-cell coordinates. Defaults to one
            orbital at the origin.
        name
            Optional human-readable label.
        """
        primitive = np.asarray(primitive_vectors, dtype=np.float64)
        if primitive.ndim != 2 or primitive.shape[0] != primitive.shape[1] or not np.all(np.isfinite(primitive)):
            raise ValueError("Primitive vectors must form a finite square matrix.")
        dim = primitive.shape[0]
        if dim == 0 or np.linalg.matrix_rank(primitive) != dim:
            raise ValueError("Primitive vectors must be nonempty and linearly independent.")
        if basis is None:
            basis_arr = np.zeros((1, dim), dtype=np.float64)
        else:
            basis_arr = np.asarray(basis, dtype=np.float64)
            if basis_arr.ndim == 1:
                basis_arr = basis_arr[None, :]
        if basis_arr.ndim != 2 or basis_arr.shape[1] != dim or basis_arr.shape[0] < 1:
            raise ValueError(f"The basis must have shape (n_basis, {dim}).")
        if not np.all(np.isfinite(basis_arr)):
            raise ValueError("Basis coordinates must be finite.")
        n_basis = basis_arr.shape[0]

        periods = _integer_supercell(supercell, dim)
        cells, cell_keys, adjugate = _quotient_cells(periods)
        n_cells = cells.shape[0]
        key_to_cell = {tuple(int(x) for x in key): i for i, key in enumerate(cell_keys)}

        parsed_basis: list[tuple[int, int]] = []
        parsed_offsets: list[np.ndarray] = []
        for bond in bonds:
            if len(bond) != 3:
                raise ValueError("Each bond must be (source_basis, target_basis, cell_offset).")
            source, target, offset = bond
            if not isinstance(source, (int, np.integer)) or not isinstance(target, (int, np.integer)):
                raise ValueError("Bond basis indices must be integers.")
            if not 0 <= source < n_basis or not 0 <= target < n_basis:
                raise ValueError(f"Bond basis indices must lie in [0, {n_basis}).")
            offset_arr = np.asarray(offset)
            if offset_arr.shape != (dim,) or not np.all(np.isfinite(offset_arr)) or not np.all(offset_arr == np.rint(offset_arr)):
                raise ValueError(f"Every bond offset must contain {dim} integers.")
            offset_arr = np.asarray(np.rint(offset_arr), dtype=np.int64)
            if source == target and not np.any(offset_arr):
                raise ValueError("A zero-offset bond cannot connect a basis site to itself.")
            parsed_basis.append((int(source), int(target)))
            parsed_offsets.append(offset_arr)
        if not parsed_basis:
            raise ValueError("At least one bond is required.")
        bond_basis = np.asarray(parsed_basis, dtype=np.int64)
        bond_offsets = np.asarray(parsed_offsets, dtype=np.int64)
        fractional_bonds = bond_offsets + basis_arr[bond_basis[:, 1]] - basis_arr[bond_basis[:, 0]]
        bond_vectors = fractional_bonds @ primitive

        cell_coords = np.repeat(cells, n_basis, axis=0)
        basis_index = np.tile(np.arange(n_basis, dtype=np.int64), n_cells)
        positions = (cell_coords + basis_arr[basis_index]) @ primitive
        sources = np.empty((n_cells, len(parsed_basis)), dtype=np.int64)
        targets = np.empty_like(sources)
        for bond_index, ((source, target), offset) in enumerate(zip(parsed_basis, parsed_offsets, strict=True)):
            shifted_keys = _quotient_key(cells + offset, adjugate, n_cells)
            target_cells = np.asarray([key_to_cell[tuple(int(x) for x in key)] for key in shifted_keys])
            sources[:, bond_index] = n_basis * np.arange(n_cells) + source
            targets[:, bond_index] = n_basis * target_cells + target

        q_unsorted = _reciprocal_grid(periods)
        reciprocal = 2.0 * np.pi * np.linalg.inv(primitive).T
        k_unsorted = (q_unsorted / (2.0 * np.pi)) @ reciprocal
        order = sorted(
            range(n_cells),
            key=lambda i: (
                round(float(k_unsorted[i] @ k_unsorted[i]), 12),
                tuple(round(float(x), 12) for x in k_unsorted[i]),
            ),
        )
        q_grid = q_unsorted[order]
        momenta = k_unsorted[order]
        norms = np.linalg.norm(momenta, axis=1)
        q_idx_zero = int(np.argmin(norms))
        if norms[q_idx_zero] > 1e-10:
            raise RuntimeError("Reciprocal grid missing q = 0.")
        q_neg_idx = np.zeros(n_cells, dtype=np.int64)
        for i in range(n_cells):
            distances = np.linalg.norm(_wrap_angle_pi(q_grid + q_grid[i]), axis=1)
            q_neg_idx[i] = int(np.argmin(distances))
            if distances[q_neg_idx[i]] > 1e-10:
                raise RuntimeError(f"Reciprocal grid not inversion symmetric for q={q_grid[i]}.")
        nonzero = [i for i in range(n_cells) if i != q_idx_zero]
        if nonzero:
            min_norm = min(float(norms[i]) for i in nonzero)
            smallest_q = tuple(i for i in nonzero if abs(float(norms[i]) - min_norm) < 1e-8)
        else:
            smallest_q = ()
        fractional_positions = cell_coords + basis_arr[basis_index]
        phases = q_grid @ fractional_positions.T
        F_np = np.exp(-1j * phases) / math.sqrt(n_cells)

        return cls(
            name=name or f"crystal_{n_cells}_{n_basis}",
            n_cells=n_cells,
            n_basis=n_basis,
            n_sites=n_cells * n_basis,
            dim=dim,
            primitive_vectors=primitive,
            reciprocal_vectors=reciprocal,
            supercell=periods,
            basis=basis_arr,
            cells=cells,
            cell_coords=cell_coords,
            basis_index=basis_index,
            positions=positions,
            bond_basis=bond_basis,
            bond_offsets=bond_offsets,
            bond_vectors=bond_vectors,
            sources=sources.ravel(),
            targets=targets.ravel(),
            edge_bonds=np.tile(np.arange(len(parsed_basis), dtype=np.int64), n_cells),
            q_grid=q_grid,
            momenta=momenta,
            q_idx_zero=q_idx_zero,
            q_neg_idx=q_neg_idx,
            smallest_q_indices=smallest_q,
            F_qr=jnp.asarray(F_np, dtype=jnp.complex128),
            pbc=np.ones(dim, dtype=bool),
            bond_colors=np.zeros(len(parsed_basis), dtype=np.int64),
        )

    @classmethod
    def from_geometry(
        cls,
        basis_vectors,
        extent,
        *,
        pbc=True,
        site_offsets=None,
        distance_atol: float = 1e-5,
        max_neighbor_order: int | None = None,
        custom_edges=None,
        name: str | None = None,
    ) -> "Lattice":
        r"""Construct a lattice from extents, boundary flags, and unit-cell geometry.

        This is the NetKet-style geometry interface. `site_offsets` are Cartesian
        positions. Custom edges are `(source, target, displacement)` or
        `(source, target, displacement, color)`, where displacement is the Cartesian
        vector between the two unit-cell sites. Without custom edges, bonds are
        generated through `max_neighbor_order` Euclidean neighbor shells.
        """
        primitive = np.asarray(basis_vectors, dtype=np.float64)
        if primitive.ndim != 2 or primitive.shape[0] != primitive.shape[1] or np.linalg.matrix_rank(primitive) != primitive.shape[0]:
            raise ValueError("Basis vectors must form a full-rank square matrix.")
        dim = primitive.shape[0]
        extents = np.asarray(extent)
        if extents.shape != (dim,) or not np.all(np.isfinite(extents)) or not np.all(extents == np.rint(extents)):
            raise ValueError(f"The extent must contain {dim} integers.")
        extents = np.asarray(np.rint(extents), dtype=np.int64)
        if np.any(extents < 1):
            raise ValueError("Every extent must be positive.")
        if isinstance(pbc, (bool, np.bool_)):
            boundary = np.full(dim, bool(pbc), dtype=bool)
        else:
            boundary = np.asarray(pbc, dtype=bool)
        if boundary.shape != (dim,):
            raise ValueError(f"Provide one boundary flag per lattice direction ({dim},).")
        if distance_atol <= 0:
            raise ValueError("The distance tolerance must be positive.")
        if site_offsets is None:
            offsets = np.zeros((1, dim), dtype=np.float64)
        else:
            offsets = np.asarray(site_offsets, dtype=np.float64)
            if offsets.ndim == 1:
                offsets = offsets[None, :]
        if offsets.ndim != 2 or offsets.shape[1] != dim or offsets.shape[0] < 1 or not np.all(np.isfinite(offsets)):
            raise ValueError(f"Site offsets must have shape (n_basis, {dim}).")
        basis = offsets @ np.linalg.inv(primitive)
        if custom_edges is not None and max_neighbor_order is not None:
            raise ValueError("Choose either custom_edges or max_neighbor_order.")

        colors: np.ndarray
        if custom_edges is None:
            bonds, colors = _automatic_bonds(
                primitive, basis, 1 if max_neighbor_order is None else max_neighbor_order, distance_atol
            )
        else:
            bonds = []
            edge_colors: list[int] = []
            for index, edge in enumerate(custom_edges):
                if len(edge) not in (3, 4):
                    raise ValueError("Each custom edge needs source, target, displacement, and optional color.")
                source, target, vector = edge[:3]
                color = int(edge[3]) if len(edge) == 4 else index
                vector_arr = np.asarray(vector, dtype=np.float64)
                if vector_arr.shape != (dim,) or not np.all(np.isfinite(vector_arr)):
                    raise ValueError(f"Every custom-edge displacement must have shape ({dim},).")
                fractional = vector_arr @ np.linalg.inv(primitive)
                cell_offset = fractional - basis[target] + basis[source]
                rounded = np.rint(cell_offset)
                if not np.allclose(cell_offset, rounded, atol=distance_atol, rtol=0.0):
                    raise ValueError("A custom edge does not connect two sites of the periodic unit cell.")
                bonds.append((source, target, tuple(int(x) for x in rounded)))
                edge_colors.append(color)
            colors = np.asarray(edge_colors, dtype=np.int64)

        lattice = cls.from_unit_cell(
            primitive,
            bonds=bonds,
            supercell=extents,
            basis=basis,
            name=name,
        )
        unwrapped = lattice.cells[:, None, :] + lattice.bond_offsets[None, :, :]
        active = np.ones(unwrapped.shape[:2], dtype=bool)
        for axis in range(dim):
            if not boundary[axis]:
                active &= (unwrapped[:, :, axis] >= 0) & (unwrapped[:, :, axis] < extents[axis])
        seen: set[tuple[int, int]] = set()
        n_bonds = lattice.bond_offsets.shape[0]
        for cell in range(lattice.n_cells):
            for bond in range(n_bonds):
                if not active[cell, bond]:
                    continue
                edge = cell * n_bonds + bond
                pair = tuple(sorted((int(lattice.sources[edge]), int(lattice.targets[edge]))))
                if pair in seen:
                    active[cell, bond] = False
                else:
                    seen.add(pair)
        realized = active.ravel()
        updates = {
            "pbc": boundary,
            "bond_colors": colors,
            "sources": lattice.sources[realized],
            "targets": lattice.targets[realized],
            "edge_bonds": lattice.edge_bonds[realized],
        }
        if not np.all(boundary):
            updates.update(
                q_grid=None,
                momenta=None,
                q_idx_zero=None,
                q_neg_idx=None,
                smallest_q_indices=(),
                F_qr=None,
            )
        return replace(lattice, **updates)

    @property
    def site_offsets(self) -> np.ndarray:
        """Cartesian positions of the unit-cell sites."""
        return self.basis @ self.primitive_vectors

    @property
    def basis_coords(self) -> np.ndarray:
        """Integer `(cell..., basis)` coordinates of every site."""
        return np.concatenate([self.cell_coords, self.basis_index[:, None]], axis=1)

    def _require_periodic(self) -> None:
        if self.q_grid is None or self.momenta is None or self.F_qr is None:
            raise ValueError("This operation requires periodic boundaries in every direction.")

    def peierls_factors(self, A_vec: Array | None = None) -> Array:
        r"""Return $\exp(i A\cdot d)$ for every bond displacement $d$."""
        if A_vec is None:
            return jnp.ones((self.bond_offsets.shape[0],), dtype=jnp.complex128)
        A_arr = jnp.asarray(A_vec, dtype=jnp.float64)
        if A_arr.ndim == 0:
            A_arr = jnp.full((self.dim,), A_arr)
        if A_arr.shape != (self.dim,):
            raise ValueError(f"The vector potential must have shape ({self.dim},).")
        dots = jnp.asarray(self.bond_vectors, dtype=jnp.float64) @ A_arr
        return jnp.exp(1j * dots)

    def _amplitudes(self, t: float | Array, A_vec: Array | None, dtype) -> Array:
        t_arr = jnp.asarray(t)
        n_bonds = self.bond_offsets.shape[0]
        if t_arr.ndim == 0:
            t_bonds = jnp.full((n_bonds,), t_arr)
        elif t_arr.shape == (n_bonds,):
            t_bonds = t_arr
        else:
            raise ValueError(f"Expected scalar hopping or shape ({n_bonds},), got {t_arr.shape}.")
        if A_vec is None:
            out_dtype = jnp.result_type(t_bonds, jnp.float64) if dtype is None else dtype
            return (-t_bonds).astype(out_dtype)
        factors = self.peierls_factors(A_vec)
        out_dtype = jnp.result_type(t_bonds, factors, jnp.complex128) if dtype is None else dtype
        return (-t_bonds * factors).astype(out_dtype)

    def hopping_matrix(
        self,
        t: float | Array = 1.0,
        A_vec: Array | None = None,
        dtype=None,
    ) -> Array:
        r"""Build the Hermitian real-space hopping matrix with $-t_b e^{iA\cdot d_b}$ on each bond."""
        amps = self._amplitudes(t, A_vec, dtype)
        matrix = jnp.zeros((self.n_sites, self.n_sites), dtype=amps.dtype)
        for edge, bond in enumerate(self.edge_bonds):
            source = int(self.sources[edge])
            target = int(self.targets[edge])
            matrix = matrix.at[target, source].add(amps[bond])
            matrix = matrix.at[source, target].add(jnp.conj(amps[bond]))
        return matrix

    def bloch_hopping(
        self,
        k,
        t: float | Array = 1.0,
        A_vec: Array | None = None,
        dtype=None,
    ) -> Array:
        r"""Return the `(n_basis, n_basis)` Bloch hopping matrix at Cartesian momentum `k`.

        The phase uses full source-to-target basis displacements (periodic gauge).
        """
        self._require_periodic()
        k_arr = jnp.asarray(k, dtype=jnp.float64)
        if k_arr.shape != (self.dim,):
            raise ValueError(f"The momentum must have shape ({self.dim},).")
        q = jnp.asarray(self.primitive_vectors, dtype=jnp.float64) @ k_arr
        amps = self._amplitudes(t, A_vec, dtype)
        multiplicities = np.bincount(self.edge_bonds, minlength=self.bond_offsets.shape[0]) / self.n_cells
        amps = amps * jnp.asarray(multiplicities, dtype=amps.dtype)
        fractional_bonds = (
            self.bond_offsets + self.basis[self.bond_basis[:, 1]] - self.basis[self.bond_basis[:, 0]]
        )
        phases = jnp.exp(1j * jnp.asarray(fractional_bonds, dtype=jnp.float64) @ q)
        amps = amps * phases
        matrix = jnp.zeros((self.n_basis, self.n_basis), dtype=jnp.result_type(amps, jnp.complex128))
        for bond, (source, target) in enumerate(self.bond_basis):
            matrix = matrix.at[target, source].add(amps[bond])
            matrix = matrix.at[source, target].add(jnp.conj(amps[bond]))
        return matrix

    def dispersion(self, J: float | Array = 1.0, mu: float | Array = 0.0) -> Array:
        r"""Return band energies on `q_grid`, with shape `(n_cells, n_basis)`."""
        self._require_periodic()
        bands = jax.vmap(lambda momentum: jnp.linalg.eigvalsh(self.bloch_hopping(momentum, J)))(self.momenta)
        return bands - jnp.asarray(mu)

    def adjacency_matrix(self, dtype=jnp.float64) -> Array:
        """Return the symmetric adjacency matrix, retaining periodic bond multiplicities."""
        matrix = jnp.zeros((self.n_sites, self.n_sites), dtype=dtype)
        one = jnp.asarray(1.0, dtype=dtype)
        for source, target in zip(self.sources, self.targets, strict=True):
            matrix = matrix.at[target, source].add(one).at[source, target].add(one)
        return matrix

    def edges(self, *, return_color: bool = False, filter_color: int | None = None) -> np.ndarray:
        """Return distinct non-self undirected edges, optionally with their colors."""
        colors = self.bond_colors[self.edge_bonds]
        mask = np.ones(self.sources.shape, dtype=bool) if filter_color is None else colors == filter_color
        pairs = np.sort(np.stack([self.sources[mask], self.targets[mask]], axis=1), axis=1)
        edge_colors = colors[mask]
        nonself = pairs[:, 0] != pairs[:, 1]
        pairs, edge_colors = pairs[nonself], edge_colors[nonself]
        rows = np.concatenate([pairs, edge_colors[:, None]], axis=1) if return_color else pairs
        _, first = np.unique(rows, axis=0, return_index=True)
        return rows[np.sort(first)]

    def id_from_basis_coords(self, coords):
        """Resolve one `(cell..., basis)` coordinate or a batch to site indices."""
        arr = np.asarray(coords)
        scalar = arr.ndim == 1
        arr = np.atleast_2d(arr)
        if arr.shape[1] != self.dim + 1 or not np.all(arr == np.rint(arr)):
            raise ValueError(f"Basis coordinates must have shape (..., {self.dim + 1}) and be integers.")
        lookup = {tuple(int(x) for x in row): i for i, row in enumerate(self.basis_coords)}
        try:
            ids = np.asarray([lookup[tuple(int(x) for x in row)] for row in arr], dtype=np.int64)
        except KeyError as error:
            raise ValueError(f"No lattice site has basis coordinates {error.args[0]}.") from error
        return int(ids[0]) if scalar else ids

    def position_from_basis_coords(self, coords) -> np.ndarray:
        """Return Cartesian positions for one basis coordinate or a batch."""
        ids = self.id_from_basis_coords(coords)
        return self.positions[ids]

    def id_from_position(self, position, *, atol: float = 1e-5):
        """Resolve one Cartesian position or a batch to site indices."""
        arr = np.asarray(position, dtype=np.float64)
        scalar = arr.ndim == 1
        arr = np.atleast_2d(arr)
        if arr.shape[1] != self.dim:
            raise ValueError(f"Positions must have shape (..., {self.dim}).")
        ids = []
        for point in arr:
            distances = np.linalg.norm(self.positions - point, axis=1)
            matches = np.flatnonzero(distances <= atol)
            if len(matches) != 1:
                raise ValueError(f"Position {point} matches {len(matches)} lattice sites.")
            ids.append(matches[0])
        ids_arr = np.asarray(ids, dtype=np.int64)
        return int(ids_arr[0]) if scalar else ids_arr

    def translate(self, displacement: tuple[int, ...]) -> np.ndarray:
        r"""Return `forward[i]`, the site reached from site `i` by an integer cell displacement."""
        self._require_periodic()
        if len(displacement) != self.dim:
            raise ValueError("The displacement must have one component per primitive direction.")
        displacement_arr = np.asarray(displacement)
        if not np.all(np.isfinite(displacement_arr)) or not np.all(displacement_arr == np.rint(displacement_arr)):
            raise ValueError("The displacement must contain integers.")
        _, adjugate = _quotient_data(self.supercell)
        keys = _quotient_key(self.cells, adjugate, self.n_cells)
        key_to_cell = {tuple(int(x) for x in key): i for i, key in enumerate(keys)}
        shifted = self.cell_coords + np.asarray(displacement_arr, dtype=np.int64)
        shifted_keys = _quotient_key(shifted, adjugate, self.n_cells)
        target_cells = np.asarray([key_to_cell[tuple(int(x) for x in key)] for key in shifted_keys])
        return self.n_basis * target_cells + self.basis_index

    def momentum_index(self, k) -> int:
        r"""Index of the stored momentum nearest to Cartesian momentum `k`, modulo reciprocal vectors."""
        self._require_periodic()
        q = self.primitive_vectors @ np.asarray(k, dtype=np.float64)
        return int(np.argmin(np.linalg.norm(_wrap_angle_pi(self.q_grid - q), axis=1)))

    def momentum_to_real_matrix(self, v_q: Array) -> Array:
        """Expand an inversion-even momentum function into a real symmetric site matrix."""
        self._require_periodic()
        F = jnp.asarray(self.F_qr, dtype=jnp.complex128)
        return jnp.real(jnp.einsum("qi,q,qj->ij", F.conj(), v_q, F))

    def real_to_momentum_corr(self, C_ij: Array) -> Array:
        r"""Return $\sum_{i,j}e^{iq\cdot(r_i-r_j)}C_{ij}/N_{\mathrm{cells}}$ on `q_grid`."""
        self._require_periodic()
        F = jnp.asarray(self.F_qr, dtype=jnp.complex128)
        return jnp.real(jnp.einsum("qi,ij,qj->q", F.conj(), C_ij, F))

    def symmetrize_q(self, arr_q: Array) -> Array:
        """Enforce exact inversion symmetry along axis 0."""
        self._require_periodic()
        idx = jnp.asarray(self.q_neg_idx, dtype=jnp.int32)
        return 0.5 * (arr_q + arr_q[idx])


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
    one_minus_cos_qd: Array  # (n_dirs, N) real 1 - cos(q · d)
    is_dimer: bool = False  # True for single-bond 2-site dimer (1 undirected bond)

    @classmethod
    def dimer(cls) -> "PeriodicLattice":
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
    def chain(cls, n_sites: int) -> "PeriodicLattice":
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
    ) -> "PeriodicLattice":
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
    def square(cls, lx: int, ly: int) -> "PeriodicLattice":
        r"""Periodic $L_x \times L_y$ lattice with the row-major order of `hypercube` and `operator.Hubbard.square`."""
        return cls.hypercube((lx, ly), name=f"square_{lx}x{ly}")

    @classmethod
    def hypercube(
        cls,
        shape: tuple[int, ...],
        *,
        name: str | None = None,
    ) -> "PeriodicLattice":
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
    def tilted_8(cls) -> "PeriodicLattice":
        r"""8-site tilted $2\sqrt{2} \times 2\sqrt{2}$ Betts square cluster ($T_1 = (2, 2)$, $T_2 = (2, -2)$; `2101.03495` Fig. 5)."""
        return cls.from_supercell((2, 2), (2, -2), name="tilted_8")

    @classmethod
    def tilted_10(cls) -> "PeriodicLattice":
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
    ) -> "PeriodicLattice":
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

        # Smallest nonzero |q| shell (for Ornstein-Zernike correlation length)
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

        # 1 - cos(q · d) for every directed bond vector d
        qd = bond_dirs.astype(np.float64) @ q_grid.T  # (n_dirs, N)
        one_minus_cos = 1.0 - np.cos(qd)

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
            F_qr=jnp.asarray(F_np, dtype=jnp.complex128),
            one_minus_cos_qd=jnp.asarray(one_minus_cos, dtype=jnp.float64),
            is_dimer=is_dimer,
        )

    def peierls_factors(self, A_vec: Array | None = None) -> Array:
        r"""Return $\exp(i A \cdot d)$ for each directed bond $d$, with shape `(n_dirs,)`."""
        n_dirs = self.bond_dirs.shape[0]
        if A_vec is None:
            return jnp.ones((n_dirs,), dtype=jnp.complex128)
        A_arr = jnp.asarray(A_vec, dtype=jnp.float64)
        if A_arr.ndim == 0:
            A_arr = jnp.full((self.dim,), A_arr)
        dots = jnp.asarray(self.bond_dirs, dtype=jnp.float64) @ A_arr
        return jnp.exp(1j * dots)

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

    def hopping_matrix(
        self,
        t: float | Array = 1.0,
        A_vec: Array | None = None,
        dtype=None,
    ) -> Array:
        r"""Build the Hermitian `(N, N)` nearest-neighbor hopping matrix $t_{\mathrm{dst}, \mathrm{src}} = -\sum_d t_d e^{i A \cdot d}$.

        Accepts either a scalar hopping `t` or a per-direction array of shape `(n_dirs,)`.
        Returns a real symmetric matrix when `A_vec is None` (and `t` is real), and a complex
        Hermitian matrix when `A_vec` is provided.
        """
        N = self.n_sites
        n_dirs = self.bond_dirs.shape[0]
        t_arr = jnp.asarray(t)
        if t_arr.ndim == 0:
            t_dirs = jnp.full((n_dirs,), t_arr)
        elif t_arr.shape == (n_dirs,):
            t_dirs = t_arr
        else:
            raise ValueError(
                f"Expected scalar hopping t or array of shape ({n_dirs},), got {t_arr.shape}."
            )

        if A_vec is None:
            out_dtype = jnp.result_type(t_dirs, jnp.float64) if dtype is None else dtype
            amps = (-t_dirs).astype(out_dtype)
        else:
            pf = self.peierls_factors(A_vec)
            out_dtype = jnp.result_type(t_dirs, pf, jnp.complex128) if dtype is None else dtype
            amps = (-t_dirs * pf).astype(out_dtype)

        t_mat = jnp.zeros((N, N), dtype=out_dtype)
        if self.is_dimer:
            amp = amps[0]
            return t_mat.at[1, 0].set(amp).at[0, 1].set(jnp.conj(amp))

        src = jnp.arange(N, dtype=jnp.int32)
        for d_idx in range(n_dirs):
            dst = jnp.asarray(self.neighbors[:, d_idx], dtype=jnp.int32)
            t_mat = t_mat.at[dst, src].add(amps[d_idx])
        return t_mat

    def dispersion(self, J: float | Array = 1.0, mu: float | Array = 0.0) -> Array:
        r"""Tight-binding dispersion $\varepsilon(q) = -2 J \sum_\alpha \cos(q \cdot d_\alpha) - \mu$ on `self.q_grid`.

        For the single-bond 2-site dimer (`is_dimer=True`), returns $-J \cos(q) - \mu$,
        matching the eigenvalues of `hopping_matrix(J) - mu * I`.
        """
        qd = self.bond_dirs.astype(np.float64) @ self.q_grid.T  # (n_dirs, N)
        cos_sum = jnp.asarray(np.sum(np.cos(qd), axis=0), dtype=jnp.float64)
        return -jnp.asarray(J) * cos_sum - jnp.asarray(mu)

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


def square_disk_cover(radius: int, *, subdivisions: int = 32) -> Iterator[np.ndarray]:
    r"""Cover the square-lattice windows cut out by a disk with unknown centre.

    Every open or closed disk of the given positive integer radius has a
    representative, up to translation, reflection and interchange of axes.
    The cover can include additional subsets. Thus a uniform bound on the
    cover holds for every centre, while its extrema need not be attained.

    Parameters
    ----------
    radius : int
        Disk radius in lattice units.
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
    if not all(isinstance(v, (int, np.integer)) and v > 0 for v in (radius, subdivisions)):
        raise ValueError("Provide positive integer radius and subdivisions.")
    r, n = int(radius), int(subdivisions)
    if 8 * n**2 * (r + 1)**2 > np.iinfo(np.int64).max:
        raise ValueError("The scaled squared distances must fit in int64.")
    sites = np.mgrid[-r : r + 1, -r : r + 1].reshape(2, -1).T.astype(np.int64)
    squared = (sites**2).sum(axis=1)
    boundary = squared == r**2
    # For |p| = r and x > 0, inclusion is decided by
    # 2 p · (x,y) - x² - y². Test p · (1,t) at t = 0 and 1.
    inside = boundary & (sites[:, 0] >= 1) & (sites.sum(axis=1) >= 1)
    outside = boundary & (sites[:, 0] <= 0) & (sites.sum(axis=1) <= 0)
    seen = set()
    for mask in (squared < r**2, squared <= r**2):
        seen.add(mask.tobytes())
        yield sites[mask]
    for i in range(n):
        for j in range(i + 1):
            p = 2 * n * sites - np.array([i, j])
            nearest = ((p - (sites > 0)) ** 2).sum(axis=1)
            furthest = ((p - (sites <= 0)) ** 2).sum(axis=1)
            mask = (furthest < (2 * n * r) ** 2) | inside
            possible = (nearest <= (2 * n * r) ** 2) & ~outside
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
        perms = np.empty((lattice.n_cells, lattice.n_sites), dtype=np.int32)
        sites = np.arange(lattice.n_sites)
        for cell, displacement in enumerate(lattice.cells):
            forward = lattice.translate(tuple(int(x) for x in displacement))
            perms[cell, forward] = sites
        return jnp.asarray(perms, dtype=jnp.int32)
    return jnp.asarray(_translation_inverse_perms(lattice), dtype=jnp.int32)


def square_d4_perms(Lx: int, Ly: int, *, unique: bool = True) -> Array:
    r"""Return point-group site inverse-permutations for a periodic $L_x \times L_y$ lattice.

    Uses row-major site indexing `site(x, y) = (x % Lx) * Ly + (y % Ly)` matching
    `PeriodicLattice.hypercube((Lx, Ly))` and `operator.Hubbard.square((Lx, Ly))`.

    - When `Lx == Ly`: generates the full 8-element dihedral group $D_4$
      ($E, C_4, C_2, C_4^3, \sigma_x, \sigma_y, \sigma_d, \sigma_{d'}$).
    - When `Lx != Ly`: generates the 4-element rectangular point group $D_2$
      ($E, C_2, \sigma_x, \sigma_y$).
    - When `unique=True` (default), removes redundant permutations that act identically on
      small periodic grids (e.g. $-x \equiv x \pmod 2$ when $L_x = 2$), keeping the identity
      at row 0.
    """
    lx, ly = int(Lx), int(Ly)
    if lx < 1 or ly < 1:
        raise ValueError(f"Expected positive grid dimensions (Lx, Ly), got ({Lx}, {Ly}).")
    n = lx * ly

    def _make_inv_perm(fn) -> np.ndarray:
        inv_p = np.empty(n, dtype=np.int32)
        for x in range(lx):
            for y in range(ly):
                nx, ny = fn(x, y)
                src = x * ly + y
                dst = (nx % lx) * ly + (ny % ly)
                inv_p[dst] = src
        return inv_p

    if lx == ly:
        ops = [
            lambda x, y: (x, y),
            lambda x, y: (-y, x),
            lambda x, y: (-x, -y),
            lambda x, y: (y, -x),
            lambda x, y: (-x, y),
            lambda x, y: (x, -y),
            lambda x, y: (y, x),
            lambda x, y: (-y, -x),
        ]
    else:
        ops = [
            lambda x, y: (x, y),
            lambda x, y: (-x, -y),
            lambda x, y: (-x, y),
            lambda x, y: (x, -y),
        ]

    raw = [_make_inv_perm(op) for op in ops]
    arr = _deduplicate_perms(raw) if unique else np.stack(raw, axis=0)
    return jnp.asarray(arr, dtype=jnp.int32)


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
    "Lattice",
    "PeriodicLattice",
    "circulant_matrix",
    "dispersion_cubic",
    "even_folded_chain_hopping",
    "open_chain_hopping",
    "rectangular_hopping",
    "space_group_irrep",
    "space_group_perms",
    "square_d4_perms",
    "translation_perms",
    "twist_vector",
    "two_lead_hopping",
]
