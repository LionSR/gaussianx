r"""Static geometry for gaussianx.lattice. All coordinates here are row vectors."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np


def integers(values, shape, label):
    values = np.asarray(values)
    if (
        values.shape != shape
        or values.dtype.kind not in "iuf"
        or not np.isfinite(values).all()
        or not (values == np.rint(values)).all()
    ):
        raise ValueError(f"{label} must be an integer array of shape {shape}.")
    return values.astype(np.int64)


def unit_cell(vectors, sites):
    primitive = np.array(vectors, dtype=float)
    if (
        primitive.ndim != 2
        or not primitive.size
        or primitive.shape[0] != primitive.shape[1]
        or not np.isfinite(primitive).all()
        or np.linalg.matrix_rank(primitive) != len(primitive)
    ):
        raise ValueError(
            "Primitive vectors must form a finite, full-rank square matrix."
        )
    dim = len(primitive)
    sites = (
        np.zeros((1, dim))
        if sites is None
        else np.atleast_2d(np.array(sites, dtype=float))
    )
    if (
        sites.ndim != 2
        or not len(sites)
        or sites.shape[1] != dim
        or not np.isfinite(sites).all()
    ):
        raise ValueError(f"Supply finite site coordinates of shape (n_basis, {dim}).")
    return primitive, sites


def bond_templates(bonds, primitive, basis, *, cartesian_atol=None):
    r"""Validate endpoints before indexing the basis and recover integer cell offsets."""
    dim = len(primitive)
    inverse = np.linalg.inv(primitive) if cartesian_atol is not None else None
    pairs, offsets, colors = [], [], []
    for index, bond in enumerate(bonds):
        if len(bond) != 3 and not (cartesian_atol is not None and len(bond) == 4):
            raise ValueError(
                "Supply source, target and displacement, with an optional color for custom edges."
            )
        source, target, delta = bond[:3]
        if not all(
            isinstance(i, (int, np.integer)) and 0 <= i < len(basis)
            for i in (source, target)
        ):
            raise ValueError(
                f"Bond basis indices must be integers in [0, {len(basis)})."
            )
        if inverse is None:
            offset = integers(delta, (dim,), "Bond offset")
            color = 0
        else:
            color = bond[3] if len(bond) == 4 else index
            if not isinstance(color, (int, np.integer)):
                raise ValueError("A bond color must be an integer.")
            delta = np.asarray(delta, dtype=float)
            if delta.shape != (dim,) or not np.isfinite(delta).all():
                raise ValueError(
                    f"Supply a finite Cartesian displacement of shape ({dim},)."
                )
            shift = basis[target] - basis[source]
            offset = np.rint(delta @ inverse - shift).astype(np.int64)
            if np.linalg.norm((offset + shift) @ primitive - delta) > cartesian_atol:
                raise ValueError(
                    "A custom edge must end on a translated copy of its target site."
                )
        if source == target and not offset.any():
            raise ValueError(
                "A zero-offset bond cannot connect a basis site to itself."
            )
        pairs.append((source, target))
        offsets.append(offset)
        colors.append(color)
    if not pairs:
        raise ValueError("Supply at least one bond template.")
    return np.array(pairs), np.array(offsets), np.array(colors)


def _offsets_in_ball(triangular, shift, radius):
    r"""Enumerate integer offsets n with |R (n + shift)| <= radius, R upper triangular.

    Fixing the last coordinates fixes the corresponding rows of R. The next
    row then gives an interval of integers, even for an arbitrarily sheared cell.
    """
    offset = np.empty(len(shift), dtype=np.int64)

    def visit(i, remaining):
        if i < 0:
            yield tuple(offset)
            return
        tail = triangular[i, i + 1 :] @ (offset[i + 1 :] + shift[i + 1 :])
        center = -shift[i] - tail / triangular[i, i]
        width = math.sqrt(max(0.0, remaining)) / abs(triangular[i, i])
        for x in range(math.ceil(center - width), math.floor(center + width) + 1):
            offset[i] = x
            yield from visit(i - 1, remaining - ((x - center) * triangular[i, i]) ** 2)

    yield from visit(len(shift) - 1, radius**2)


def neighbor_shells(primitive, basis, order, atol):
    r"""Find complete Euclidean shells on the infinite crystal before taking a finite cut."""
    if not isinstance(order, (int, np.integer)) or order < 1:
        raise ValueError("The maximum neighbor order must be a positive integer.")
    if np.min(np.linalg.norm(primitive, axis=1)) <= atol:
        raise ValueError(
            "distance_atol must be smaller than the separation between sites."
        )
    # Orthogonal rotation preserves distances. Start small and grow until the
    # last shell, including its tolerance interval, fits entirely inside the ball.
    triangular = np.linalg.qr(primitive.T, mode="r")
    spacing = max(atol, np.min(np.abs(triangular.diagonal())))
    radius = spacing * order ** (1 / len(primitive)) + 2 * atol
    while True:
        candidates = []
        for source in range(len(basis)):
            for target in range(source, len(basis)):
                shift = basis[target] - basis[source]
                for delta in _offsets_in_ball(triangular, shift, radius):
                    if source == target and delta <= (0,) * len(primitive):
                        continue
                    distance = np.linalg.norm((delta + shift) @ primitive)
                    if distance <= atol:
                        raise ValueError(
                            "Distinct lattice sites coincide within distance_atol."
                        )
                    candidates.append((distance, source, target, delta))
        shells = []
        selected = []
        for distance, source, target, delta in sorted(candidates):
            if not shells or distance > shells[-1] + atol:
                if len(shells) == order:
                    break
                shells.append(distance)
            selected.append((len(shells) - 1, (source, target), delta))
        if len(shells) == order and shells[-1] + atol < radius:
            # Stable template order within each shell, independent of roundoff in lengths.
            colors, pairs, offsets = zip(*sorted(selected), strict=True)
            return np.array(pairs), np.array(offsets), np.array(colors)
        radius *= 2


def _quotient(generators, size):
    r"""Walk the quotient by unit steps, storing each residue exactly once."""
    keys = np.zeros((size, len(generators)), dtype=np.int64)
    indices = {tuple(keys[0]): 0}
    # The filled prefix of keys doubles as a queue of cells to visit.
    for i, key in enumerate(keys):
        if i == len(indices):
            raise ArithmeticError("The period vectors generated too few cells.")
        if len(indices) == size:
            break
        for neighbor in (key + generators) % size:
            residue = tuple(neighbor)
            if residue not in indices:
                keys[len(indices)] = neighbor
                indices[residue] = len(indices)
    return keys, indices


@dataclass(frozen=True, eq=False)
class CellGrid:
    r"""Representatives and periodic indexing of cells modulo the rows of S."""

    periods: np.ndarray
    coords: np.ndarray
    adjugate: np.ndarray | None = None
    _index: dict | None = None

    @classmethod
    def create(cls, supercell, dim):
        raw = np.asarray(supercell)
        if raw.ndim == 1:
            raw = np.diag(integers(raw, (dim,), "Periods"))
        periods = integers(raw, (dim, dim), "Supercell")
        lengths = np.diag(periods)
        if np.array_equal(periods, np.diag(lengths)) and np.all(lengths > 0):
            return cls(periods, np.indices(lengths, dtype=np.int64).reshape(dim, -1).T)

        size = round(abs(np.linalg.det(periods)))
        if not size:
            raise ValueError("Supercell vectors must be linearly independent.")
        adjugate = np.rint(size * np.linalg.inv(periods)).astype(np.int64)
        if not np.array_equal(periods @ adjugate, size * np.eye(dim, dtype=np.int64)):
            raise ArithmeticError(
                "Could not recover exact integer supercell coordinates."
            )
        # Fractional supercell coordinates in [0,1) select a compact set of
        # representatives, even when a single axial step generates the group.
        keys, index = _quotient(adjugate, size)
        coords = (keys @ periods) // size
        return cls(periods, coords, adjugate, index)

    def indices(self, coords):
        if self.adjugate is None:
            return np.ravel_multi_index(
                np.moveaxis(coords, -1, 0), self.periods.diagonal(), mode="wrap"
            )
        keys = (coords @ self.adjugate) % len(self.coords)
        return np.array(
            [self._index[tuple(k)] for k in keys.reshape(-1, keys.shape[-1])],
            dtype=np.int64,
        ).reshape(keys.shape[:-1])

    def reciprocal(self):
        r"""Return q in (-pi, pi] and the exact inversion permutation."""
        size = len(self.coords)
        if self.adjugate is None:
            lengths = self.periods.diagonal()
            keys = self.coords
            negative = self.indices(-keys)
        else:
            # r S^-1 labels a cell. In the dual group q/(2 pi) = m S^-T.
            keys, lookup = _quotient(self.adjugate.T, size)
            lengths = size
            negative = np.array([lookup[tuple(k)] for k in (-keys) % size])
        signed = np.where(2 * keys > lengths, keys - lengths, keys)
        return (2 * np.pi * signed) / lengths, negative


def realize(grid, pbc, pairs, offsets, *, simple):
    r"""Map home-cell templates to finite edges. Resolve aliases for whole translation orbits."""
    cells = grid.coords
    n_cells, n_bonds = len(cells), len(pairs)
    weights = np.ones(n_bonds)
    if simple:
        lengths = grid.periods.diagonal()
        seen = set()
        for b, ((i, j), d) in enumerate(zip(pairs, offsets, strict=True)):
            forward = (i, j, tuple(np.where(pbc, d % lengths, d)))
            reverse = (j, i, tuple(np.where(pbc, -d % lengths, -d)))
            key = min(forward, reverse)
            if (i == j and not any(forward[2])) or key in seen:
                weights[b] = 0
            elif forward == reverse:
                weights[b] = 0.5
            seen.add(key)

    unwrapped = cells[:, None, :] + offsets
    active = np.broadcast_to(weights > 0, (n_cells, n_bonds))
    if not pbc.all():
        inside = (unwrapped >= 0) & (unwrapped < grid.periods.diagonal())
        active = active & np.all(pbc | inside, axis=-1)
    source_cell, bonds = np.nonzero(active)
    target_cell = grid.indices(unwrapped[active])
    # A half-period template visits each pair twice. Store one representative.
    keep = (weights[bonds] == 1) | (source_cell < target_cell)
    return source_cell[keep], target_cell[keep], bonds[keep], weights
