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


def unit_cell(vectors, basis):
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
    if basis is None:
        basis = np.zeros((1, dim))
    else:
        basis = np.atleast_2d(np.array(basis, dtype=float))
    if (
        basis.ndim != 2
        or not len(basis)
        or basis.shape[1] != dim
        or not np.isfinite(basis).all()
    ):
        raise ValueError(
            f"Expected fractional basis coordinates of shape (n_basis, {dim})."
        )
    return primitive, basis


def oriented_bonds(bonds, n_basis, dim):
    r"""Each bond joins two basis sites separated by an integer cell offset."""
    pairs, offsets = [], []
    for source, target, delta in bonds:
        if not all(
            isinstance(i, (int, np.integer)) and 0 <= i < n_basis
            for i in (source, target)
        ):
            raise ValueError(f"Bond indices must be integers in [0, {n_basis}).")
        offset = integers(delta, (dim,), "Bond offset")
        if source == target and not offset.any():
            raise ValueError("A bond within one cell must join different basis sites.")
        pairs.append((source, target))
        offsets.append(offset)
    if not pairs:
        raise ValueError("Expected at least one bond.")
    return np.array(pairs), np.array(offsets)


def _offsets_in_ball(triangular, shift, radius, restore):
    r"""Enumerate integer offsets n with |R (n + shift)| <= radius, R upper triangular.

    Fixing the last coordinates fixes the corresponding rows of R. The next
    row then gives an interval of integers, even for an arbitrarily sheared cell.
    """
    offset = np.empty(len(shift), dtype=np.int64)

    def visit(i, remaining):
        if i < 0:
            yield tuple(offset[restore])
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
        raise ValueError("shells must be a positive integer.")
    if not np.isfinite(atol) or atol <= 0:
        raise ValueError("atol must be finite and positive.")
    lengths = np.linalg.norm(primitive, axis=1)
    if lengths.min() <= atol:
        raise ValueError("atol must be smaller than the separation between sites.")
    # Put short vectors first so a long, nearly parallel vector does not
    # leave a tiny last diagonal and a wide integer search interval.
    axes = np.argsort(lengths)
    restore = np.argsort(axes)
    triangular = np.linalg.qr(primitive[axes].T, mode="r")
    spacing = max(atol, np.min(np.abs(triangular.diagonal())))
    radius = spacing * order ** (1 / len(primitive)) + 2 * atol
    while True:
        candidates = []
        for source in range(len(basis)):
            for target in range(source, len(basis)):
                shift = basis[target] - basis[source]
                for delta in _offsets_in_ball(triangular, shift[axes], radius, restore):
                    if source == target and delta <= (0,) * len(primitive):
                        continue
                    distance = np.linalg.norm((delta + shift) @ primitive)
                    if distance <= atol:
                        raise ValueError("Distinct lattice sites coincide within atol.")
                    candidates.append((distance, source, target, delta))
        shells = []
        selected = []
        for distance, source, target, delta in sorted(candidates):
            if not shells or distance > shells[-1] + atol:
                if len(shells) == order:
                    break
                shells.append(distance)
            selected.append((len(shells), (source, target), delta))
        if len(shells) == order and shells[-1] + atol < radius:
            # Stable template order within each shell, independent of roundoff in lengths.
            orders, pairs, offsets = zip(*sorted(selected), strict=True)
            return np.array(pairs), np.array(offsets), np.array(orders)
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
            lengths = integers(raw, (dim,), "Periods")
            if np.any(lengths <= 0):
                raise ValueError("Cell counts must be positive.")
            raw = np.diag(lengths)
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


def _path_weights(grid, pbc, pairs, offsets, shells):
    r"""Group paths by their endpoints up to translation and reversal.

    Each pair has unit total weight in its shortest shell. A path equal to
    its reverse modulo the periods visits the same pair twice per orbit.
    """

    def image(d):
        if grid.adjugate is not None:
            return tuple((d @ grid.adjugate) % len(grid.coords))
        return tuple(np.where(pbc, d % grid.periods.diagonal(), d))

    groups = {}
    for b, ((i, j), d) in enumerate(zip(pairs, offsets, strict=True)):
        forward = (i, j, image(d))
        reverse = (j, i, image(-d))
        if i == j and not any(forward[2]):
            continue
        key = (min(forward, reverse), forward == reverse)
        # Shells are in order of increasing length.
        group = groups.setdefault(key, [])
        if not group or shells[group[0]] == shells[b]:
            group.append(b)

    weights = np.zeros(len(pairs))
    for (_, self_inverse), group in groups.items():
        weights[group] = 1.0 / (len(group) * (2 if self_inverse else 1))
    return weights


def realize(grid, pbc, pairs, offsets, shells):
    r"""Cell and bond indices for the paths inside the finite lattice."""
    weights = (
        np.ones(len(pairs))
        if shells is None
        else _path_weights(grid, pbc, pairs, offsets, shells)
    )
    bonds = np.flatnonzero(weights)
    unwrapped = grid.coords[:, None, :] + offsets[bonds]
    if pbc.all():
        source = np.repeat(np.arange(len(grid.coords)), len(bonds))
        target = grid.indices(unwrapped).ravel()
        return source, target, np.tile(bonds, len(grid.coords)), weights

    inside = (unwrapped >= 0) & (unwrapped < grid.periods.diagonal())
    active = np.all(pbc | inside, axis=-1)
    source, column = np.nonzero(active)
    return source, grid.indices(unwrapped[active]), bonds[column], weights
