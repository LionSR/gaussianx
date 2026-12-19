r"""Symmetry sectors of lattice electrons as site maps with one-dimensional characters.

A `SymmetrySector` is the only description of a symmetry that the exact-diagonalization
backends read: a list of QuSpin site maps, each with the integer $q$ of its character
$e^{-2\pi i q / m}$, where $m$ is the order of the map. `lattice_sectors` lists the sectors
of the translations, the site inversion and the spin flip of a `PeriodicLattice`. A larger
group is used by passing other sectors; the solver does not change.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..lattice import PeriodicLattice
from ..vqs.gaussian_sum import translation_perms


@dataclass(frozen=True)
class SymmetrySector:
    r"""One symmetry sector, given by generators and their characters.

    Parameters
    ----------
    name : str
        Label used in results, for example `"k=(0,pi) p=+ S even"`.
    blocks : tuple[tuple[tuple[int, ...], int], ...]
        Pairs `(site_map, q)` in QuSpin's convention: entry `i` of the map is the image of
        site `i`, or `-(image + 1)` when the map also exchanges the two spins. Every group
        element must be a product of powers of the generators in exactly one way, and the
        characters must form a representation of the group that they generate.
    multiplicity : int
        Number of sectors with the same spectrum that this one stands for. For a complete
        list, `sum(multiplicity * dimension)` is the dimension of the full space.
    spin_parity : int or None
        `S % 2` when the sector fixes the parity of the total spin $S$, otherwise `None`.
    star : tuple[int, ...]
        Indices in `lattice.q_grid` of equivalent momenta, representative first. For a
        subgroup of translations only distinct restricted characters are listed.
        Empty when no nontrivial translations survive.
    dimension : int or None
        Dimension of this one block, computed by `symmetry.plan` before diagonalization.
    max_coupling_change : float
        Largest absolute change of a canonical coefficient under any symmetry retained
        by `symmetry.plan`, including those relating different momenta.
    requires_singlet : bool
        Whether the list was restricted using the unique-singlet criterion. The backend
        checks this hypothesis again when the couplings change.
    """

    name: str = "full space"
    blocks: tuple[tuple[tuple[int, ...], int], ...] = ()
    multiplicity: int = 1
    spin_parity: int | None = None
    star: tuple[int, ...] = ()
    dimension: int | None = None
    max_coupling_change: float = field(default=0.0, compare=False)
    requires_singlet: bool = field(default=False, compare=False)

    @property
    def flips_spin(self) -> bool:
        """Whether a generator exchanges the two spins."""
        return any(min(site_map) < 0 for site_map, _ in self.blocks)

    @property
    def is_real(self) -> bool:
        """Whether every character is +1 or -1."""
        return all(2 * q % _signed_order(site_map) == 0 for site_map, q in self.blocks)

    def site_group(self, n_sites: int) -> np.ndarray:
        """Check the generators and return their distinct site permutations without spin exchange."""
        modes = np.array(list(self._character(n_sites)))
        return np.unique(modes[:, :n_sites] % n_sites, axis=0)

    def _character(self, n_sites: int) -> dict[tuple[int, ...], complex]:
        r"""Check the ordered products used by QuSpin, including their phases on both spin species."""
        elements = np.arange(2 * n_sites)[None, :]
        values = np.ones(1, complex)
        generators = []
        for site_map, q in self.blocks:
            p = _mode_map(site_map, n_sites)
            powers = _powers(p)
            order = len(powers)
            if not isinstance(q, (int, np.integer)) or not 0 <= q < order:
                raise ValueError(f"Invalid character q={q} for a generator of order {order}.")
            phase = np.exp(-2j * np.pi * q / order)
            generators.append((p, phase))
            elements = _products(powers, elements)
            if elements is None:
                raise ValueError(f"Generators of {self.name!r} do not give each element exactly once.")
            values = (phase ** np.arange(order)[:, None] * values).ravel()

        # Distinct ordered products need not exhaust the group. Closure under each
        # generator suffices, and at the same time checks every character relation.
        character = dict(zip(map(tuple, elements), values, strict=True))
        for p, phase in generators:
            for image, value in zip(map(tuple, p[elements]), values, strict=True):
                if image not in character:
                    raise ValueError(f"Ordered products of {self.name!r} do not cover the group.")
                if abs(character[image] - phase * value) > 1e-9:
                    raise ValueError(f"Inconsistent characters in {self.name!r}.")
        return character


def _mode_map(site_map, n_sites: int) -> np.ndarray:
    """Lift a site permutation and optional global spin exchange to the two spin blocks."""
    m = np.asarray(site_map)
    sites = np.where(m < 0, -(m + 1), m)
    if not np.issubdtype(m.dtype, np.integer) or not np.array_equal(np.sort(sites), np.arange(n_sites)):
        raise ValueError(f"Expected a permutation of {n_sites} sites.")
    if np.any(m < 0) and not np.all(m < 0):
        raise ValueError("Only a global spin exchange preserves the fixed spin populations.")
    return np.concatenate((sites + n_sites, sites) if m[0] < 0 else (sites, sites + n_sites))


def _powers(p: np.ndarray) -> np.ndarray:
    """List the distinct powers of a permutation, starting at the identity."""
    powers = [np.arange(len(p))]
    while not np.array_equal(image := p[powers[-1]], powers[0]):
        powers.append(image)
    return np.stack(powers)


def _signed_order(site_map) -> int:
    return len(_powers(_mode_map(site_map, len(site_map))))


def _products(powers: np.ndarray, elements: np.ndarray) -> np.ndarray | None:
    """Adjoin powers of one generator, rejecting repeated products."""
    products = powers[:, elements].reshape(-1, elements.shape[1])
    return products if len(set(map(tuple, products))) == len(products) else None


def _generators(group: np.ndarray, n_translations: int) -> tuple[tuple[int, int], ...]:
    """Return pairs of generator index and order, preferring translations and site-centred maps."""
    powers = [_powers(p) for p in group]
    indices = sorted(
        range(1, len(group)),
        key=lambda a: (a >= n_translations, -len(powers[a]), group[a, 0] != 0),
    )

    def extend(elements):
        if len(elements) == len(group):
            return ()
        # A glide can square to a translation. In that case the glide itself
        # must replace the translation among the independent generators.
        for a in indices:
            if len(group) % (len(elements) * len(powers[a])):
                continue
            products = _products(powers[a], elements)
            if products is not None and (rest := extend(products)) is not None:
                return ((a, len(powers[a])), *rest)
        return None

    if (gens := extend(group[:1])) is None:
        raise ValueError("No independent cyclic generators for this group.")
    return gens


def _spin_sectors(lattice, n_dn, n_up, star, blocks, label="", rows=1):
    """Attach the momentum label, star size and, when possible, the two spin parities."""
    if star:
        q = lattice.q_grid[star[0]]
        label = "k=(" + ",".join(f"{x / np.pi:.4g}" for x in q) + ")pi" + label
    flip = tuple(range(-1, -lattice.n_sites - 1, -1))
    for s in (0, 1) if n_dn == n_up and n_up > 0 else (None,):
        name = label + ("" if s is None else f" S {('even', 'odd')[s]}")
        yield SymmetrySector(
            name=name.strip() or "full space",
            blocks=blocks if s is None else (*blocks, (flip, (n_up - s) % 2)),
            multiplicity=max(1, len(star)) * rows,
            spin_parity=s,
            star=star,
        )


def lattice_sectors(
    lattice: PeriodicLattice, n_dn: int, n_up: int, *, inversion: bool = True
) -> tuple[SymmetrySector, ...]:
    r"""List the sectors of translations, site inversion and spin flip; together they cover the whole space.

    Momenta $\mathbf{k}$ and $-\mathbf{k}$ are related by inversion, so one of them is listed with
    multiplicity 2. Inversion maps a momentum to itself only when $2\mathbf{k} = 0$, and only
    there does it split the sector further. The spin flip is used when `n_dn == n_up`. Its
    eigenvalue on a state of total spin $S$ is $(-1)^{N_\uparrow - S}$, which tells even from odd $S$.

    Set `inversion=False` for couplings without inversion symmetry, such as a uniform Peierls field.
    """
    N = lattice.n_sites
    shifts = np.asarray(translation_perms(lattice), dtype=np.int64)
    parity = shifts[:, 0]  # row a sends r_a to 0, hence 0 to -r_a
    gens = _generators(shifts, N)
    use_parity = inversion and bool(np.any(parity != np.arange(N)))

    sectors = []
    for k, (q, q_neg) in enumerate(zip(lattice.q_grid, lattice.q_neg_idx, strict=True)):
        if inversion and q_neg < k:
            continue
        blocks = tuple(
            (tuple(shifts[a].tolist()), round(order * float(q @ lattice.coords[a]) / (2 * np.pi)) % order)
            for a, order in gens
        )
        star = (k, int(q_neg)) if inversion and q_neg != k else (k,)
        for p in (0, 1) if use_parity and q_neg == k else (None,):
            extra = () if p is None else ((tuple(parity.tolist()), p),)
            label = "" if p is None else f" p={'+-'[p]}"
            sectors.extend(_spin_sectors(lattice, n_dn, n_up, star, blocks + extra, label))
    return tuple(sectors)


__all__ = ["SymmetrySector", "lattice_sectors"]
