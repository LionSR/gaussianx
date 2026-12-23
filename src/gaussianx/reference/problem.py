r"""Keys of the reference library: a model on a finite lattice, a sector and a question.

A `Problem` holds physics only. Couplings are coerced to float, $-0$ to $0$ and sequences to
tuples, and fields at their default are left out of the key, so every method and every program
writes the same problem in the same way. A new field needs a default, which must never change
afterwards: then every stored key stays valid.

Sites are numbered row by row, the last coordinate fastest. Each unordered pair of neighbors is
one bond, also on a periodic axis of length two.
"""

from __future__ import annotations

import functools
from itertools import permutations, product
from math import comb, gcd, prod
from typing import Any, ClassVar, Literal

import jax
import msgspec
import numpy as np

from ..experiment import Choice, Config
from ..group import su2
from ..operator.hubbard import Hubbard as HubbardOperator
from ..operator.spin import SpinHamiltonian
from ..operator.terms import fermion_density_density_word, fermion_quadratic_word, local_spin_word

Boundary = Literal["periodic", "open"]

# Displacements of the first and of the second neighbors.
_STEPS = {
    "chain": (((1,),), ((2,),)),
    "square": (((1, 0), (0, 1)), ((1, 1), (1, -1))),
    "triangular": (((1, 0), (0, 1)), ((1, 1),)),
}


# The fields of a struct class. msgspec evaluates the annotations again on every call.
_fields = functools.cache(msgspec.structs.fields)


def _canonicalize(self: msgspec.Struct) -> None:
    """Coerce every field to its annotated type, so `U=4`, `U=4.0` and `U=np.float64(4)` give the same key."""
    for info in _fields(type(self)):
        value = getattr(self, info.name)
        if not isinstance(value, msgspec.Struct):
            value = msgspec.convert(msgspec.to_builtins(value, enc_hook=lambda v: v.tolist()), info.type)
            msgspec.structs.force_setattr(self, info.name, value + 0.0 if isinstance(value, float) else value)


def _without_defaults(value: Any) -> Any:
    """JSON-ready builtins of a struct tree, with the tag of each variant and no field at its default."""
    if not isinstance(value, msgspec.Struct):
        return msgspec.to_builtins(value)
    config = value.__struct_config__
    out = {config.tag_field: config.tag} if config.tag is not None else {}
    for info in _fields(type(value)):
        item = getattr(value, info.name)
        if item != info.default:
            out[info.name] = _without_defaults(item)
    return out


class _Key(Config):
    """Part of a key, with every field coerced to its annotated type."""

    def __post_init__(self) -> None:
        _canonicalize(self)


class Model(Choice):
    """Model and couplings. Add a model as a new subclass, and to `AnyModel`."""

    # Conserved numbers that define a `Sector`.
    numbers: ClassVar[tuple[str, ...]] = ()

    def __post_init__(self) -> None:
        _canonicalize(self)

    def hamiltonian(self, lattice: Lattice) -> Any:
        """The gaussianx operator of the model on `lattice`."""
        raise NotImplementedError


class Hubbard(Model):
    r"""Spin-1/2 fermions with on-site repulsion, and hopping `tp` $= t'$ to second neighbors.

    $$
    H = -t \sum_{\langle ij \rangle \sigma} (c^\dagger_{i\sigma} c_{j\sigma} + \mathrm{h.c.})
    - t' \sum_{\langle\langle ij \rangle\rangle \sigma} (c^\dagger_{i\sigma} c_{j\sigma} + \mathrm{h.c.})
    + U \sum_i n_{i\downarrow} n_{i\uparrow} - \mu \sum_{i\sigma} n_{i\sigma}
    $$
    """

    numbers: ClassVar[tuple[str, ...]] = ("n_dn", "n_up")
    U: float
    t: float = 1.0
    mu: float = 0.0
    tp: float = 0.0

    def hamiltonian(self, lattice: Lattice) -> Any:
        with jax.enable_x64():
            hopping = -(self.t * lattice.bonds(1) + self.tp * lattice.bonds(2)) - self.mu * np.eye(lattice.n_sites)
            return HubbardOperator(jax.numpy.asarray(hopping), self.U)


class SpinlessTV(Model):
    r"""Spinless fermions with repulsion between first neighbors.

    $$
    H = -t \sum_{\langle ij \rangle} (c^\dagger_i c_j + \mathrm{h.c.}) + V \sum_{\langle ij \rangle} n_i n_j
    $$
    """

    numbers: ClassVar[tuple[str, ...]] = ("n",)
    V: float
    t: float = 1.0

    def hamiltonian(self, lattice: Lattice) -> Any:
        with jax.enable_x64():
            bonds = lattice.bonds(1)
            return fermion_quadratic_word(-self.t * bonds) + fermion_density_density_word(self.V * bonds)


class Heisenberg(Model):
    r"""Exchange of spins $\mathbf{S} = \boldsymbol{\sigma} / 2$ with anisotropy `delta` $= \Delta$.

    $$
    H = J \sum_{\langle ij \rangle} h_{ij} + J_2 \sum_{\langle\langle ij \rangle\rangle} h_{ij}
    + J_c \sum_\triangle \mathbf{S}_i \cdot (\mathbf{S}_j \times \mathbf{S}_k), \qquad
    h_{ij} = S^x_i S^x_j + S^y_i S^y_j + \Delta S^z_i S^z_j
    $$

    `delta=0` is the XY model. The chiral term runs over the four counterclockwise triangles of
    every plaquette of the square lattice.
    """

    numbers: ClassVar[tuple[str, ...]] = ("sz",)
    J: float = 1.0
    J2: float = 0.0
    delta: float = 1.0
    Jc: float = 0.0

    def hamiltonian(self, lattice: Lattice) -> Any:
        with jax.enable_x64():
            exchange = self.J * lattice.bonds(1) + self.J2 * lattice.bonds(2)
            if not self.Jc:
                return SpinHamiltonian.xxz_exchange(-exchange, -self.delta * exchange, pauli=False)
            S = np.array(su2.spin_matrices_np(0.5)[:3])
            bonds, triangles = np.argwhere(np.triu(exchange)), lattice.triangles()
            axes, orders = np.repeat(np.arange(3)[:, None], 2, axis=1), np.array(list(permutations(range(3))))
            signs = np.linalg.det(np.eye(3)[orders])
            return local_spin_word(
                np.repeat(bonds, 3, axis=0),
                np.tile(S[axes], (len(bonds), 1, 1, 1)),
                np.outer(exchange[tuple(bonds.T)], (1, 1, self.delta)).ravel(),
            ) + local_spin_word(
                np.repeat(triangles, 6, axis=0),
                np.tile(S[orders], (len(triangles), 1, 1, 1)),
                self.Jc * np.tile(signs, len(triangles)),
            )


class Ising(Model):
    r"""Ising coupling of Pauli matrices in a tilted field; $J > 0$ is ferromagnetic.

    $$
    H = -J \sum_{\langle ij \rangle} \sigma^z_i \sigma^z_j - J_2 \sum_{\langle\langle ij \rangle\rangle} \sigma^z_i \sigma^z_j
    - h_x \sum_i \sigma^x_i - h_z \sum_i \sigma^z_i
    $$
    """

    hx: float
    J: float = 1.0
    hz: float = 0.0
    J2: float = 0.0

    def hamiltonian(self, lattice: Lattice) -> Any:
        with jax.enable_x64():
            couplings = self.J * lattice.bonds(1) + self.J2 * lattice.bonds(2)
            return SpinHamiltonian.transverse_ising(couplings, self.hx, self.hz)


AnyModel = Hubbard | SpinlessTV | Heisenberg | Ising


class Lattice(_Key):
    r"""Finite lattice with one boundary condition per axis.

    Use `chain`, `square`, `triangular` or `tilted`. First neighbors are the axis steps. Second
    neighbors are two steps along a chain, both diagonals of a square, and the diagonal $(1, 1)$
    of the lattice called triangular: equal couplings of both kinds give the isotropic
    triangular lattice, unequal ones the anisotropic triangular lattice.

    Every two-dimensional torus has one form with the periods $(L_x, 0)$ and $(s, L_y)$ where
    $0 \le s < L_x$. `shape` is $(L_x, L_y)$ and `shift` is $s$, so different period vectors of
    the same tilted cell give the same key.
    """

    kind: Literal["chain", "square", "triangular"]
    shape: tuple[int, ...]
    boundary: tuple[Boundary, ...]
    shift: int = 0

    def __post_init__(self) -> None:
        super().__post_init__()
        if not len(self.shape) == len(self.boundary) == (1 if self.kind == "chain" else 2) or min(self.shape) < 1:
            raise ValueError(f"Expected one positive length and one boundary per axis of a {self.kind} lattice.")
        if self.shift and not (all(self.periodic) and len(self.shape) == 2 and 0 < self.shift < self.shape[0]):
            raise ValueError("Only a torus can be tilted, with a shift between 0 and the first length.")

    @classmethod
    def chain(cls, length: int, boundary: Boundary = "periodic") -> Lattice:
        return cls(kind="chain", shape=(length,), boundary=(boundary,))

    @classmethod
    def square(cls, lx: int, ly: int, boundary: Boundary | tuple[Boundary, Boundary] = "periodic") -> Lattice:
        return cls(kind="square", shape=(lx, ly), boundary=(boundary,) * 2 if isinstance(boundary, str) else boundary)

    @classmethod
    def triangular(cls, lx: int, ly: int, boundary: Boundary | tuple[Boundary, Boundary] = "periodic") -> Lattice:
        return msgspec.structs.replace(cls.square(lx, ly, boundary), kind="triangular")

    @classmethod
    def tilted(cls, a: tuple[int, int], b: tuple[int, int], kind: Literal["square", "triangular"] = "square") -> Lattice:
        """Torus with the period vectors `a` and `b`, for example `(2, 2), (2, -2)` with eight sites."""
        det = a[0] * b[1] - a[1] * b[0]
        if det == 0:
            raise ValueError(f"The period vectors {a} and {b} are parallel.")
        ly = gcd(a[1], b[1])
        lx = abs(det) // ly
        # (s, ly) is a period when its coefficients in the basis a, b are integers.
        shift = next(s for s in range(lx) if (s * b[1] - ly * b[0]) % det == 0 == (ly * a[0] - s * a[1]) % det)
        return cls(kind=kind, shape=(lx, ly), boundary=("periodic", "periodic"), shift=shift)

    @property
    def n_sites(self) -> int:
        return prod(self.shape)

    @property
    def periodic(self) -> tuple[bool, ...]:
        return tuple(b == "periodic" for b in self.boundary)

    @property
    def positions(self) -> np.ndarray:
        """Integer coordinates of the sites, shape `(n_sites, n_axes)`."""
        return np.stack(np.unravel_index(np.arange(self.n_sites), self.shape), axis=1)

    def site(self, position: np.ndarray) -> np.ndarray:
        """Site at each integer position, or -1 beyond an open boundary."""
        position, shape = np.array(position), np.array(self.shape)
        if self.shift:
            position[..., 0] -= self.shift * (position[..., 1] // shape[1])
        inside = np.all(np.array(self.periodic) | ((position >= 0) & (position < shape)), axis=-1)
        return np.where(inside, np.ravel_multi_index(tuple(np.moveaxis(position % shape, -1, 0)), self.shape), -1)

    def bonds(self, order: int = 1) -> np.ndarray:
        """Symmetric 0/1 matrix of the pairs of first (`order=1`) or second (`order=2`) neighbors."""
        out = np.zeros((self.n_sites, self.n_sites))
        for step in _STEPS[self.kind][order - 1]:
            target = self.site(self.positions + np.array(step))
            source = np.flatnonzero((target >= 0) & (target != np.arange(self.n_sites)))
            out[source, target[source]] = out[target[source], source] = 1.0
        return out

    def triangles(self) -> np.ndarray:
        """Counterclockwise triples of sites, four on each plaquette of a square lattice."""
        if self.kind != "square" or min(self.shape) < 3:
            raise ValueError("Chiral triples need a square lattice with at least three sites along each axis.")
        corners = np.stack([self.site(self.positions + np.array(c)) for c in ((0, 0), (1, 0), (1, 1), (0, 1))], axis=1)
        corners = corners[np.all(corners >= 0, axis=1)]
        return np.concatenate([corners[:, triple] for triple in ([0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3])])

    def symmetries(self) -> list[np.ndarray]:
        """Site maps that generate the space group: unit translations along periodic axes, then the
        reflections, rotations and axis exchanges that preserve the first and second neighbors."""
        r, axes = self.positions, len(self.shape)
        maps = [self.site(r + e) for e, wrap in zip(np.eye(axes, dtype=int), self.periodic, strict=True) if wrap]
        for axis in permutations(range(axes)):
            for sign in product((1, -1), repeat=axes):
                image = r[:, axis] * np.array(sign)
                maps.append(self.site(image - np.where(self.periodic, 0, image.min(axis=0))))
        bonds = [self.bonds(1), self.bonds(2)]
        return [
            p
            for p in maps
            if np.array_equal(np.sort(p), np.arange(self.n_sites))
            and all(np.array_equal(b[np.ix_(p, p)], b) for b in bonds)
        ]

    def pair_classes(self) -> np.ndarray:
        """Matrix of labels of the site pairs: two pairs share a label when a symmetry relates them.

        The labels count from zero in the order of first appearance, so class 0 holds the pair `(0, 0)`.
        """
        return _pair_classes(self).copy()


@functools.lru_cache
def _pair_classes(lattice: Lattice) -> np.ndarray:
    from scipy.sparse import coo_array
    from scipy.sparse.csgraph import connected_components

    n = lattice.n_sites
    pairs = np.arange(n * n).reshape(n, n)
    images = np.stack([pairs.T, *(pairs[np.ix_(p, p)] for p in lattice.symmetries())]).reshape(-1, n * n)
    source = np.broadcast_to(np.arange(n * n), images.shape)
    links = coo_array((np.ones(images.size), (source.ravel(), images.ravel())), shape=(n * n, n * n))
    _, labels = connected_components(links, directed=False)
    _, first, inverse = np.unique(labels, return_index=True, return_inverse=True)
    return np.argsort(np.argsort(first))[inverse].reshape(n, n)


class Sector(_Key):
    """Conserved numbers: fermions of each spin `n_dn`, `n_up`, spinless fermions `n`, or the total `sz`
    of a spin model. `Sector()` is the whole Hilbert space."""

    n_dn: int | None = None
    n_up: int | None = None
    n: int | None = None
    sz: float | None = None


class Problem(_Key):
    r"""A physical problem, the key of the library.

    `target="ground"` asks for the ground state, and `target="thermal"` for the Gibbs state as a
    function of temperature. The temperature itself is not part of the key: one calculation holds
    either all levels or a table.

    Two ways to write the same problem give one key. The spin flip relates two sectors with `n_dn`
    and `n_up` exchanged, or with opposite `sz`: the key has `n_dn <= n_up` and `sz >= 0`. A
    triangular lattice without a coupling between second neighbors is a square lattice.
    """

    model: AnyModel
    lattice: Lattice
    sector: Sector = Sector()
    target: Literal["ground", "thermal"] = "ground"

    def __post_init__(self) -> None:
        super().__post_init__()
        given = {k for k in Sector.__struct_fields__ if getattr(self.sector, k) is not None}
        if given and given != set(self.model.numbers):
            raise ValueError(f"A sector of {type(self.model).__name__} fixes {self.model.numbers}, not {sorted(given)}.")
        s = self.sector
        if s.sz is not None and s.sz < 0:
            msgspec.structs.force_setattr(self, "sector", Sector(sz=-s.sz))
        elif s.n_dn is not None and s.n_dn > s.n_up:
            msgspec.structs.force_setattr(self, "sector", Sector(n_dn=s.n_up, n_up=s.n_dn))
        if not self.dimension:
            raise ValueError(f"No state on {self.lattice.n_sites} sites has the numbers of {self.sector}.")
        if self.lattice.kind == "triangular" and not any(getattr(self.model, k, 0.0) for k in ("tp", "J2")):
            msgspec.structs.force_setattr(self, "lattice", msgspec.structs.replace(self.lattice, kind="square"))

    @property
    def identity(self) -> dict[str, Any]:
        """The key: every field that differs from its default."""
        return _without_defaults(self)

    @property
    def slug(self) -> str:
        """Readable name, for example `hubbard-U8-square4x4-ppbc-n8_8-ground`."""
        couplings = [
            f"{f.name}{value:g}" for f in _fields(type(self.model)) if (value := getattr(self.model, f.name)) != f.default
        ]
        lattice = self.lattice
        size = "x".join(map(str, lattice.shape)) + (f"s{lattice.shift}" if lattice.shift else "")
        numbers = {k: getattr(self.sector, k) for k in self.model.numbers}
        if None in numbers.values() or not numbers:
            sector = "all"
        else:
            sector = ("sz" if "sz" in numbers else "n") + "_".join(f"{v:g}" for v in numbers.values())
        boundary = "".join(b[0] for b in lattice.boundary) + "bc"
        return "-".join((type(self.model).__name__.lower(), *couplings, lattice.kind + size, boundary, sector, self.target))

    @property
    def dimension(self) -> int:
        """Dimension of the sector."""
        n, s = self.lattice.n_sites, self.sector
        if s == Sector():
            return (4 if isinstance(self.model, Hubbard) else 2) ** n
        if s.sz is not None:
            up = n / 2 + s.sz
            return comb(n, int(up)) if up == int(up) >= 0 else 0
        return prod(comb(n, k) for k in (s.n_dn, s.n_up, s.n) if k is not None)

    def sectors(self) -> list[tuple[Sector, Sector | None]]:
        """The sectors of the whole Hilbert space up to the spin flip, each with its image if that is another sector, else `None`."""
        n = self.lattice.n_sites
        if not self.model.numbers:
            return [(Sector(), None)]
        if isinstance(self.model, SpinlessTV):
            return [(Sector(n=k), None) for k in range(n + 1)]
        if isinstance(self.model, Hubbard):
            pairs = [(Sector(n_dn=a, n_up=b), Sector(n_dn=b, n_up=a)) for b in range(n + 1) for a in range(b + 1)]
        else:
            pairs = [(Sector(sz=k / 2), Sector(sz=-k / 2)) for k in range(n % 2, n + 1, 2)]
        return [(sector, None if image == sector else image) for sector, image in pairs]

    def hamiltonian(self) -> Any:
        """The gaussianx operator, for a method to be compared with the stored results."""
        return self.model.hamiltonian(self.lattice)


__all__ = ["Heisenberg", "Hubbard", "Ising", "Lattice", "Model", "Problem", "Sector", "SpinlessTV"]
