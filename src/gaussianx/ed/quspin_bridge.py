r"""Exact diagonalization with QuSpin (`gaussianx[quspin]`).

- `operator_sum_to_quspin_spec` translates a gaussianx operator into QuSpin's static list, without importing QuSpin.
- `build_quspin_basis`, `to_quspin_hamiltonian` and `quspin_ground_state` construct bases with symmetries,
  matrices and their lowest states.
- `QuSpinEDBackend` implements the `MatterBackend` protocol for the effective Hubbard Hamiltonian of electrons
  dressed by phonons, in the full space of fixed $(N_\downarrow, N_\uparrow)$ or in the sectors that
  `gaussianx.ed.symmetry.plan` returns.

QuSpin is imported by the functions that need it, so `import gaussianx.ed` works without it.
"""

from __future__ import annotations

import contextlib
import math
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from functools import cache, cached_property
from itertools import product
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..vqs.exact_sector import SpinSectorSpace
from ..vqs.matter_backend import (
    CouplingLayer,
    EffectiveHubbardHamiltonian,
    MatterMoments,
    PairCorrelations,
    SectorMatrices,
    SparseTerms,
)
from ..operator.normal_form import (
    FermionCanonical,
    SpinCanonical,
    local_spin_matrices,
    to_scalar,
    canonicalize_fermion,
    canonicalize_spin,
    classify_operator,
)
from ..results import NotConverged
from .sectors import SymmetrySector, _ground_state_is_singlet, _sector_couplings


def _require_quspin():
    """Import `quspin`, `quspin.basis` and `quspin.operators`, or say how to install them."""
    try:
        import quspin
        from quspin import basis as qs_basis
        from quspin import operators as qs_operators
    except ImportError as exc:
        raise ImportError(
            "quspin is required for gaussianx.ed QuSpin helpers; "
            "install the optional 'quspin' extra (`uv pip install -e '.[quspin]'`)."
        ) from exc
    return quspin, qs_basis, qs_operators


# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class QuSpinOperatorSpec:
    """An operator as QuSpin reads it, with the space on which it acts.

    Attributes
    ----------
    kind : {"fermion", "spin"}
        What occupies the sites.
    n_sites : int
        Number of lattice sites.
    static : list[list]
        QuSpin's static list `[[opstr, [[coeff, i, ...], ...]], ...]`.
    spinful : bool
        Whether the fermions have a spin. Operator strings then have the form `up|down`.
    spin : float or None
        Length $S$ of the spins, `None` for fermions.
    pauli : bool
        Whether `x`, `y` and `z` are Pauli matrices. Otherwise they are the components of the spin.
    """

    kind: str
    n_sites: int
    static: list[list[Any]]
    spinful: bool = False
    spin: float | None = None
    pauli: bool = False

    @property
    def n_modes(self) -> int:
        """Number of spin orbitals of fermions, or number of spins."""
        return self.n_sites * (1 + self.spinful)


# An operator string, its sites or modes, and a coefficient.
type _Term = tuple[str, tuple[int, ...], complex]


def _static_list(terms: Iterable[_Term], tol: float) -> list[list[Any]]:
    """Add the coefficients of equal products, and group those above `tol` by operator string."""
    total: dict[tuple[str, tuple[int, ...]], complex] = {}
    for opstr, sites, coeff in terms:
        total[opstr, sites] = total.get((opstr, sites), 0.0) + coeff
    static: dict[str, list[list[Any]]] = {}
    for opstr, sites in sorted(total):
        if abs(total[opstr, sites]) > tol:
            static.setdefault(opstr, []).append([to_scalar(total[opstr, sites]), *sites])
    return [[opstr, rows] for opstr, rows in static.items()]


def _up_before_down(opstr: str, modes: tuple[int, ...], coeff: complex, n_sites: int) -> _Term:
    """Order a product on spin orbitals, of which the first `n_sites` have spin down, as `up|down`.

    Operators of equal spin keep their order. Each exchange of two operators `+` or `-` changes the sign.
    """
    up = [k for k, mode in enumerate(modes) if mode >= n_sites]
    down = [k for k, mode in enumerate(modes) if mode < n_sites]
    exchanges = sum(d < u and "n" not in (opstr[d], opstr[u]) for d in down for u in up)
    ordered = "|".join("".join(opstr[k] for k in spin) for spin in (up, down))
    return ordered, tuple(modes[k] % n_sites for k in up + down), (-1) ** exchanges * coeff


def _fermion_static(canon: FermionCanonical, tol: float) -> list[list[Any]]:
    """Return the static list of a fermionic operator."""
    # With spin, the constant starts on the first mode with spin up, which `_up_before_down` turns into `I|`.
    terms: list[_Term] = [("I", (canon.n_sites if canon.spinful else 0,), canon.constant)]
    terms += [("n", (i,), coeff) if i == j else ("+-", (i, j), coeff) for i, j, coeff in canon.one_body]
    tables = {
        "++": canon.pair_create,
        "--": canon.pair_annihilate,
        "nn": canon.density_density,
        "+-+-": canon.bilinear_products,
        "++--": canon.two_body_normal,
    }
    terms += [(opstr, tuple(modes), coeff) for opstr, rows in tables.items() for *modes, coeff in rows]
    if canon.spinful:
        terms = [_up_before_down(*term, canon.n_sites) for term in terms]
    return _static_list(terms, tol)


def _spin_static(canon: SpinCanonical, tol: float) -> tuple[list[list[Any]], bool]:
    """Return the static list of a spin operator, and whether its `x`, `y` and `z` are Pauli matrices."""
    half = abs(canon.spin - 0.5) < 1e-9
    pauli = canon.pauli and half
    X, Y, Z = local_spin_matrices(canon.spin, pauli=pauli)
    # QuSpin has `x` and `y` for spin 1/2 only.
    names = {"x": X, "y": Y, "z": Z} if half else {"+": X + 1j * Y, "-": X - 1j * Y, "z": Z}
    names["I"] = np.eye(len(Z))

    @cache  # many terms share a few matrices
    def expand(data: bytes) -> list[tuple[str, complex]]:
        matrix = np.frombuffer(data, dtype=complex).reshape(Z.shape)
        weights = {name: np.vdot(op, matrix) / np.vdot(op, op).real for name, op in names.items()}
        rest = matrix - sum(weights[name] * op for name, op in names.items())
        if np.linalg.norm(rest) > 1e-10 * np.linalg.norm(matrix):
            raise ValueError(
                f"A local_product matrix for spin {canon.spin} is not a sum of 1, S+, S- and Sz, "
                "which are all that QuSpin has; use gaussianx.fock."
            )
        return [(name, weight) for name, weight in weights.items() if abs(weight) > tol]

    terms: list[_Term] = [("I", (0,), canon.constant)]
    for sites, matrices, coeff in canon.factor_terms:
        for choice in product(*(expand(matrix.tobytes()) for matrix in matrices)):
            acting = [(name, site) for (name, _), site in zip(choice, sites, strict=True) if name != "I"]
            opstr = "".join(name for name, _ in acting) or "I"
            weight = coeff * math.prod(w for _, w in choice)
            terms.append((opstr, tuple(site for _, site in acting) or (0,), weight))
    return _static_list(terms, tol), pauli


def operator_sum_to_quspin_spec(
    op: Any,
    *,
    spinful: bool | None = None,
    n_modes: int | None = None,
    n_sites: int | None = None,
    spin: float | None = None,
    pauli: bool | None = None,
    tol: float = 1e-14,
) -> QuSpinOperatorSpec:
    r"""Translate a gaussianx operator into QuSpin's static list, without importing QuSpin.

    `op` is an `OperatorSum`, `OperatorWord`, `Hubbard`, `QuadraticFermion`, `SpinHamiltonian`,
    `Schwinger1D`, or an `EffectiveHubbardHamiltonian` with `peierls_omega == 0`. For fermions with
    spin, the order of the modes changes from down before up to QuSpin's `up|down` (`"+-|"`,
    `"n|n"`, `"+|+"`, ...).
    """
    if classify_operator(op) == "fermion":
        canon = canonicalize_fermion(op, spinful=spinful, n_modes=n_modes, n_sites=n_sites, tol=tol)
        static = _fermion_static(canon, tol)
        return QuSpinOperatorSpec(kind="fermion", n_sites=canon.n_sites, static=static, spinful=canon.spinful)
    canon = canonicalize_spin(op, n_sites=n_sites, spin=spin, pauli=pauli, tol=tol)
    static, pauli = _spin_static(canon, tol)
    return QuSpinOperatorSpec(kind="spin", n_sites=canon.n_sites, static=static, spin=canon.spin, pauli=pauli)


def quspin_eta_squared(
    sublattice: Sequence[int] | Array,
    *,
    n_particles: tuple[int, int] | None = None,
) -> QuSpinOperatorSpec:
    r"""Hubbard pseudospin Casimir, with one staggered sign per site.

    For $L$ sites, set $\eta_z=(N-L)/2$ and
    $\eta^+=\sum_i \epsilon_i c^\dagger_{i\uparrow}c^\dagger_{i\downarrow}$.
    The operator

    $$
    \boldsymbol{\eta}^2=\eta^+\eta^-+\eta_z(\eta_z-1)
    $$

    commutes with the Hubbard Hamiltonian for real hopping between opposite
    sublattices, uniform onsite interaction and uniform chemical potential.
    Within a given particle sector its eigenvalues are $\eta(\eta+1)$.

    Parameters
    ----------
    sublattice
        Signs $\epsilon_i=\pm1$, for example `lattice.sublattice_signs()`.
    n_particles
        Optional fixed $(N_\downarrow,N_\uparrow)$. This replaces the
        $\eta_z$ term by a constant. Use that specification only in the
        indicated particle sector. Omitting it gives the full operator.

    Returns
    -------
    QuSpinOperatorSpec
        Spinful static list for `to_quspin_hamiltonian`. At half filling
        the fixed-sector expression consists solely of staggered pair hops.
    """
    signs = np.asarray(sublattice)
    if signs.ndim != 1 or not signs.size or not np.isrealobj(signs) or not np.isin(signs, (-1, 1)).all():
        raise ValueError("Provide a nonempty vector of sublattice signs ±1.")
    L = signs.size
    if n_particles is None:
        # Expand (N-L)(N-L-2)/4 using n_i^2 = n_i for individual modes.
        constant = L * (L + 2) / 4
        diagonal = tuple((i, i, -(2 * L + 1) / 4) for i in range(2 * L))
        density = tuple((i, j, 0.5) for i in range(2 * L) for j in range(i + 1, 2 * L))
    else:
        numbers = np.asarray(n_particles)
        if (numbers.shape != (2,) or not np.issubdtype(numbers.dtype, np.integer)
                or not np.all((0 <= numbers) & (numbers <= L))):
            raise ValueError("Expected integer populations (down, up) between 0 and the site count.")
        m = (int(numbers.sum()) - L) / 2
        constant, diagonal, density = m * (m - 1), (), ()
    canon = FermionCanonical(
        n_modes=2 * L, spinful=True, constant=constant, one_body=diagonal,
        pair_create=(), pair_annihilate=(), density_density=density, bilinear_products=(),
        two_body_normal=tuple(
            (L + i, i, j, L + j, float(x * y))
            for i, x in enumerate(signs) for j, y in enumerate(signs)
        ),
    )
    return QuSpinOperatorSpec(kind="fermion", n_sites=L, static=_fermion_static(canon, tol=0.0), spinful=True)


# ---------------------------------------------------------------------------
# Bases, matrices and ground states
# ---------------------------------------------------------------------------


def _symmetry_blocks(
    n_sites: int,
    *,
    kblock: int | tuple[Any, int] | None = None,
    pblock: int | tuple[Any, int] | None = None,
    zblock: int | tuple[Any, int] | None = None,
    blocks: Mapping[str, tuple[Any, int]] | None = None,
) -> dict[str, tuple[np.ndarray, int]]:
    """Return the map of the sites and the sector of every block, as QuSpin's general bases take them."""
    sites = np.arange(n_sites)
    found = dict(blocks or {})
    chain = ("kblock", kblock, (sites + 1) % n_sites), ("pblock", pblock, sites[::-1]), ("zblock", zblock, -1 - sites)
    for name, block, image in chain:
        if isinstance(block, tuple):
            found[name] = block
        elif name == "kblock" and block is not None:
            found[name] = image, block
        elif block is not None:
            if block not in (-1, 0, 1):
                raise ValueError(f"{name} is 0 or 1 (even), -1 (odd) or a pair (site map, sector), got {block!r}.")
            found[name] = image, int(block == -1)
    for name, block in found.items():
        if not (isinstance(block, tuple) and len(block) == 2):
            raise ValueError(f"Symmetry block {name!r} must be a pair (site map, sector), got {block!r}.")
    return {name: (np.asarray(image, dtype=np.int64), int(sector)) for name, (image, sector) in found.items()}


def build_quspin_basis(
    op: Any = None,
    *,
    kind: str | None = None,
    n_sites: int | None = None,
    spinful: bool | None = None,
    n_particles: int | tuple[int, int] | None = None,
    Nup: int | None = None,
    double_occupancy: bool = True,
    kblock: int | tuple[Any, int] | None = None,
    pblock: int | tuple[Any, int] | None = None,
    zblock: int | tuple[Any, int] | None = None,
    blocks: Mapping[str, tuple[Any, int]] | None = None,
) -> Any:
    r"""Construct a QuSpin `spinful_fermion_basis_general`, `spinless_fermion_basis_general` or `spin_basis_general`.

    Parameters
    ----------
    op : operator or QuSpinOperatorSpec, optional
        The basis is that of the space on which `op` acts.
    kind, n_sites, spinful
        The space, if there is no `op`: `n_sites` sites with a `"fermion"` or a `"spin"` 1/2. By default fermions
        are `spinful` if `n_particles` is a pair. With an operator, `n_sites` and `spinful` are the options of
        `operator_sum_to_quspin_spec`.
    n_particles : int or tuple[int, int], optional
        Number of fermions, or the numbers $(N_\downarrow, N_\uparrow)$ in the order of `NOTATION.md`.
        QuSpin's own `Nf` has the reverse order.
    Nup : int, optional
        Number of spins that point up, for spins 1/2.
    double_occupancy : bool
        Whether two fermions of opposite spin can share a site.
    kblock, pblock, zblock, blocks
        Symmetries, each a pair of a map of the sites and a sector; `blocks` holds further ones by name. An integer
        stands for a symmetry of a chain: the translation by one site (`kblock`), the reflection (`pblock`) and
        the exchange of spin up and down (`zblock`). The last two are 0 or 1 in the even sector and -1 in the odd one.
    """
    _, qs_basis, _ = _require_quspin()
    if op is None:
        if kind not in ("fermion", "spin") or n_sites is None:
            raise ValueError(f"Pass an operator, or n_sites and kind='fermion' or 'spin', got {n_sites=} and {kind=}.")
        if kind == "spin":
            op = QuSpinOperatorSpec(kind, n_sites, [], spin=0.5, pauli=True)
        else:
            spinful = isinstance(n_particles, tuple) if spinful is None else spinful
            op = QuSpinOperatorSpec(kind, n_sites, [], spinful=spinful)
    elif not isinstance(op, QuSpinOperatorSpec):
        op = operator_sum_to_quspin_spec(op, n_sites=n_sites, spinful=spinful)
    if (Nup if op.kind == "fermion" else n_particles) is not None:
        raise ValueError("n_particles is a number of fermions, and Nup a number of spins.")
    N = op.n_sites
    symmetries = _symmetry_blocks(N, kblock=kblock, pblock=pblock, zblock=zblock, blocks=blocks)
    if op.kind == "spin":
        levels = len(local_spin_matrices(op.spin, pauli=op.pauli)[0])  # an error unless 2S is an integer
        spin = str(Fraction(levels - 1, 2))  # '1/2', '1', '3/2', ...
        up = None if Nup is None else int(Nup)
        return qs_basis.spin_basis_general(N, Nup=up, S=spin, pauli=op.pauli, **symmetries)
    if not op.spinful:
        if isinstance(n_particles, tuple):
            raise ValueError("A pair n_particles=(n_dn, n_up) needs fermions with spin.")
        total = None if n_particles is None else int(n_particles)
        return qs_basis.spinless_fermion_basis_general(N, Nf=total, **symmetries)
    if n_particles is None:
        numbers = None
    elif isinstance(n_particles, tuple):
        n_dn, n_up = map(int, n_particles)
        numbers = n_up, n_dn
    else:
        total = int(n_particles)
        numbers = [(n_up, total - n_up) for n_up in range(max(0, total - N), min(N, total) + 1)]
    return qs_basis.spinful_fermion_basis_general(
        N, Nf=numbers, double_occupancy=double_occupancy, block_order=list(symmetries), **symmetries
    )


def basis_occupations(basis: Any) -> np.ndarray:
    r"""Return the bit of every site in every state of a QuSpin basis with two states per site.

    The result has shape `(basis.Ns, n_columns)` and integer entries 0 or 1. For a spin-1/2 or
    spinless fermion basis the columns are the sites. A spinful fermion basis has $2N$ columns
    in gaussianx order, all $\downarrow$ sites before all $\uparrow$ sites, although QuSpin
    stores the $\uparrow$ bits first. Each state integer has its first site in the highest bit.

    QuSpin applies the creation operators of a state in the opposite order as `gaussianx.fock`. Its amplitude of
    a state with $n$ spinless fermions therefore has the additional sign $(-1)^{n(n-1)/2}$, and with spin the
    product of these signs for the numbers $N_\downarrow$ and $N_\uparrow$.
    """
    if int(basis.sps) != 2:
        raise ValueError(f"Expected two states per site, got {basis.sps}.")
    # `basis.N` counts bits, which is 2N for a spinful basis.
    bits = (np.asarray(basis.states)[:, None] >> np.arange(int(basis.N) - 1, -1, -1)) & 1
    if type(basis).__name__.startswith("spinful_fermion_basis"):  # the general and 1d bases share the layout
        up, down = np.split(bits, 2, axis=1)
        bits = np.concatenate((down, up), axis=1)
    return bits


def to_quspin_hamiltonian(
    op: Any,
    *,
    basis: Any = None,
    spinful: bool | None = None,
    n_modes: int | None = None,
    n_sites: int | None = None,
    spin: float | None = None,
    pauli: bool | None = None,
    dtype: Any = None,
    check_symm: bool = False,
    check_herm: bool = False,
    check_pcon: bool = False,
    tol: float = 1e-14,
    **sector: Any,
) -> Any:
    r"""Convert a gaussianx operator into a QuSpin `hamiltonian` object.

    `op` is a `QuSpinOperatorSpec`, or an operator that `operator_sum_to_quspin_spec` translates with the options
    `spinful`, `n_modes`, `n_sites`, `spin`, `pauli` and `tol`. If no `basis` is given, `build_quspin_basis` makes it
    from the other options `sector`, such as `n_particles` or `blocks`.

    With `dtype=None`, the matrix uses complex double precision for symmetry blocks, complex coefficients
    or any term with an odd number of $S^y$ factors. Otherwise it uses real double precision.
    """
    _, _, qs_operators = _require_quspin()
    if not isinstance(op, QuSpinOperatorSpec):
        op = operator_sum_to_quspin_spec(
            op, spinful=spinful, n_modes=n_modes, n_sites=n_sites, spin=spin, pauli=pauli, tol=tol
        )
    if basis is None:
        basis = build_quspin_basis(op, **sector)
    elif sector:
        raise TypeError(f"The options {sorted(sector)} are for the construction of a basis, and `basis` is given.")
    if dtype is None:
        # A product with an odd number of S^y factors is imaginary in the z basis.
        real = all(
            opstr.count("y") % 2 == 0 and all(abs(np.imag(row[0])) <= 1e-15 for row in rows)
            for opstr, rows in op.static
        )
        dtype = np.float64 if real and not basis.blocks else np.complex128
    checks = {"check_symm": check_symm, "check_herm": check_herm, "check_pcon": check_pcon}
    return qs_operators.hamiltonian(op.static, [], basis=basis, dtype=dtype, **checks)


def quspin_ground_state(
    op: Any,
    *,
    k: int = 1,
    tol: float = 1e-10,
    maxiter: int = 1000,
    v0: Any = None,
    seed: int = 0,
    below: np.ndarray | None = None,
    dense_threshold: int = 64,
    **options: Any,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Compute the lowest `k` eigenpairs of a gaussianx operator or of a matrix in a QuSpin basis.

    `op` is a gaussianx operator, a QuSpin `hamiltonian`, or a SciPy sparse matrix or
    `LinearOperator`, such as `quantum_operator.tocsr(pars)`. A gaussianx operator is converted by
    `to_quspin_hamiltonian` with the `options`, for example `n_particles` or `basis`.

    Matrices of at most `dense_threshold` states (or `k + 1`) are diagonalized densely, larger ones with
    ARPACK `eigsh(k=k, which='SA')`, started from a normal vector drawn with `seed`, or
    from `v0`. The iteration keeps the symmetry of `v0`: from the ground state at other
    parameters it can return an excited state if the new ground state has another symmetry.
    The residual norms are at most `tol` times the size of the energies, or at rounding accuracy.
    ARPACK first stores 40 vectors, or `2 * k + 1`, which is fastest. This can stall on nearly
    degenerate lowest levels, such as those of electrons that hardly move, so after 100 restarts
    it begins again with 120 vectors, or `4 * k`. Raises `NotConverged` if `maxiter` restarts are
    not enough then.
    Returns `(E0, psi0)` when `k == 1`, or `(evals, evecs)` of shapes `(k,)` and `(D, k)`
    when `k > 1`, as NumPy arrays, which keep double precision also when `jax_enable_x64`
    is off.

    With the lowest states in `below`, one normalized vector or orthonormal columns, and `k == 1`,
    the next level is returned, from the Hamiltonian with these states moved to a higher energy.
    Unlike `k = 2` from one start vector, this finds further states of the same energy.
    """
    from scipy.sparse import issparse
    from scipy.sparse.linalg import ArpackNoConvergence, LinearOperator, eigsh

    _, _, qs_operators = _require_quspin()
    k_int = int(k)
    if k_int < 1 or (below is not None and k_int != 1):
        raise ValueError(f"k must be >= 1, and 1 with `below`, got {k}.")

    if isinstance(op, qs_operators.hamiltonian) or issparse(op) or isinstance(op, LinearOperator):
        if options:
            raise TypeError(f"The options {sorted(options)} apply to gaussianx operators, not to a matrix.")
        H = op.tocsr() if isinstance(op, qs_operators.hamiltonian) else op
    else:
        H = to_quspin_hamiltonian(op, **options).tocsr()

    dim = int(H.shape[0])
    below = np.empty((dim, 0)) if below is None else np.reshape(below, (dim, -1))
    skip = below.shape[1]
    if dim <= max(int(dense_threshold), k_int + 1):
        dense = H.toarray() if issparse(H) else H @ np.eye(dim, dtype=H.dtype)
        evals, evecs = np.linalg.eigh(dense)
        evals, evecs = evals[skip : skip + k_int], evecs[:, skip : skip + k_int]
    else:
        if v0 is None:
            v0 = np.random.default_rng(seed + skip).normal(size=dim)
        v0 = np.asarray(v0).ravel()
        v0 = (v0 if np.issubdtype(H.dtype, np.complexfloating) else np.real(v0)).astype(H.dtype)
        bra = below.conj().T

        def project(x: np.ndarray) -> np.ndarray:
            return x - below @ (bra @ x) if skip else x

        v0 = project(v0)
        # ARPACK first multiplies `v0` by the matrix, which removes a level of energy zero from it
        # (https://github.com/scipy/scipy/issues/26823). It gets the matrix minus `top` instead. The lowest wanted
        # level is at most the energy of `v0`, so it lies below `top`; the states in `below` are moved to `top`.
        top = float(1.1 * np.linalg.norm(H @ v0) / np.linalg.norm(v0)) or 1.0
        shifted = LinearOperator(H.shape, dtype=H.dtype, matvec=lambda x: project(H @ project(x) - top * x))
        for ncv, restarts in ((max(40, 2 * k_int + 1), min(100, maxiter)), (max(120, 4 * k_int), maxiter)):
            try:
                evals, evecs = eigsh(
                    shifted, k=k_int, which="SA", tol=float(tol), maxiter=restarts, v0=v0, ncv=min(dim, ncv)
                )
                break
            except ArpackNoConvergence as error:
                failure = str(error)  # the exception itself would keep ARPACK's vectors in memory
        else:
            raise NotConverged(f"Exact ground state of {dim} states: {failure}")
        evals = evals + top
        order = np.argsort(evals)
        evals, evecs = evals[order], evecs[:, order]
        if k_int > 1:  # ARPACK's vectors of a degenerate level of a complex matrix are not orthogonal
            evecs = np.linalg.qr(evecs)[0]

    if k_int == 1:
        return np.real(evals[0]), evecs[:, 0]
    return np.real(evals), evecs


@dataclass(frozen=True)
class QuSpinEDConfig:
    """Eigensolver settings of `QuSpinEDBackend`.

    Sectors of at most `dense_threshold` states are diagonalized densely. `tol` bounds the
    ARPACK tolerance from above, `maxiter` limits its restarts, and `seed` fixes the start vector.
    """

    dense_threshold: int = 64
    tol: float = 1e-12
    maxiter: int = 1000
    seed: int = 0


class SectorEnergy(NamedTuple):
    """Lowest energy of one sector, with its dimension."""

    sector: SymmetrySector
    dimension: int
    energy: float


@dataclass(frozen=True, eq=False)
class SectorState:
    r"""Electronic state in one symmetry sector, as returned by `QuSpinEDBackend`.

    Parameters
    ----------
    psi : numpy.ndarray or jax.Array
        Amplitudes in the QuSpin basis of `sector`; a JAX array during and after `evolve_td_ngsed`.
    sector : SymmetrySector
        The sector of the state; `sector.name` gives momentum, inversion parity and the parity of $S$.
    energies : tuple[SectorEnergy, ...]
        Lowest energy of every sector that was solved, in increasing order.
    degenerate : bool
        True when another of the solved sectors, or a symmetry-related row, has the same
        lowest energy. Correlations that are not invariant under the symmetry then depend on
        which of the states is used. A degeneracy inside one sector is not detected.
    """

    psi: np.ndarray
    sector: SymmetrySector
    energies: tuple[SectorEnergy, ...] = ()
    degenerate: bool = False


class _SectorOperators:
    """QuSpin basis of one sector and its `SectorMatrices`. A new Hamiltonian changes only the coefficients."""

    def __init__(self, n_sites: int, n_dn: int, n_up: int, sector: SymmetrySector) -> None:
        self.n_sites, self.sector = n_sites, sector
        self.group = sector.site_group(n_sites)
        if sector.flips_spin and n_dn != n_up:
            raise ValueError("Spin exchange requires equal spin populations.")
        with warnings.catch_warnings():
            # site_group has checked the ordered products and character relations,
            # including for generators that do not commute.
            warnings.filterwarnings("ignore", message="using non-commuting symmetries")
            self.basis = build_quspin_basis(
                kind="fermion",
                n_sites=n_sites,
                n_particles=(n_dn, n_up),
                blocks={f"g{i}": block for i, block in enumerate(sector.blocks)} or None,
            )
        if sector.dimension is not None and sector.dimension != self.dimension:
            raise ValueError(
                f"Sector {sector.name!r} has dimension {self.dimension} in QuSpin, "
                f"expected {sector.dimension} from its character."
            )
        # label of the orbit of each pair of sites (i, j) under the site permutations
        self.orbit = (self.group[:, :, None] * n_sites + self.group[:, None, :]).min(axis=0)
        self.hops = np.zeros((n_sites, n_sites), dtype=bool)
        self.current = False
        self.matrices: SectorMatrices | None = None
        self.jax_matrices: SectorMatrices | None = None
        self._pairs: dict[tuple[tuple[int, int], ...], _PairOrbits] = {}

    @property
    def dimension(self) -> int:
        return int(self.basis.Ns)

    def prepare(self, H_eff: EffectiveHubbardHamiltonian) -> tuple[SectorMatrices, np.ndarray]:
        """Return the matrices of the sector and `hubbard_couplings(H_eff)`.

        The matrices are made again only when `H_eff` has hops or currents that they lack. Raises when the couplings
        lack a symmetry of the sector.
        """
        couplings = _sector_couplings(H_eff, self.n_sites)
        names = ("hopping", "hopping", "density interaction", "on-site interaction", "on-site energy")
        for name, M in zip(names, couplings, strict=True):
            defect = float(np.max(np.abs(M - M.ravel()[self.orbit])))
            if defect > 1e-9 * max(1.0, float(np.max(np.abs(couplings)))):
                raise ValueError(
                    f"Sector {self.sector.name!r} uses a symmetry that the {name} lacks (defect {defect:.1e})."
                )
        couplings[CouplingLayer.HOP_IM][self.orbit == self.orbit.T] = 0.0  # real by symmetry
        current = bool(np.any(couplings[CouplingLayer.HOP_IM]))
        hops = (couplings[CouplingLayer.HOP_RE] != 0) | (couplings[CouplingLayer.HOP_IM] != 0)
        if self.matrices is None or np.any(hops & ~self.hops) or (current and not self.current):
            self.hops, self.current = self.hops | hops, self.current or current
            self.matrices, self.jax_matrices = self._make_matrices(), None
        return self.matrices, couplings

    def _make_matrices(self) -> SectorMatrices:
        """Sum the hops over their symmetry orbits, and with a spin flip also over both spins."""
        N, flips = self.n_sites, self.sector.flips_spin
        real = self.sector.is_real and not self.current
        operators, coupling, averages = [], [], []
        for label in np.unique(np.minimum(self.orbit, self.orbit.T)[self.hops]).tolist():
            a, b = divmod(label, N)
            forward = self.orbit == label
            backward = forward.T
            # t_ij c_i^dag c_j + h.c. = Re t (c_i^dag c_j + h.c.) + Im t (i c_i^dag c_j + h.c.)
            parts = [(CouplingLayer.HOP_RE, 1.0 * (forward | backward))]
            if not real and not np.array_equal(forward, backward):
                parts.append((CouplingLayer.HOP_IM, 1.0j * forward - 1.0j * backward))
            for layer, weights in parts:
                rows = [[weights[i, j].item(), i, j] for i, j in np.argwhere(weights).tolist()]
                for spins in ((0, 1),) if flips else ((0,), (1,)):  # down is 0
                    average = np.zeros((2, N, N), dtype=np.complex128)
                    average[list(spins)] = weights.conj() / (len(rows) * len(spins))
                    operators.append([[("|+-", "+-|")[spin], rows] for spin in spins])
                    coupling.append((layer, a, b))
                    averages.append(average)
        maps = np.hstack([self.group, self.group + N])
        if flips:
            maps = np.vstack([maps, np.roll(maps, N, axis=1)])
        return SectorMatrices(
            hops=self.sparse_terms(operators, real=real),
            coupling=np.array(coupling, dtype=np.int64).reshape(-1, 3),
            averages=np.moveaxis(np.array(averages, dtype=np.complex128).reshape(-1, 2, N, N), 0, -1),
            local=np.where(self.hops | np.eye(N, dtype=bool), np.eye(N), np.nan),
            occupied=basis_occupations(self.basis).astype(np.float64),
            maps=maps,
        )

    def sparse_terms(self, operators: Sequence[list[list[Any]]], *, real: bool) -> SparseTerms:
        """Let QuSpin build the matrices of `operators`, given as static lists, in this sector."""
        from scipy import sparse

        *_, qs_operators = _require_quspin()
        static = {str(k): operator for k, operator in enumerate(operators)}
        with warnings.catch_warnings():
            # characters +1 and -1 leave imaginary parts of the order of rounding errors
            warnings.filterwarnings("ignore", message="attempting to use real type")
            built = qs_operators.quantum_operator(
                static,
                basis=self.basis,
                shape=(self.dimension,) * 2,  # for an empty list
                dtype=np.float64 if real else np.complex128,
                check_symm=False,
                check_herm=False,
                check_pcon=False,
            )
        parts = [sparse.coo_matrix((self.dimension,) * 2)] * len(static)
        for k, key in enumerate(static):
            with contextlib.suppress(KeyError):  # QuSpin leaves out matrices that vanish
                parts[k] = built.get_operators(key).tocoo()

        def merged(arrays: list[np.ndarray], dtype: Any) -> np.ndarray:
            return np.concatenate([np.zeros(0, dtype), *arrays]).astype(dtype)

        rows, cols = merged([m.row for m in parts], np.int32), merged([m.col for m in parts], np.int32)
        data = merged([m.data for m in parts], np.complex128)
        term = np.repeat(np.arange(len(parts), dtype=np.int32), [m.nnz for m in parts])
        order = np.argsort(rows, kind="stable")
        if not np.any(data.imag):
            data = data.real
        return SparseTerms(*(x[order] for x in (rows, cols, data, term)), n_terms=len(parts))

    def matrix(self, H_eff: EffectiveHubbardHamiltonian) -> Any:
        """Return `H_eff` without its constant as a SciPy matrix in this sector."""
        from scipy import sparse

        matrices, couplings = self.prepare(H_eff)
        coefficients, diagonal = matrices.coefficients(couplings)
        hops = matrices.hops
        elements = coefficients[hops.term] * hops.data
        hopping = sparse.csr_matrix((elements, (hops.rows, hops.cols)), shape=(self.dimension,) * 2)
        return hopping + sparse.diags(diagonal)

    def to_jax(self) -> SectorMatrices:
        """Return the matrices as JAX arrays; they have no hops before the first `prepare`."""
        if self.jax_matrices is None:
            self.matrices = self.matrices or self._make_matrices()
            self.jax_matrices = _to_jax(self.matrices)
        return self.jax_matrices

    def pair_orbits(self, bonds: tuple[tuple[int, int], ...]) -> _PairOrbits:
        """Return the orbits of the pair correlations between `bonds`, kept for later calls."""
        if bonds not in self._pairs:
            self._pairs[bonds] = _PairOrbits(self, bonds)
        return self._pairs[bonds]

    def expect(self, psi: np.ndarray, static: list[list[Any]]) -> complex:
        """Return the expectation value of an operator that keeps the sector, without building its matrix."""
        op_list = [[opstr, sites, coeff] for opstr, rows in static for coeff, *sites in rows]
        return complex(np.vdot(psi, self.basis.inplace_Op(psi, op_list, psi.dtype)))

    def ground(
        self,
        H_eff: EffectiveHubbardHamiltonian,
        *,
        tol: float,
        config: QuSpinEDConfig,
        below: np.ndarray | None = None,
    ) -> tuple[float, np.ndarray]:
        """Return the lowest energy without the constant, and its state; raise if ARPACK does not converge.

        With the lowest states in `below`, return the next one instead.
        """
        energy, psi = quspin_ground_state(
            self.matrix(H_eff),
            tol=tol,
            maxiter=config.maxiter,
            seed=config.seed,
            below=below,
            dense_threshold=config.dense_threshold,
        )
        return float(energy), psi


class _PairOrbits:
    r"""Symmetry orbits of the correlations of on-site pairs and of singlet bonds.

    `representatives` holds one operator for each orbit; `site_index` and `bond_index` give the
    orbit of every matrix element, and `bond_conj` marks the elements that are conjugated.
    """

    def __init__(self, ops: _SectorOperators, bonds: tuple[tuple[int, int], ...]) -> None:
        self._ops = ops
        self._matrices: SparseTerms | None = None
        group = [tuple(g) for g in ops.group.tolist()]
        # c_up^dag c_dn^dag (site i) times c_dn c_up (site j) = (c_i,up^dag c_j,up)(c_i,dn^dag c_j,dn)
        labels, index = np.unique(ops.orbit, return_inverse=True)
        self.representatives = [[[1.0, i, j, i, j]] for i, j in (divmod(int(label), ops.n_sites) for label in labels)]
        self.site_index = index.reshape(ops.orbit.shape)
        self.bond_index = np.zeros((len(bonds), len(bonds)), dtype=np.int64)
        self.bond_conj = np.zeros((len(bonds), len(bonds)), dtype=bool)
        known: dict[Any, int] = {}
        for a, b in zip(*np.triu_indices(len(bonds)), strict=True):
            pair = (bonds[a], bonds[b])
            key = min(tuple(tuple(sorted((g[i], g[j]))) for i, j in pair) for g in group)
            if key not in known:
                (i, j), (k, l) = key
                known[key] = len(self.representatives)
                # b^dag_(i,j) b_(k,l), each singlet pair written with one up and one down electron
                self.representatives.append([[0.5, j, l, i, k], [0.5, j, k, i, l], [0.5, i, l, j, k], [0.5, i, k, j, l]])
            self.bond_index[a, b] = self.bond_index[b, a] = known[key]
            self.bond_conj[b, a] = a != b

    def matrices(self) -> SparseTerms:
        """Return the operators averaged over their orbits, as JAX matrices in the sector."""
        if self._matrices is None:
            group = self._ops.group.tolist()
            operators = []
            for rows in self.representatives:
                images = [tuple(g[s] for s in sites) for _, *sites in rows for g in group]
                sites, counts = np.unique(np.array(images), axis=0, return_counts=True)
                weights = rows[0][0] * counts / len(group)
                operators.append([["+-|+-", [[w, *s] for w, s in zip(weights.tolist(), sites.tolist(), strict=True)]]])
            self._matrices = _to_jax(self._ops.sparse_terms(operators, real=self._ops.sector.is_real))
        return self._matrices


def _to_jax[T](matrices: T) -> T:
    """Turn NumPy arrays into JAX arrays that can be kept, also while JAX traces the caller."""
    with jax.ensure_compile_time_eval():
        return jax.tree.map(jnp.asarray, matrices)


class _OneSpin:
    """Configurations of the electrons of one spin, in the order of QuSpin."""

    def __init__(self, n_sites: int, n_electrons: int) -> None:
        self.basis = build_quspin_basis(kind="fermion", n_sites=n_sites, spinful=False, n_particles=n_electrons)
        self.occupied = basis_occupations(self.basis).astype(float)
        self._hops: dict[tuple[int, int], tuple[np.ndarray, np.ndarray, np.ndarray]] = {}

    def expect_hop(self, psi: np.ndarray, i: int, j: int) -> complex:
        r"""Return $\langle c_i^\dagger c_j \rangle$ for amplitudes with these configurations as rows."""
        if (i, j) not in self._hops:
            self._hops[i, j] = self.basis.Op("+-", [i, j], 1.0, np.float64)
        values, rows, cols = self._hops[i, j]
        return np.vdot(psi[rows], values[:, None] * psi[cols])


class QuSpinEDBackend:
    r"""Exact diagonalization of the effective Hubbard Hamiltonian with QuSpin (`MatterBackend` protocol).

    Parameters
    ----------
    n_sites, n_dn, n_up : int
        Number of sites and of electrons of each spin. The Hamiltonian conserves the total
        spin, so the ground state of a given particle number is found at the smallest
        $|N_\uparrow - N_\downarrow|$.
    sectors : sequence of SymmetrySector, optional
        Pass `plan(H_eff, lattice=lattice, n_particles=(n_dn, n_up))` to scan the
        symmetry sectors of the current couplings. Pass a single sector when the
        others are solved in separate jobs. The default uses the full space at
        fixed spin populations.
    config : QuSpinEDConfig, optional
        Eigensolver settings.

    Notes
    -----
    QuSpin builds the matrices of a sector once, one for each symmetry orbit of hopping
    bonds, and a new Hamiltonian changes only their coefficients. All other terms follow from
    the occupations of the basis states. The backend keeps the matrices of every sector it has
    solved, so its memory is the sum over `sectors`. For the ground state alone, plan with
    `unique_ground=True`: on the half-filled 4 x 4 Hubbard square that keeps 8 small blocks,
    while the complete plan, whose blocks span the whole space, exceeded 24 GB. The backend
    checks the couplings before each solve. For instance, a Peierls field that breaks inversion
    is incompatible with a sector of fixed inversion parity. At half filling, `solve_ground`
    skips odd total spin when the singlet criterion holds.

    The electronic Hamiltonian has equal hopping for both spins and couples only densities,
    so it has the full SU(2) spin symmetry. QuSpin reduces the basis only by one-dimensional
    characters; at $N_\uparrow = N_\downarrow$ the spin flip separates even from odd $S$, and
    `total_spin` evaluates $S$.
    """

    def __init__(
        self,
        n_sites: int,
        n_dn: int,
        n_up: int,
        *,
        sectors: Sequence[SymmetrySector] | None = None,
        config: QuSpinEDConfig | None = None,
    ) -> None:
        n_s, nd, nu = int(n_sites), int(n_dn), int(n_up)
        if n_s < 1:
            raise ValueError(f"QuSpinEDBackend requires n_sites >= 1, got {n_sites}.")
        if not (0 <= nd <= n_s and 0 <= nu <= n_s):
            raise ValueError(f"Invalid electron counts (n_dn={nd}, n_up={nu}) for n_sites={n_s}.")
        _require_quspin()
        self.n_sites, self.n_dn, self.n_up = n_s, nd, nu
        self.sectors = (SymmetrySector(),) if sectors is None else tuple(sectors)
        self.config = QuSpinEDConfig() if config is None else config
        self._operators: dict[SymmetrySector, _SectorOperators] = {}

    def sector_operators(self, sector: SymmetrySector) -> _SectorOperators:
        """Return the QuSpin basis and matrices of `sector`, building the basis on first use."""
        if sector not in self._operators:
            self._operators[sector] = _SectorOperators(self.n_sites, self.n_dn, self.n_up, sector)
        return self._operators[sector]

    @cached_property
    def _spins(self) -> tuple[_OneSpin, _OneSpin]:
        """Up and down electrons. The full basis is their product, with the down electrons as the fast index."""
        return _OneSpin(self.n_sites, self.n_up), _OneSpin(self.n_sites, self.n_dn)

    def _product_indices(self, occ_dn: Any, occ_up: Any) -> tuple[np.ndarray, np.ndarray]:
        r"""Indices of each QuSpin basis vector in the two occupation lists."""
        n_s = self.n_sites
        bits = basis_occupations(self.sector_operators(SymmetrySector()).basis)
        weights = 1 << np.arange(n_s)

        def rows(table: Any, occupied: np.ndarray) -> np.ndarray:
            codes = np.asarray(table, dtype=np.int64) @ weights
            order = np.argsort(codes)
            position = np.searchsorted(codes, occupied @ weights, sorter=order)
            found = order[np.minimum(position, codes.size - 1)]
            if not np.array_equal(codes[found], occupied @ weights):
                raise ValueError("The occupation tables do not span the backend's sector.")
            return found

        return rows(occ_dn, bits[:, :n_s]), rows(occ_up, bits[:, n_s:])

    @cached_property
    def _site_groups(self) -> list[np.ndarray]:
        """The different groups of site permutations of the sectors."""
        groups = [sector.site_group(self.n_sites) for sector in self.sectors]
        return list({group.tobytes(): group for group in groups}.values())

    def symmetrize(self, values: Array) -> np.ndarray:
        """Average values on the sites, `(N,)`, or on pairs of sites, `(N, N)`, over the symmetries of the sectors."""
        values = np.asarray(values)
        # One group after the other gives the average over all of them if they are nested, as those of `plan` are.
        for maps in self._site_groups:
            images = maps if values.ndim == 1 else (maps[:, :, None], maps[:, None, :])
            values = values[images].mean(axis=0)
        return values

    def sector_state(self, psi: Any, occ_dn: Any, occ_up: Any) -> SectorState:
        r"""Return the full-space `SectorState` of amplitudes `psi[a, b]` on product configurations.

        Row `a` of `occ_dn` and row `b` of `occ_up` are the site occupations, 0 or 1, of the
        down and up electrons, as in `vqs.SpinSectorSpace` (`ExactKet.psi` with
        `ket.space.occ_dn` and `ket.space.occ_up`). The amplitudes are reordered into the QuSpin
        basis with no fermionic sign: both conventions create the electrons of each spin in
        increasing site order, so they differ at most by one sign common to every configuration.
        """
        amplitudes = np.asarray(psi)[self._product_indices(occ_dn, occ_up)]
        return SectorState(psi=amplitudes, sector=SymmetrySector())

    def sector_embedding(self, sector: SymmetrySector, space: SpinSectorSpace):
        r"""Return the sparse isometry $P$ from a QuSpin sector to the product basis of `space`.

        For a matrix $A$ in the flattened basis of `space`, the sector block is
        $P^\dagger A P$. If $A$ commutes with the full group used by `ed.plan`,
        count this block's eigenvalues `sector.multiplicity` times in spectral
        sums. One representative per momentum star need not span the full space.
        """
        if (space.n_sites, space.n_dn, space.n_up) != (self.n_sites, self.n_dn, self.n_up):
            raise ValueError("The spin sector and backend must have the same sites and spin populations.")
        indices = self._product_indices(space.occ_dn, space.occ_up)
        order = np.ravel_multi_index(indices, space.shape)
        basis = self.sector_operators(sector).basis
        # With no symmetry generators QuSpin returns a diagonal sparse identity.
        embedding = basis.get_proj(np.complex128, pcon=True).tocsr()
        return embedding[np.argsort(order)]

    def solve_ground(
        self,
        H_eff: EffectiveHubbardHamiltonian,
        *,
        tol: float = 1e-10,
        max_sweeps: int = 12,
        init_state: SectorState | None = None,
    ) -> tuple[SectorState, MatterMoments]:
        """Return the lowest state over all sectors and its moments, with the energy of every sector solved.

        `init_state` only decides between sectors of equal energy, of which its own is kept. Each solve starts from
        the same random vector: from the ground state at other parameters it would miss a new ground state whose
        symmetry is not resolved by the sectors.
        """
        del max_sweeps  # only tensor-network solvers sweep
        singlet = _ground_state_is_singlet(H_eff, self.n_dn, self.n_up)
        if not singlet and any(s.requires_singlet for s in self.sectors):
            raise ValueError("The unique singlet criterion no longer holds. Recompute the symmetry sectors.")
        sectors = [s for s in self.sectors if not (singlet and s.spin_parity == 1)]
        found, states = self._lowest_of(sectors, H_eff, tol=min(tol, self.config.tol))
        lowest = min(e.energy for e in found)
        ties = [i for i, e in enumerate(found) if e.energy - lowest < 1e-9 * max(1.0, abs(lowest))]
        kept = [i for i in ties if init_state is not None and found[i].sector == init_state.sector]
        best = (kept or ties)[0]
        state = SectorState(
            psi=states[best],
            sector=found[best].sector,
            energies=tuple(sorted(found, key=lambda e: e.energy)),
            degenerate=len(ties) > 1 or found[best].sector.multiplicity > 1,
        )
        return state, self.moments(state, H_eff)

    def ground_level(
        self, H_eff: EffectiveHubbardHamiltonian, *, near: float = 1e-8
    ) -> tuple[list[SectorEnergy], list[tuple[float, SectorState]]]:
        """Return the lowest energy of every sector that is not empty, and all states of the lowest level.

        The level holds every energy closer to the lowest than `near`, relative to it. Each of its
        sectors is searched for one more state, orthogonal to those found, until one lies above the level.
        """
        found, states = self._lowest_of(self.sectors, H_eff, tol=self.config.tol)
        lowest = min(e.energy for e in found)
        level: list[tuple[float, SectorState]] = []
        for (sector, dimension, energy), psi in zip(found, states, strict=True):
            known = np.empty((dimension, 0))
            while energy - lowest < near * max(1.0, abs(lowest)):
                level.append((energy, SectorState(psi, sector)))
                known = np.column_stack([known, psi])
                if known.shape[1] == dimension:
                    break
                energy, psi = self.sector_operators(sector).ground(
                    H_eff, tol=self.config.tol, config=self.config, below=known
                )
                energy += float(H_eff.const_shift)
        return found, level

    def _lowest_of(
        self, sectors: Sequence[SymmetrySector], H_eff: EffectiveHubbardHamiltonian, *, tol: float
    ) -> tuple[list[SectorEnergy], list[np.ndarray]]:
        """Return the lowest energy and state of each of `sectors` that is not empty."""
        found: list[SectorEnergy] = []
        states: list[np.ndarray] = []
        for sector in sectors:
            ops = self.sector_operators(sector)
            if ops.dimension == 0:
                continue
            energy, psi = ops.ground(H_eff, tol=tol, config=self.config)
            found.append(SectorEnergy(sector, ops.dimension, energy + float(H_eff.const_shift)))
            states.append(psi)
        if not found:
            raise ValueError(f"No sector to solve for (n_dn={self.n_dn}, n_up={self.n_up}) among {self.sectors}.")
        return found, states

    def lowest_levels(self, H_eff: EffectiveHubbardHamiltonian) -> tuple[float, float]:
        """Return the two lowest energies of `H_eff` in all sectors of the backend, equal when degenerate.

        Use a complete `plan` (`unique_ground=False`) for the excitation gap. Each sector
        counts with its multiplicity, including equivalent momenta and rows of an irrep.
        All supplied spin parities contribute. Only the winning sector can require a
        second eigenvalue.
        """
        found, states = self._lowest_of(self.sectors, H_eff, tol=self.config.tol)
        best = min(range(len(found)), key=lambda i: found[i].energy)
        sector, dimension, lowest = found[best]
        levels = [e.energy for i, e in enumerate(found) if i != best]
        if sector.multiplicity > 1:
            levels.append(lowest)
        elif dimension > 1:
            second, _ = self.sector_operators(sector).ground(
                H_eff, tol=self.config.tol, config=self.config, below=states[best]
            )
            levels.append(second + float(H_eff.const_shift))
        if not levels:
            raise ValueError("The sectors of this backend contain a single state.")
        return lowest, min(levels)

    def _lift(self, state: SectorState) -> tuple[_SectorOperators, np.ndarray]:
        """Return the state in the full space of fixed `(n_dn, n_up)`, where single operators can be applied."""
        full = self.sector_operators(SymmetrySector())
        if not state.sector.blocks:
            return full, state.psi
        basis = self.sector_operators(state.sector).basis
        return full, np.asarray(basis.project_from(state.psi, sparse=False, pcon=True)).ravel()

    def moments(self, state: SectorState, H_eff: EffectiveHubbardHamiltonian | None = None) -> MatterMoments:
        """Densities, density products and one-body density matrix of `state`.

        With `H_eff` and a symmetry sector, the matrices of the Hamiltonian are reused and the
        state stays in its sector. The one-body density matrix is then known only for pairs of
        sites with hopping; all other entries are NaN. Without `H_eff` every entry is evaluated.
        A state whose amplitudes are a JAX array, as inside `evolve_td_ngsed`, is always
        evaluated with the JAX matrices of its sector.
        """
        ops = self.sector_operators(state.sector)
        if isinstance(state.psi, jax.Array):
            moments = ops.to_jax().moments(state.psi)
        elif H_eff is not None and state.sector.blocks:
            matrices, _ = ops.prepare(H_eff)
            moments = jax.tree.map(jnp.asarray, matrices.moments(state.psi))
        else:
            moments = self._all_moments(state)
        return moments if H_eff is None else moments._replace(energy=H_eff.expect_from_moments(moments))

    def _all_moments(self, state: SectorState) -> MatterMoments:
        """Moments with every entry of the one-body density matrix, and zero in place of the energy."""
        _, psi = self._lift(state)
        orbit = self.sector_operators(state.sector).orbit
        up, dn = self._spins
        psi = psi.reshape(up.basis.Ns, dn.basis.Ns)
        weights = psi.real**2 + psi.imag**2
        rdm_up = _per_orbit(orbit, lambda i, j: up.expect_hop(psi, i, j))
        rdm_dn = _per_orbit(orbit, lambda i, j: dn.expect_hop(psi.T, i, j))
        return MatterMoments(
            energy=jnp.zeros(()),
            one_rdm_dn=jnp.asarray(rdm_dn),
            one_rdm_up=jnp.asarray(rdm_up),
            density=jnp.asarray(np.real(np.diag(rdm_dn + rdm_up))),
            nn_dd=jnp.asarray(dn.occupied.T @ (weights.sum(axis=0)[:, None] * dn.occupied)),
            nn_uu=jnp.asarray(up.occupied.T @ (weights.sum(axis=1)[:, None] * up.occupied)),
            nn_du=jnp.asarray(dn.occupied.T @ (weights.T @ up.occupied)),
        )

    def sector_matrices(self, state: SectorState, H_eff: EffectiveHubbardHamiltonian) -> SectorMatrices:
        """Return the matrices of the sector of `state` for compiled JAX code.

        They apply to every Hamiltonian that hops on the bonds of `H_eff`; its hopping must be
        complex when theirs is. Raises when `H_eff` lacks a symmetry of the sector.
        """
        ops = self.sector_operators(state.sector)
        ops.prepare(H_eff)
        return ops.to_jax()

    def total_spin(self, state: SectorState) -> float:
        r"""Return the total spin $S$ of `state` from $\langle \mathbf{S}^2 \rangle = S(S+1)$.

        Raises `ValueError` when $\langle \mathbf{S}^2 \rangle$ has no such value: the state then
        mixes degenerate states of different total spin.
        """
        full, psi = self._lift(state)
        orbit = self.sector_operators(state.sector).orbit
        # S^2 = Sz (Sz + 1) + S^- S^+, with the spin-exchange terms written as two hops
        exchange = _per_orbit(
            orbit,
            lambda i, j: full.expect(psi, [["|n", [[1.0, i]]], ["n|n", [[-1.0, i, i]]]])
            if i == j
            else full.expect(psi, [["+-|+-", [[-1.0, j, i, i, j]]]]),
        )
        sz = 0.5 * (self.n_up - self.n_dn)
        s2 = sz * (sz + 1.0) + float(np.real(exchange.sum()))
        spin = 0.5 * round(np.sqrt(max(0.0, 1.0 + 4.0 * s2)) - 1.0)
        if abs(spin * (spin + 1.0) - s2) > 1e-6:
            raise ValueError(f"<S^2> = {s2:.8f} is not S(S+1): the state mixes degenerate total spins.")
        return spin

    def expect_operator(self, state: SectorState, H_eff: EffectiveHubbardHamiltonian) -> Array:
        r"""Return $\langle \psi | H_{\mathrm{eff}}^{\mathrm{el}} | \psi \rangle$."""
        H = self.sector_operators(state.sector).matrix(H_eff)
        value = float(np.real(np.vdot(state.psi, H @ state.psi)))
        return jnp.asarray(value + float(H_eff.const_shift), dtype=jnp.float64)

    def step_real_time(
        self, state: SectorState, H_eff: EffectiveHubbardHamiltonian, dt: float
    ) -> tuple[SectorState, MatterMoments]:
        r"""Advance `state` by $\exp(-i\,\mathrm{d}t\,H_{\mathrm{eff}}^{\mathrm{el}})$ inside its sector."""
        from scipy.sparse.linalg import expm_multiply

        H = self.sector_operators(state.sector).matrix(H_eff)
        psi = expm_multiply(-1.0j * float(dt) * H, state.psi.astype(np.complex128))
        psi = psi * np.exp(-1.0j * float(dt) * float(H_eff.const_shift))
        new = SectorState(psi=psi, sector=state.sector)
        return new, self.moments(new, H_eff)

    def density_density_time_derivative(self, state: SectorState, H_eff: EffectiveHubbardHamiltonian) -> Array:
        r"""Return the `(N, N)` matrix $2\,\mathrm{Im}\langle\psi | n_i n_j T_{\mathrm{eff}} | \psi\rangle$."""
        ops = self.sector_operators(state.sector)
        H_psi = ops.matrix(H_eff) @ state.psi
        return jnp.asarray(ops.matrices.density_density_time_derivative(state.psi, H_psi))

    def pair_correlations(
        self, state: SectorState, bonds: Sequence[tuple[int, int]] | Array | None = None
    ) -> PairCorrelations:
        """Bare on-site pair correlation `P_s_ij` and singlet-bond correlation `P_bond` of `state`."""
        bond_list = [] if bonds is None else [(int(i), int(j)) for i, j in np.asarray(bonds).reshape(-1, 2)]
        pairs = self.sector_operators(state.sector).pair_orbits(tuple(bond_list))
        if isinstance(state.psi, jax.Array):
            values = pairs.matrices().expect(state.psi, state.psi)
        else:
            full, psi = self._lift(state)
            values = jnp.asarray([full.expect(psi, [["+-|+-", rows]]) for rows in pairs.representatives])
        P_bond = values[pairs.bond_index]
        return PairCorrelations(
            P_s_ij=values[pairs.site_index], P_bond=jnp.where(pairs.bond_conj, jnp.conj(P_bond), P_bond)
        )


def _per_orbit(orbit: np.ndarray, value: Callable[[int, int], complex]) -> np.ndarray:
    """Evaluate `value(i, j)` once for each symmetry orbit of site pairs and return the `(N, N)` matrix."""
    labels, where = np.unique(orbit, return_inverse=True)
    return np.array([value(*divmod(int(label), len(orbit))) for label in labels])[where.reshape(orbit.shape)]


__all__ = [
    "QuSpinEDBackend",
    "QuSpinEDConfig",
    "QuSpinOperatorSpec",
    "SectorEnergy",
    "SectorState",
    "basis_occupations",
    "build_quspin_basis",
    "operator_sum_to_quspin_spec",
    "quspin_eta_squared",
    "quspin_ground_state",
    "to_quspin_hamiltonian",
]
