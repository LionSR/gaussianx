"""Constructors of structured operator words, and the conversion of Hamiltonians to an `OperatorSum`."""

from collections.abc import Sequence
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array

from .._words import OperatorSum, OperatorWord, as_operator_sum
from ..vqs.matter_backend import EffectiveHubbardHamiltonian, is_traced


def local_spin_word(
    sites: Array,
    ops: Array,
    coeff: Array,
    *,
    sector: str = "spin",
    charge_change: Array | None = None,
    twist: Array | None = None,
) -> OperatorWord:
    """Create a batched ordered product of local spin operators on `sites`.

    - `sites`: integer array of shape `(B, k)`.
    - `ops`: real or complex local matrices of shape `(B, k, d, d)`.
    - `coeff`: scalar weights of shape `(B,)`.

    NumPy `sites` and `ops` stay concrete inside `jax.jit`, so a compiler can use their values.
    """
    with jax.ensure_compile_time_eval():
        static_sites, static_ops = jnp.asarray(sites), jnp.asarray(ops)
    return OperatorWord(
        kind="local_product",
        sector=sector,
        coeff=jnp.asarray(coeff),
        sites=static_sites,
        ops=static_ops,
        twist=None if twist is None else jnp.asarray(twist),
        charge_change=None if charge_change is None else jnp.asarray(charge_change),
    )


def fermion_quadratic_word(
    matrix: Array,
    *,
    kind: str = "fermion_hopping",
    sector: str = "fermion",
    twist: Array | None = None,
) -> OperatorWord:
    r"""Structured fermion bilinear batch.

    - `fermion_hopping`: $\sum_{ij} M_{ij}\, c_i^\dagger c_j$ (`matrix` shape `(N, N)`).
    - `fermion_pairing`: $\tfrac{1}{2} \sum_{ij} (\Delta_{ij}\, c_i^\dagger c_j^\dagger + \Delta_{ij}^*\, c_j c_i)$ (`matrix` shape `(N, N)`).
    - `fermion_nambu`: $\tfrac{1}{2} C^\dagger h_f C$ (`matrix` shape `(2*N, 2*N)`).
    - Optional `twist` $\alpha$ of shape `(N,)` inserts $\exp\!\left(i \sum_k \alpha_k n_k\right)$ on the left.
    """
    if kind not in ("fermion_hopping", "fermion_pairing", "fermion_nambu"):
        raise ValueError(
            f"Unsupported fermion_quadratic_word kind {kind!r}; "
            "expected 'fermion_hopping', 'fermion_pairing', or 'fermion_nambu'."
        )
    return OperatorWord(
        kind=kind,
        sector=sector,
        coeff=jnp.asarray(matrix),
        twist=None if twist is None else jnp.asarray(twist),
    )


def fermion_density_density_word(
    V: Array,
    *,
    offset: Array | None = None,
    sector: str = "fermion",
) -> OperatorWord:
    r"""Structured fermionic density–density interaction $\tfrac{1}{2} \sum_{ij} V_{ij} (n_i + o_i)(n_j + o_j)$.

    `V` has shape `(N, N)`; optional `offset` ($o$) has shape `(N,)` (e.g. staggered
    background plus external charges in Schwinger / lattice gauge models).
    """
    return OperatorWord(
        kind="fermion_density_density",
        sector=sector,
        coeff=jnp.asarray(V),
        aux=None if offset is None else jnp.asarray(offset),
    )


def fermion_spin_exchange_word(
    J: Array,
    *,
    sites: Sequence[int] | None = None,
    sector: str = "fermion",
) -> OperatorWord:
    r"""Structured fermionic Heisenberg / Kondo spin-exchange interaction.

    Represents the spin-rotationally invariant exchange operator

    $$
    \hat{O} = \frac{1}{2} \sum_{i, j = 0}^{N - 1} J_{ij}\, \mathbf{S}_i \cdot \mathbf{S}_j,
    \qquad
    \mathbf{S}_i = \frac{1}{2} \sum_{\alpha, \beta \in \{\downarrow, \uparrow\}}
    c_{i\alpha}^\dagger \boldsymbol{\sigma}_{\alpha\beta} c_{i\beta},
    $$

    for a symmetric exchange matrix `J` of shape `(N, N)` (for a single bond
    $J_k\, \mathbf{S}_0 \cdot \mathbf{S}_1$, set `J[0, 1] = J[1, 0] = J_k` with
    zero diagonal). Uses gaussianx blocked spin-orbital ordering
    $(\downarrow_0, \dots, \downarrow_{N-1}, \uparrow_0, \dots, \uparrow_{N-1})$.

    Contractions restrict to the sites where `J` is nonzero. The support is read from a concrete
    `J`; a `sites` that misses part of it raises `ValueError`. When `J` is traced (a coupling
    scanned inside `jax.jit`), its support cannot be read: pass the static `sites`, or every
    contraction runs over all $N$ sites. For a traced `J`, couplings outside `sites` are ignored.
    """
    J_arr = jnp.asarray(J)
    if J_arr.ndim != 2 or J_arr.shape[0] != J_arr.shape[1]:
        raise ValueError(
            f"fermion_spin_exchange_word expects a square (N, N) matrix J, got shape {J_arr.shape}."
        )
    if isinstance(J_arr, jax.core.Tracer):
        active_sites = None if sites is None else jnp.asarray(sites, dtype=jnp.int32)
    else:
        J_np = jax.device_get(J_arr)
        nz = (J_np != 0).any(axis=1) | (J_np != 0).any(axis=0)
        support = nz.nonzero()[0].tolist()
        if sites is not None and (outside := sorted(set(support) - {int(i) for i in sites})):
            raise ValueError(f"J couples sites {outside}, which are not in `sites`.")
        active_sites = None if bool(nz.all()) else jnp.asarray(support, dtype=jnp.int32)
    return OperatorWord(
        kind="fermion_spin_exchange",
        sector=sector,
        coeff=J_arr,
        sites=active_sites,
    )


def boson_linear_word(
    linear: Array,
    *,
    kind: str = "boson_quadrature_linear",
    sector: str = "boson",
    twist: Array | None = None,
) -> OperatorWord:
    r"""Structured linear bosonic drive.

    - `boson_quadrature_linear`: $f^T R$ (`linear` shape `(2*N,)`, matching `operator.Harmonic`).
    - `boson_creation`: $\sum_i (g_i b_i^\dagger + g_i^* b_i) = \mathrm{Re}(g) \cdot x + \mathrm{Im}(g) \cdot p$ (`linear` shape `(N,)`).
    - Optional `twist` $\theta$ of shape `(N,)` inserts $\exp\!\left(i \sum_k \theta_k n_k\right)$ on the left.
    """
    if kind not in ("boson_quadrature_linear", "boson_creation"):
        raise ValueError(
            f"Unsupported boson_linear_word kind {kind!r}; "
            "expected 'boson_quadrature_linear' or 'boson_creation'."
        )
    return OperatorWord(
        kind=kind,
        sector=sector,
        coeff=jnp.asarray(linear),
        twist=None if twist is None else jnp.asarray(twist),
    )


def boson_quadratic_word(
    matrix: Array,
    *,
    kind: str = "boson_hopping",
    sector: str = "boson",
    twist: Array | None = None,
) -> OperatorWord:
    r"""Structured boson bilinear batch.

    - `boson_hopping`: $\sum_{ij} H_{ij}\, b_i^\dagger b_j$ (`matrix` shape `(N, N)`).
    - `boson_quadrature`: $\tfrac{1}{4} R^T h R$ (`matrix` shape `(2*N, 2*N)`, matching `operator.Harmonic`).
    - Optional `twist` $\theta$ of shape `(N,)` inserts $\exp\!\left(i \sum_k \theta_k n_k\right)$ on the left.
    """
    if kind not in ("boson_hopping", "boson_quadrature"):
        raise ValueError(
            f"Unsupported boson_quadratic_word kind {kind!r}; "
            "expected 'boson_hopping' or 'boson_quadrature'."
        )
    return OperatorWord(
        kind=kind,
        sector=sector,
        coeff=jnp.asarray(matrix),
        twist=None if twist is None else jnp.asarray(twist),
    )


def boson_density_density_word(
    W: Array,
    *,
    normal_ordered: bool = True,
    sector: str = "boson",
) -> OperatorWord:
    r"""Structured quartic bosonic density–density interaction.

    - `normal_ordered=True` (`boson_quartic_normal`): $\tfrac{1}{2} \sum_{ij} W_{ij}\, b_i^\dagger b_j^\dagger b_j b_i$.
    - `normal_ordered=False` (`boson_density_density`): $\tfrac{1}{2} \sum_{ij} W_{ij}\, n_i n_j$.
    """
    return OperatorWord(
        kind="boson_quartic_normal" if normal_ordered else "boson_density_density",
        sector=sector,
        coeff=jnp.asarray(W),
    )


def product_word(
    factors: tuple[OperatorWord | None, ...],
    coeff: Array | float = 1.0,
    *,
    sector: Any = None,
) -> OperatorWord:
    r"""Factorized cross-sector product term $c \prod_m W_m$ (`coeff` times product of `factors`).

    Use `None` in `factors` for the identity on that subsystem.
    """
    factors_t = tuple(factors)
    if sector is None:
        sector = tuple(None if f is None else f.sector for f in factors_t)
    return OperatorWord(
        kind="product",
        sector=sector,
        coeff=jnp.asarray(coeff),
        aux=factors_t,
    )


def bose_fermi_density_word(
    G_mat: Array,
    sector: Any = "bose_fermi",
) -> OperatorWord:
    r"""Bilinear boson-quadrature to fermion-density coupling $\sum_{a, i} G_{ai}\, x_a n_i$.

    Matches `operator.DensityPhonon`'s $x^T B_x n$ convention with `G_mat` of shape `(N_b, N_f)`.
    """
    return OperatorWord(
        kind="bose_fermi_density",
        sector=sector,
        coeff=jnp.asarray(G_mat),
    )


def factor_word(
    idx: int,
    word: OperatorWord | OperatorSum,
    sector: Any = None,
) -> OperatorWord | OperatorSum:
    """Lift a single-sector `OperatorWord` or `OperatorSum` to factor `idx` of a product state."""
    factor_idx = int(idx)
    if isinstance(word, OperatorSum):
        return OperatorSum(
            tuple(factor_word(factor_idx, t, sector=sector) for t in word.terms),
            constant=word.constant,
            sector=sector,
            complex_frame=word.complex_frame,
        )
    if not isinstance(word, OperatorWord):
        raise TypeError(f"factor_word expects OperatorWord or OperatorSum, got {type(word).__name__}.")
    return OperatorWord(
        kind="factor",
        sector=sector,
        coeff=jnp.asarray(1.0),
        aux={"factor_index": factor_idx, "word": word},
    )


def to_operator_sum(op: Any, **kwargs) -> OperatorSum:
    r"""Normalize a supported Hamiltonian or operator into a Layer-2 `OperatorSum`.

    Dispatches `OperatorSum` (returned unchanged), `OperatorWord` (wrapped in a
    single-term `OperatorSum`), any Hamiltonian implementing `.to_operator_sum()`
    (forwarding optional keyword arguments such as `boson_factor` / `fermion_factor`
    on `DensityPhonon`), and `EffectiveHubbardHamiltonian` when `peierls_omega`
    vanishes.
    """
    if isinstance(op, OperatorSum):
        if kwargs:
            raise TypeError(f"Unexpected keyword arguments {tuple(kwargs)} for OperatorSum.")
        return op
    if isinstance(op, OperatorWord):
        if kwargs:
            raise TypeError(f"Unexpected keyword arguments {tuple(kwargs)} for OperatorWord.")
        return as_operator_sum(op)
    if hasattr(op, "to_operator_sum"):
        return op.to_operator_sum(**kwargs)
    if isinstance(op, EffectiveHubbardHamiltonian):
        if kwargs:
            raise TypeError(
                f"Unexpected keyword arguments {tuple(kwargs)} for EffectiveHubbardHamiltonian."
            )
        if op.peierls_omega is not None:
            if (
                is_traced(op.peierls_omega)
                or float(jnp.max(jnp.abs(op.peierls_omega))) > 1e-14
            ):
                raise NotImplementedError(
                    "Nonzero density-dependent peierls_omega in EffectiveHubbardHamiltonian "
                    "cannot be represented as a static OperatorSum."
                )
        t_eff = jnp.asarray(op.t_mat) + jnp.diag(jnp.asarray(op.h_n))
        V_arr = jnp.asarray(op.V_nn)
        V_sym = 0.5 * (V_arr + V_arr.T)
        return OperatorSum(
            (
                fermion_quadratic_word(t_eff, kind="fermion_hopping", sector="fermion"),
                OperatorWord(kind="hubbard_onsite", sector="fermion", coeff=op.U_vec),
                fermion_density_density_word(V_sym, sector="fermion"),
            ),
            constant=op.const_shift,
            sector="fermion",
        )
    raise TypeError(f"Operator {type(op).__name__} cannot be converted to an OperatorSum.")
