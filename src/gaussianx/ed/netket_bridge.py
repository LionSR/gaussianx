r"""Optional NetKet exact diagonalization bridge (`gaussianx[ed]` $\times$ `netket`).

Provides:

- `operator_sum_to_netket_terms`: pure-Python/NumPy intermediate IR builder translating
  `OperatorSum`, `OperatorWord`, `Hubbard`, `QuadraticFermion`, `SpinHamiltonian`,
  `EffectiveHubbardHamiltonian`, and `Schwinger1D` into NetKet-ready fermionic
  `(term_string, coeff)` or spin `(sites, op_matrix, coeff)` lists without importing
  `netket`.
- `build_netket_hilbert`, `to_netket_operator`, and `netket_lanczos_ground_state`:
  lazy NetKet constructors and `nk.exact.lanczos_ed` driver.
- `NetKetEDBackend` & `NetKetEDConfig`: exact implementation of gaussianx's
  `MatterBackend` protocol delegating spin-sector ground states, real-time evolution,
  moments, and pair correlations to NetKet sparse operators.

All `netket` (and `scipy`) imports are strictly deferred to call sites so importing
`gaussianx` or `gaussianx.ed` never loads optional dependencies.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import jax.numpy as jnp
import numpy as np
from jax import Array

from ..vqs.matter_backend import (
    EffectiveHubbardHamiltonian,
    MatterMoments,
    PairCorrelations,
)
from ._common import (
    _has_nonzero_peierls,
    canonicalize_fermion,
    canonicalize_spin,
    classify_operator,
)


def _require_netket():
    """Lazily import `netket`, raising an install instruction when absent."""
    try:
        import netket as nk
    except ImportError as exc:
        raise ImportError(
            "netket is required for gaussianx.ed NetKet helpers; "
            "install the optional 'ed' extra (`uv pip install -e '.[ed]'`)."
        ) from exc
    return nk


def _netket_spin_is_down_first(nk: Any) -> bool:
    """Detect whether `nk.hilbert.SpinOrbitalFermions(s=0.5)` places `sz=-1` (down) before `sz=+1` (up)."""
    probe = nk.hilbert.SpinOrbitalFermions(n_orbitals=1, s=0.5)
    if hasattr(probe, "_get_index"):
        idx_dn = int(probe._get_index(0, -1))
    else:
        idx_dn = int(nk.operator.fermion._get_index(probe, 0, -1))
    return idx_dn == 0


def _remap_fermion_term_string(term: str, mode_map: Sequence[int]) -> str:
    """Remap mode indices in a NetKet/OpenFermion string (e.g. `'0^ 2'`) via `mode_map`."""
    tokens: list[str] = []
    for tok in term.split():
        if tok.endswith("^"):
            idx = int(tok[:-1])
            tokens.append(f"{int(mode_map[idx])}^")
        else:
            idx = int(tok)
            tokens.append(str(int(mode_map[idx])))
    return " ".join(tokens)


def _needs_complex_dtype(ir: NetKetOperatorIR) -> bool:
    if isinstance(ir.constant, complex) and abs(ir.constant.imag) > 1e-15:
        return True
    if ir.kind == "fermion":
        return any(isinstance(c, complex) and abs(c.imag) > 1e-15 for _, c in ir.terms)
    for _, mat, c in ir.terms:
        if isinstance(c, complex) and abs(c.imag) > 1e-15:
            return True
        if np.iscomplexobj(mat) and float(np.max(np.abs(np.imag(mat)))) > 1e-15:
            return True
    return False


@dataclass(frozen=True)
class NetKetOperatorIR:
    r"""Pure-Python intermediate representation for NetKet operators.

    Attributes
    ----------
    kind : {"fermion", "spin"}
        Hilbert-space family.
    n_modes : int
        Number of fermionic spin-orbitals ($2L$ when `spinful=True`) or spin sites.
    terms : tuple
        - For `kind == "fermion"`: tuple of `(term_string, coeff)` pairs using
          NetKet `FermionOperator2nd` string syntax (`"i^ j"`, `"i^ i j^ j"`, ...)
          in gaussianx canonical down-then-up mode order.
        - For `kind == "spin"`: tuple of `(sites, op_matrix, coeff)` triples for
          NetKet `LocalOperator` (`sites` sorted ascending, `op_matrix` shape `(d**k, d**k)`).
    constant : float or complex
        Scalar identity offset.
    spinful : bool
        Whether a fermionic operator uses spinful down-then-up ordering (`n_sites = n_modes // 2`).
    spin : float or None
        Spin quantum number $S$ for spin operators (`None` for fermions).
    """

    kind: str
    n_modes: int
    terms: tuple[Any, ...]
    constant: float | complex = 0.0
    spinful: bool = False
    spin: float | None = None

    @property
    def n_sites(self) -> int:
        """Number of physical lattice sites."""
        if self.kind == "fermion" and self.spinful:
            return self.n_modes // 2
        return self.n_modes


def operator_sum_to_netket_terms(
    op: Any,
    *,
    spinful: bool | None = None,
    n_modes: int | None = None,
    n_sites: int | None = None,
    spin: float | None = None,
    tol: float = 1e-14,
) -> NetKetOperatorIR:
    r"""Translate a gaussianx operator into a pure-Python `NetKetOperatorIR` without importing `netket`.

    Supports `OperatorSum`, `OperatorWord`, `Hubbard`, `QuadraticFermion`,
    `SpinHamiltonian`, `EffectiveHubbardHamiltonian` (when `peierls_omega == 0`),
    and `Schwinger1D`.

    Parameters
    ----------
    op : OperatorSum, OperatorWord, Hubbard, QuadraticFermion, SpinHamiltonian, EffectiveHubbardHamiltonian, or Schwinger1D
        Input gaussianx operator.
    spinful : bool or None, optional
        Override spinful/spinless classification for fermionic operators.
    n_modes : int or None, optional
        Explicit number of fermionic spin-orbitals (required only for constant-only sums).
    n_sites : int or None, optional
        Explicit number of physical sites.
    spin : float or None, optional
        Spin quantum number $S$ for `SpinHamiltonian` (defaults to `0.5`).
    tol : float, optional
        Coefficient pruning threshold (default `1e-14`).

    Returns
    -------
    NetKetOperatorIR
        Pure-Python intermediate representation ready for `to_netket_operator` or
        direct algebraic verification against `gaussianx.fock.to_dense`.
    """
    family = classify_operator(op)
    if family == "fermion":
        canon = canonicalize_fermion(
            op, spinful=spinful, n_modes=n_modes, n_sites=n_sites, tol=tol
        )
        terms: list[tuple[str, float | complex]] = []
        for i, j, coeff in canon.one_body:
            terms.append((f"{i}^ {j}", coeff))
        for i, j, coeff in canon.pair_create:
            terms.append((f"{i}^ {j}^", coeff))
        for i, j, coeff in canon.pair_annihilate:
            terms.append((f"{i} {j}", coeff))
        for i, j, coeff in canon.density_density:
            terms.append((f"{i}^ {i} {j}^ {j}", coeff))
        for a, b, c, d, coeff in canon.bilinear_products:
            terms.append((f"{a}^ {b} {c}^ {d}", coeff))
        for a, b, c, d, coeff in canon.two_body_normal:
            terms.append((f"{a}^ {b}^ {c} {d}", coeff))
        return NetKetOperatorIR(
            kind="fermion",
            n_modes=canon.n_modes,
            terms=tuple(terms),
            constant=canon.constant,
            spinful=canon.spinful,
            spin=None,
        )

    canon_s = canonicalize_spin(op, n_sites=n_sites, spin=spin, tol=tol)
    return NetKetOperatorIR(
        kind="spin",
        n_modes=canon_s.n_sites,
        terms=canon_s.local_terms,
        constant=canon_s.constant,
        spinful=False,
        spin=canon_s.spin,
    )


def build_netket_hilbert(
    ir_or_op: Any = None,
    *,
    kind: str | None = None,
    n_modes: int | None = None,
    n_sites: int | None = None,
    spinful: bool | None = None,
    n_particles: int | tuple[int, int] | None = None,
    spin: float | None = None,
    total_sz: float | None = None,
) -> Any:
    r"""Build a NetKet `SpinOrbitalFermions` or `Spin` Hilbert space.

    When `n_particles` is a 2-tuple `(n_dn, n_up)` (gaussianx down-then-up order),
    `n_fermions_per_spin` is automatically ordered to match NetKet's spin-sector layout.
    """
    nk = _require_netket()

    if isinstance(ir_or_op, NetKetOperatorIR):
        ir = ir_or_op
    elif ir_or_op is not None:
        ir = operator_sum_to_netket_terms(
            ir_or_op, spinful=spinful, n_modes=n_modes, n_sites=n_sites, spin=spin
        )
    else:
        ir = None

    eff_kind = ir.kind if ir is not None else kind
    if eff_kind not in ("fermion", "spin"):
        raise ValueError(f"Expected kind 'fermion' or 'spin', got {eff_kind!r}.")

    if eff_kind == "fermion":
        eff_spinful = (
            ir.spinful
            if ir is not None
            else (True if isinstance(n_particles, tuple) else bool(spinful))
        )
        if ir is not None:
            eff_modes = ir.n_modes
        elif n_modes is not None:
            eff_modes = int(n_modes)
        elif n_sites is not None:
            eff_modes = 2 * int(n_sites) if eff_spinful else int(n_sites)
        else:
            raise ValueError("Specify ir_or_op, n_modes, or n_sites for fermionic Hilbert space.")

        if eff_spinful:
            if eff_modes % 2 != 0:
                raise ValueError(f"Spinful fermions require even n_modes, got {eff_modes}.")
            L = eff_modes // 2
            if isinstance(n_particles, tuple):
                if len(n_particles) != 2:
                    raise ValueError(f"Expected 2-tuple (n_dn, n_up), got {n_particles!r}.")
                n_dn, n_up = int(n_particles[0]), int(n_particles[1])
                per_spin = (n_dn, n_up) if _netket_spin_is_down_first(nk) else (n_up, n_dn)
                return nk.hilbert.SpinOrbitalFermions(
                    n_orbitals=L, s=0.5, n_fermions_per_spin=per_spin
                )
            return nk.hilbert.SpinOrbitalFermions(
                n_orbitals=L,
                s=0.5,
                n_fermions=None if n_particles is None else int(n_particles),
            )

        if isinstance(n_particles, tuple):
            raise ValueError("Tuple n_particles=(n_dn, n_up) requires spinful=True.")
        return nk.hilbert.SpinOrbitalFermions(
            n_orbitals=eff_modes,
            n_fermions=None if n_particles is None else int(n_particles),
        )

    eff_n_sites = ir.n_sites if ir is not None else n_sites
    if eff_n_sites is None:
        raise ValueError("Specify ir_or_op or n_sites for spin Hilbert space.")
    eff_spin = (ir.spin if ir is not None else 0.5) if spin is None else float(spin)
    kwargs: dict[str, Any] = {"s": eff_spin, "N": int(eff_n_sites)}
    if total_sz is not None:
        kwargs["total_sz"] = float(total_sz)
    return nk.hilbert.Spin(**kwargs)


def to_netket_operator(
    op: Any,
    *,
    hilbert: Any = None,
    spinful: bool | None = None,
    n_modes: int | None = None,
    n_sites: int | None = None,
    n_particles: int | tuple[int, int] | None = None,
    spin: float | None = None,
    total_sz: float | None = None,
    cutoff: float = 1e-14,
    dtype: Any = None,
) -> Any:
    """Convert a gaussianx operator into a NetKet `FermionOperator2nd` or `LocalOperator`."""
    nk = _require_netket()
    ir = (
        op
        if isinstance(op, NetKetOperatorIR)
        else operator_sum_to_netket_terms(
            op, spinful=spinful, n_modes=n_modes, n_sites=n_sites, spin=spin, tol=cutoff
        )
    )
    if hilbert is None:
        hilbert = build_netket_hilbert(
            ir,
            n_particles=n_particles,
            total_sz=total_sz,
        )

    eff_dtype = (np.complex128 if _needs_complex_dtype(ir) else np.float64) if dtype is None else dtype

    if ir.kind == "fermion":
        mode_map: tuple[int, ...] | None = None
        if ir.spinful and getattr(hilbert, "spin", None) is not None:
            L = ir.n_sites
            if not _netket_spin_is_down_first(nk):
                # gaussianx down (0..L-1) -> NetKet second block (L..2L-1), up -> first block (0..L-1)
                mode_map = tuple(L + i for i in range(L)) + tuple(range(L))

        term_strs = [
            _remap_fermion_term_string(t, mode_map) if mode_map is not None else t
            for t, _ in ir.terms
        ]
        weights = [w for _, w in ir.terms]
        return nk.operator.FermionOperator2nd(
            hilbert,
            terms=term_strs,
            weights=weights,
            constant=ir.constant,
            cutoff=cutoff,
            dtype=eff_dtype,
        )

    is_cplx_out = np.issubdtype(np.dtype(eff_dtype), np.complexfloating)
    operators = [
        np.asarray(c * m if is_cplx_out else np.real(c * m), dtype=eff_dtype)
        for _, m, c in ir.terms
    ]
    acting_on = [sites for sites, _, _ in ir.terms]
    const_val = ir.constant if is_cplx_out else float(np.real(ir.constant))
    return nk.operator.LocalOperator(
        hilbert,
        operators=operators,
        acting_on=acting_on,
        constant=const_val,
        dtype=eff_dtype,
    )


def netket_lanczos_ground_state(
    op: Any,
    *,
    hilbert: Any = None,
    k: int = 1,
    spinful: bool | None = None,
    n_modes: int | None = None,
    n_sites: int | None = None,
    n_particles: int | tuple[int, int] | None = None,
    spin: float | None = None,
    total_sz: float | None = None,
    matrix_free: bool = False,
    scipy_args: Mapping[str, Any] | None = None,
    dtype: Any = None,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Compute the lowest `k` eigenpairs via `netket.exact.lanczos_ed`.

    Accepts either an existing NetKet operator or any gaussianx operator supported by
    `to_netket_operator`. Returns `(E0, psi0)` when `k == 1`, or `(evals, evecs)`
    of shapes `(k,)` and `(D, k)` when `k > 1`, as NumPy arrays, which keep double
    precision also when `jax_enable_x64` is off.
    """
    nk = _require_netket()
    k_int = int(k)
    if k_int < 1:
        raise ValueError(f"k must be >= 1, got {k}.")

    if isinstance(op, nk.operator.AbstractOperator):
        nk_op = op
    else:
        nk_op = to_netket_operator(
            op,
            hilbert=hilbert,
            spinful=spinful,
            n_modes=n_modes,
            n_sites=n_sites,
            n_particles=n_particles,
            spin=spin,
            total_sz=total_sz,
            dtype=dtype,
        )

    dim = int(nk_op.hilbert.n_states)
    if dim <= k_int + 1:
        w, v = nk.exact.full_ed(nk_op, compute_eigenvectors=True)
        w = np.asarray(w[:k_int])
        v = np.asarray(v[:, :k_int])
    else:
        w, v = nk.exact.lanczos_ed(
            nk_op,
            k=k_int,
            compute_eigenvectors=True,
            matrix_free=matrix_free,
            scipy_args=None if scipy_args is None else dict(scipy_args),
        )
        w = np.asarray(w)
        v = np.asarray(v)
        order = np.argsort(np.real(w))
        w = w[order]
        v = v[:, order]

    if k_int == 1:
        return np.real(w[0]), v[:, 0]
    return np.real(w), v


@dataclass(frozen=True)
class NetKetEDConfig:
    """Hyperparameters for `NetKetEDBackend` sparse Lanczos and time-evolution steps."""

    matrix_free: bool = False
    tol: float = 1e-10
    maxiter: int | None = None
    cutoff: float = 1e-14


class NetKetEDBackend:
    r"""NetKet sparse exact-diagonalization implementation of gaussianx's `MatterBackend` protocol.

    Delegates fixed-$(N_\downarrow, N_\uparrow)$ electronic ground-state solves
    (`nk.exact.lanczos_ed`), real-time unitary steps (`scipy.sparse.linalg.expm_multiply`),
    and exact one-/two-body moments & pair correlations to NetKet's `SpinOrbitalFermions`
    and `FermionOperator2nd`.
    """

    def __init__(
        self,
        n_sites: int,
        n_dn: int,
        n_up: int,
        *,
        config: NetKetEDConfig | None = None,
    ) -> None:
        n_s = int(n_sites)
        nd = int(n_dn)
        nu = int(n_up)
        if n_s < 1:
            raise ValueError(f"NetKetEDBackend requires n_sites >= 1, got {n_sites}.")
        if not (0 <= nd <= n_s and 0 <= nu <= n_s):
            raise ValueError(
                f"Invalid electron counts (n_dn={nd}, n_up={nu}) for n_sites={n_s}."
            )
        nk = _require_netket()
        self._n_sites = n_s
        self._n_dn = nd
        self._n_up = nu
        self.config = NetKetEDConfig() if config is None else config
        self._nk = nk
        self._down_first = _netket_spin_is_down_first(nk)
        per_spin = (nd, nu) if self._down_first else (nu, nd)
        self.hilbert = nk.hilbert.SpinOrbitalFermions(
            n_orbitals=n_s,
            s=0.5,
            n_fermions_per_spin=per_spin,
        )
        self._dn_offset = 0 if self._down_first else n_s
        self._up_offset = n_s if self._down_first else 0
        self._occ_cache: tuple[np.ndarray, np.ndarray] | None = None
        self._hop_op_cache: dict[tuple[int, int], Any] = {}

    @property
    def n_sites(self) -> int:
        return self._n_sites

    @property
    def n_dn(self) -> int:
        return self._n_dn

    @property
    def n_up(self) -> int:
        return self._n_up

    def _mode_dn(self, site: int) -> int:
        return self._dn_offset + int(site)

    def _mode_up(self, site: int) -> int:
        return self._up_offset + int(site)

    def _normalize_vec(self, state: Any) -> np.ndarray:
        psi = np.asarray(state, dtype=np.complex128).ravel()
        dim = int(self.hilbert.n_states)
        if psi.shape != (dim,):
            raise ValueError(
                f"Expected NetKet state vector of length {dim}, got shape {np.asarray(state).shape}."
            )
        nrm = float(np.linalg.norm(psi))
        return psi / nrm if nrm > 0.0 else psi

    def _occupations(self) -> tuple[np.ndarray, np.ndarray]:
        if self._occ_cache is None:
            states = np.asarray(self.hilbert.all_states(), dtype=np.float64)
            L = self._n_sites
            occ_dn = states[:, self._dn_offset : self._dn_offset + L]
            occ_up = states[:, self._up_offset : self._up_offset + L]
            self._occ_cache = (occ_dn, occ_up)
        return self._occ_cache

    def _fermion_sparse(self, terms: list[str], weights: list[float | complex], *, dtype: Any = np.float64):
        op = self._nk.operator.FermionOperator2nd(
            self.hilbert,
            terms=terms,
            weights=weights,
            cutoff=self.config.cutoff,
            dtype=dtype,
        )
        return op.to_sparse()

    def _hop_sparse(self, m_i: int, m_j: int):
        key = (m_i, m_j)
        if key not in self._hop_op_cache:
            self._hop_op_cache[key] = self._fermion_sparse([f"{m_i}^ {m_j}"], [1.0])
        return self._hop_op_cache[key]

    def _build_eff_op(self, H_eff: EffectiveHubbardHamiltonian):
        if _has_nonzero_peierls(H_eff):
            raise NotImplementedError(
                "NetKetEDBackend does not support nonzero density-dependent peierls_omega; "
                "use ExactMatterBackend or gaussianx.tn.QuimbMPSBackend."
            )
        if H_eff.n_sites != self._n_sites:
            raise ValueError(
                f"H_eff has {H_eff.n_sites} sites, expected {self._n_sites}."
            )
        return to_netket_operator(
            H_eff,
            hilbert=self.hilbert,
            cutoff=self.config.cutoff,
        )

    def expect_operator(
        self,
        state: Any,
        H_eff: EffectiveHubbardHamiltonian,
    ) -> Array:
        r"""Compute exact $\langle \psi | H_{\mathrm{eff}}^{\mathrm{el}} | \psi \rangle$."""
        psi = self._normalize_vec(state)
        H_sp = self._build_eff_op(H_eff).to_sparse()
        val = np.vdot(psi, H_sp @ psi)
        return jnp.asarray(float(np.real(val)), dtype=jnp.float64)

    def moments(
        self,
        state: Any,
        H_eff: EffectiveHubbardHamiltonian | None = None,
    ) -> MatterMoments:
        """Compute exact spin-resolved 1-RDMs, densities, and density-density correlators."""
        psi = self._normalize_vec(state)
        L = self._n_sites
        occ_dn, occ_up = self._occupations()
        prob = np.real(psi.conj() * psi)
        prob_sum = float(np.sum(prob))
        if prob_sum > 0.0:
            prob = prob / prob_sum

        n_dn = prob @ occ_dn
        n_up = prob @ occ_up
        density = n_dn + n_up
        nn_dd = (occ_dn * prob[:, None]).T @ occ_dn
        nn_uu = (occ_up * prob[:, None]).T @ occ_up
        nn_du = (occ_dn * prob[:, None]).T @ occ_up

        one_rdm_dn = np.diag(n_dn).astype(np.complex128)
        one_rdm_up = np.diag(n_up).astype(np.complex128)
        for i in range(L):
            for j in range(i + 1, L):
                val_dn = np.vdot(psi, self._hop_sparse(self._mode_dn(i), self._mode_dn(j)) @ psi)
                one_rdm_dn[i, j] = val_dn
                one_rdm_dn[j, i] = np.conj(val_dn)
                val_up = np.vdot(psi, self._hop_sparse(self._mode_up(i), self._mode_up(j)) @ psi)
                one_rdm_up[i, j] = val_up
                one_rdm_up[j, i] = np.conj(val_up)

        energy = (
            self.expect_operator(psi, H_eff)
            if H_eff is not None
            else jnp.asarray(0.0, dtype=jnp.float64)
        )
        return MatterMoments(
            energy=energy,
            one_rdm_dn=jnp.asarray(one_rdm_dn),
            one_rdm_up=jnp.asarray(one_rdm_up),
            density=jnp.asarray(density, dtype=jnp.float64),
            nn_dd=jnp.asarray(nn_dd, dtype=jnp.float64),
            nn_uu=jnp.asarray(nn_uu, dtype=jnp.float64),
            nn_du=jnp.asarray(nn_du, dtype=jnp.float64),
        )

    def solve_ground(
        self,
        H_eff: EffectiveHubbardHamiltonian,
        *,
        tol: float = 1e-10,
        max_sweeps: int = 12,
        init_state: Any = None,
    ) -> tuple[Array, MatterMoments]:
        """Find exact ground state of `H_eff` via `netket.exact.lanczos_ed`."""
        del max_sweeps  # Lanczos uses tol / maxiter rather than DMRG sweeps.
        nk_op = self._build_eff_op(H_eff)
        scipy_args: dict[str, Any] = {"tol": float(tol)}
        if self.config.maxiter is not None:
            scipy_args["maxiter"] = int(self.config.maxiter)
        if init_state is not None:
            v0 = self._normalize_vec(init_state)
            if not np.issubdtype(np.dtype(nk_op.dtype), np.complexfloating):
                v0 = np.real(v0)
            scipy_args["v0"] = v0
        _, psi0 = netket_lanczos_ground_state(
            nk_op,
            k=1,
            matrix_free=self.config.matrix_free,
            scipy_args=scipy_args,
        )
        psi_n = jnp.asarray(self._normalize_vec(psi0))
        return psi_n, self.moments(psi_n, H_eff=H_eff)

    def step_real_time(
        self,
        state: Any,
        H_eff: EffectiveHubbardHamiltonian,
        dt: float,
    ) -> tuple[Array, MatterMoments]:
        r"""Advance `state` by $\exp(-i\,\mathrm{d}t\,H_{\mathrm{eff}}^{\mathrm{el}})$."""
        from scipy.sparse.linalg import expm_multiply

        psi = self._normalize_vec(state)
        H_sp = self._build_eff_op(H_eff).to_sparse()
        psi_next = expm_multiply((-1.0j * float(dt)) * H_sp, psi)
        psi_next_n = jnp.asarray(self._normalize_vec(psi_next))
        return psi_next_n, self.moments(psi_next_n, H_eff=H_eff)

    def density_density_time_derivative(
        self,
        state: Any,
        H_eff: EffectiveHubbardHamiltonian,
    ) -> Array:
        r"""Return exact real `(N, N)` matrix $2\mathrm{Im}\,\langle\psi | n_i n_j | T_{\mathrm{eff}} \psi\rangle$."""
        psi = self._normalize_vec(state)
        t_off = np.asarray(H_eff.t_mat).copy()
        np.fill_diagonal(t_off, 0.0)
        T_eff = EffectiveHubbardHamiltonian(
            t_mat=jnp.asarray(t_off),
            U=jnp.asarray(0.0, dtype=jnp.float64),
            h_n=jnp.zeros((self._n_sites,), dtype=jnp.float64),
            V_nn=jnp.zeros((self._n_sites, self._n_sites), dtype=jnp.float64),
            const_shift=jnp.asarray(0.0, dtype=jnp.float64),
            peierls_omega=H_eff.peierls_omega,
        )
        T_sp = self._build_eff_op(T_eff).to_sparse()
        T_psi = T_sp @ psi
        w = 2.0 * np.imag(np.conj(psi) * T_psi)
        occ_dn, occ_up = self._occupations()
        n_tot = occ_dn + occ_up
        dC = (n_tot * w[:, None]).T @ n_tot
        return jnp.asarray(dC, dtype=jnp.float64)

    def pair_correlations(
        self,
        state: Any,
        bonds: Sequence[tuple[int, int]] | Array | None = None,
    ) -> PairCorrelations:
        """Compute bare electronic $s$-wave `P_s_ij` and singlet-bond `P_bond` correlation matrices."""
        psi = self._normalize_vec(state)
        L = self._n_sites
        bonds_arr = (
            np.zeros((0, 2), dtype=np.int32)
            if bonds is None
            else np.asarray(bonds, dtype=np.int32).reshape(-1, 2)
        )
        M_bonds = int(bonds_arr.shape[0])
        if self._n_dn < 1 or self._n_up < 1:
            return PairCorrelations(
                P_s_ij=jnp.zeros((L, L), dtype=jnp.complex128),
                P_bond=jnp.zeros((M_bonds, M_bonds), dtype=jnp.complex128),
            )

        P_s = np.zeros((L, L), dtype=np.complex128)
        for i in range(L):
            iu, idn = self._mode_up(i), self._mode_dn(i)
            for j in range(i, L):
                ju, jdn = self._mode_up(j), self._mode_dn(j)
                # c_{i,up}† c_{i,dn}† c_{j,dn} c_{j,up}
                op_sp = self._fermion_sparse([f"{iu}^ {idn}^ {jdn} {ju}"], [1.0])
                val = np.vdot(psi, op_sp @ psi)
                P_s[i, j] = val
                P_s[j, i] = np.conj(val)

        P_bond = np.zeros((M_bonds, M_bonds), dtype=np.complex128)
        for a in range(M_bonds):
            i, j = int(bonds_arr[a, 0]), int(bonds_arr[a, 1])
            for b in range(a, M_bonds):
                k, l_idx = int(bonds_arr[b, 0]), int(bonds_arr[b, 1])
                # b_{(i,j)}† b_{(k,l)} = 0.5 * (c_{j,up}† c_{i,dn}† - c_{j,dn}† c_{i,up}†)
                #                            * (c_{k,dn} c_{l,up} - c_{k,up} c_{l,dn})
                terms = [
                    f"{self._mode_up(j)}^ {self._mode_dn(i)}^ {self._mode_dn(k)} {self._mode_up(l_idx)}",
                    f"{self._mode_up(j)}^ {self._mode_dn(i)}^ {self._mode_up(k)} {self._mode_dn(l_idx)}",
                    f"{self._mode_dn(j)}^ {self._mode_up(i)}^ {self._mode_dn(k)} {self._mode_up(l_idx)}",
                    f"{self._mode_dn(j)}^ {self._mode_up(i)}^ {self._mode_up(k)} {self._mode_dn(l_idx)}",
                ]
                weights = [0.5, -0.5, -0.5, 0.5]
                op_sp = self._fermion_sparse(terms, weights)
                val = np.vdot(psi, op_sp @ psi)
                P_bond[a, b] = val
                P_bond[b, a] = np.conj(val)

        return PairCorrelations(
            P_s_ij=jnp.asarray(P_s, dtype=jnp.complex128),
            P_bond=jnp.asarray(P_bond, dtype=jnp.complex128),
        )


__all__ = [
    "NetKetEDBackend",
    "NetKetEDConfig",
    "NetKetOperatorIR",
    "build_netket_hilbert",
    "netket_lanczos_ground_state",
    "operator_sum_to_netket_terms",
    "to_netket_operator",
]
