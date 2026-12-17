r"""Pure-JAX 2-site DMRG (`dmrg2`) and `JaxMPSBackend` (`MatterBackend` with zero `quimb`).

Implements:

- `dmrg2(H_mpo, init_mps, ...)`: pure-JAX 2-site DMRG over arbitrary homogeneous
  or heterogeneous `MPO` / `MPS` PyTrees, reusing
  `gaussianx.geometry.krylov.lanczos_ground_state_restarted` with bucket-padded
  `@jax.jit` 2-site effective Hamiltonians and optional imaginary-time 2-site
  TDVP warm-up (`imag_time_steps`, Jiang & Shi `arXiv:2607.08176` Sec. II.B).
- `JaxMPSConfig` & `JaxMPSBackend`: 100% pure-JAX implementation of gaussianx's
  `MatterBackend` protocol (ground states via `dmrg2`, real-time evolution via
  `tdvp2_step`, canonical observables, and spin/pair correlations) requiring
  zero optional dependencies.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..geometry.krylov import lanczos_ground_state_restarted
from ..vqs.matter_backend import (
    EffectiveHubbardHamiltonian,
    MatterMoments,
    PairCorrelations,
)
from .mpo_builder import build_effective_hubbard_jax_mpo, normalize_site_order
from .mps import MPO, MPS
from .observables import (
    mps_density_density_time_derivative,
    mps_expect_mpo,
    mps_moments,
    mps_pair_correlations,
    mps_spin_correlations,
)
from .tdvp import (
    _BOND_BUCKETS,
    _MPO_BUCKETS,
    _apply_h2_jax,
    _bond_pair_buckets,
    _bucket,
    _pad_to,
    _split_2site_jax,
    advance_left_env_bucketed,
    advance_right_env_bucketed,
    tdvp2_step,
)


@dataclass(frozen=True)
class DMRGResult:
    """Result container returned by pure-JAX `dmrg2`."""

    mps: MPS
    energy: float
    energies: tuple[float, ...]
    max_trunc_err: float
    converged: bool
    n_sweeps: int


@partial(jax.jit, static_argnums=(5, 6))
def _lanczos_h2_jit(
    L: Array,
    W1: Array,
    W2: Array,
    R: Array,
    theta0: Array,
    m_eff: int,
    max_restarts: int,
    tol: Array,
) -> tuple[Array, Array]:
    shape = theta0.shape
    v_init = theta0.reshape(-1)
    nrm0 = jnp.linalg.norm(v_init).real
    v_norm = v_init / jnp.where(nrm0 > 0.0, nrm0, 1.0)
    mv = lambda v: _apply_h2_jax(L, W1, W2, R, v, shape)  # noqa: E731
    hv0 = mv(v_norm)
    e_init = jnp.real(jnp.vdot(v_norm, hv0))
    res0 = jnp.linalg.norm(hv0 - e_init * v_norm).real

    def _run_lanczos(_):
        return lanczos_ground_state_restarted(
            mv, v_norm, m=m_eff, max_restarts=max_restarts, tol=tol, reorth=True
        )

    e0, v0 = jax.lax.cond(
        res0 <= tol,
        lambda _: (e_init, v_norm),
        _run_lanczos,
        operand=None,
    )
    return e0, v0.reshape(shape)


def _solve_h2_bucketed(
    L: Array,
    W1: Array,
    W2: Array,
    R: Array,
    theta0: Array,
    *,
    lanczos_m: int,
    max_restarts: int,
    tol: float,
) -> tuple[float, Array]:
    chi_L, d1, d2, chi_R = theta0.shape
    D_L, D_M = W1.shape[0], W1.shape[1]
    D_R = W2.shape[1]
    pL, pR = _bond_pair_buckets(chi_L, chi_R)
    pD = _bucket(max(D_L, D_M, D_R), _MPO_BUCKETS)
    m_eff = min(int(lanczos_m), pL * d1 * d2 * pR)
    e0, theta_pad = _lanczos_h2_jit(
        _pad_to(L, (pL, pD, pL)),
        _pad_to(W1, (pD, pD, d1, d1)),
        _pad_to(W2, (pD, pD, d2, d2)),
        _pad_to(R, (pR, pD, pR)),
        _pad_to(theta0, (pL, d1, d2, pR)),
        m_eff,
        int(max_restarts),
        jnp.asarray(tol, dtype=jnp.float64),
    )
    return float(e0), theta_pad[:chi_L, :, :, :chi_R]


def dmrg2(
    H_mpo: MPO,
    init_mps: MPS,
    *,
    max_bond: int = 128,
    bond_dims: Sequence[int] | None = None,
    cutoff: float = 1e-12,
    max_sweeps: int = 12,
    tol: float = 1e-10,
    lanczos_m: int = 16,
    lanczos_restarts: int = 3,
    lanczos_tol: float | None = None,
    imag_time_steps: int = 0,
    imag_time_dtau: float = 0.05,
) -> DMRGResult:
    r"""Pure-JAX 2-site DMRG ground-state solver for arbitrary `MPO` / `MPS` PyTrees.

    Parameters
    ----------
    H_mpo : MPO
        Hermitian Matrix Product Operator (homogeneous or heterogeneous sites).
    init_mps : MPS
        Initial trial Matrix Product State.
    max_bond : int, optional
        Maximum bond dimension $\chi$ (default `128`).
    bond_dims : Sequence[int] or None, optional
        Optional per-sweep bond-dimension schedule; defaults to ramping up to `max_bond`.
    cutoff : float, optional
        SVD singular-value truncation cutoff (`rsum2` scale, default `1e-12`).
    max_sweeps : int, optional
        Maximum full `L -> R -> L` sweeps (default `12`).
    tol : float, optional
        Sweep energy convergence tolerance $|\Delta E| < \mathrm{tol}$ (default `1e-10`).
    lanczos_m : int, optional
        Krylov subspace dimension per Lanczos cycle (default `24`).
    lanczos_restarts : int, optional
        Maximum Lanczos restarts per 2-site update (default `3`).
    lanczos_tol : float or None, optional
        Local Lanczos residual tolerance (defaults to `min(max(tol * 0.1, 1e-11), 1e-8)`).
    imag_time_steps : int, optional
        Optional imaginary-time 2-site TDVP warm-up steps before DMRG sweeps (default `0`).
    imag_time_dtau : float, optional
        Imaginary-time step $\mathrm{d}\tau$ for warm-up (default `0.05`).
    """
    N = init_mps.n_sites
    if H_mpo.n_sites != N:
        raise ValueError(f"MPO ({H_mpo.n_sites}) and MPS ({N}) length mismatch.")
    if N < 1:
        raise ValueError("dmrg2 requires at least 1 site.")

    with jax.enable_x64():
        use_cplx = bool(
            jnp.issubdtype(init_mps.dtype, jnp.complexfloating)
            or jnp.issubdtype(H_mpo.dtype, jnp.complexfloating)
        )
        dtype = jnp.complex128 if use_cplx else jnp.float64

        psi = init_mps.astype(dtype).canonicalize(0).normalize()
        mpo = H_mpo.astype(dtype)

        if N == 1:
            H_dense = mpo.tensors[0][0, 0]
            evals, evecs = jnp.linalg.eigh(0.5 * (H_dense + H_dense.conj().T))
            gs = MPS((evecs[:, 0].reshape(1, -1, 1),), center=0).normalize()
            e0 = float(evals[0])
            return DMRGResult(gs, e0, (e0,), 0.0, True, 1)

        if imag_time_steps > 0:
            warm_bond = min(int(max_bond), 32)
            for _ in range(int(imag_time_steps)):
                psi = tdvp2_step(
                    psi,
                    mpo,
                    imag_time_dtau,
                    max_bond=warm_bond,
                    cutoff=cutoff,
                    krylov_m=min(lanczos_m, 20),
                    imag_time=True,
                )

        W = list(mpo.tensors)
        A = list(psi.tensors)
        R_envs: list[Array] = [jnp.ones((1, 1, 1), dtype=dtype)] * N
        for k in range(N - 1, 0, -1):
            R_envs[k - 1] = advance_right_env_bucketed(R_envs[k], A[k], W[k])
        L_envs: list[Array] = [jnp.ones((1, 1, 1), dtype=dtype)] * N

        if bond_dims is not None and len(bond_dims) > 0:
            sched = [int(b) for b in bond_dims]
        else:
            sched = [int(max_bond)]
        min_sweeps = len(sched)
        loc_tol = (
            float(lanczos_tol)
            if lanczos_tol is not None
            else min(max(float(tol) * 0.1, 1e-11), 1e-8)
        )

        energies: list[float] = []
        # Initial energy via already-built right environment R_envs[0] (O(1) cost!)
        prev_e = float(
            jnp.real(
                jnp.vdot(
                    A[0].reshape(-1),
                    jnp.einsum("awk,ksr,wvus,bvr->aub", L_envs[0], A[0], W[0], R_envs[0]).reshape(-1),
                )
            )
        )
        converged = False
        max_trunc_err = 0.0
        last_dE = 1.0
        force_tight = min_sweeps <= 1

        for sw in range(int(max_sweeps)):
            chi_sw = sched[min(sw, len(sched) - 1)]
            # Adaptive local Lanczos tolerance: coarse only on earlier bond-ramp stages;
            # never exit early until a sweep has executed at the full local tolerance.
            if sw < min_sweeps - 1:
                sw_tol = max(loc_tol, min(1e-3, 1e-2 * last_dE))
            elif force_tight:
                sw_tol = loc_tol
            else:
                sw_tol = max(loc_tol, min(1e-5, 1e-2 * last_dE))
            sw_trunc = 0.0
            e_last = prev_e

            # Left-to-right half-sweep
            for i in range(N - 1):
                theta0 = jnp.einsum("lsa,atr->lstr", A[i], A[i + 1])
                e_loc, theta_opt = _solve_h2_bucketed(
                    L_envs[i],
                    W[i],
                    W[i + 1],
                    R_envs[i + 1],
                    theta0,
                    lanczos_m=lanczos_m,
                    max_restarts=lanczos_restarts,
                    tol=sw_tol,
                )
                A_new, B_new, tr_err = _split_2site_jax(
                    theta_opt, absorb="right", max_bond=chi_sw, cutoff=cutoff
                )
                sw_trunc = max(sw_trunc, tr_err)
                A[i] = A_new
                A[i + 1] = B_new
                L_envs[i + 1] = advance_left_env_bucketed(L_envs[i], A_new, W[i])
                e_last = e_loc

            # Right-to-left half-sweep
            for i in range(N - 2, -1, -1):
                theta0 = jnp.einsum("lsa,atr->lstr", A[i], A[i + 1])
                e_loc, theta_opt = _solve_h2_bucketed(
                    L_envs[i],
                    W[i],
                    W[i + 1],
                    R_envs[i + 1],
                    theta0,
                    lanczos_m=lanczos_m,
                    max_restarts=lanczos_restarts,
                    tol=sw_tol,
                )
                A_new, B_new, tr_err = _split_2site_jax(
                    theta_opt, absorb="left", max_bond=chi_sw, cutoff=cutoff
                )
                sw_trunc = max(sw_trunc, tr_err)
                A[i] = A_new
                A[i + 1] = B_new
                R_envs[i] = advance_right_env_bucketed(R_envs[i + 1], B_new, W[i + 1])
                e_last = e_loc

            # Normalize orthogonality center at site 0
            nrm0 = jnp.linalg.norm(A[0]).real
            A[0] = A[0] / jnp.where(nrm0 > 0.0, nrm0, 1.0)
            energies.append(e_last)
            max_trunc_err = sw_trunc
            last_dE = abs(e_last - prev_e)

            if (sw + 1) >= min_sweeps and last_dE < float(tol):
                if sw_tol <= loc_tol * 1.01:
                    converged = True
                    break
                force_tight = True
            elif (sw + 1) >= min_sweeps and last_dE < float(tol) * 10.0:
                force_tight = True
            prev_e = e_last

        final_mps = MPS(tuple(A), center=0).normalize()
        return DMRGResult(
            mps=final_mps,
            energy=energies[-1],
            energies=tuple(energies),
            max_trunc_err=max_trunc_err,
            converged=converged,
            n_sweeps=len(energies),
        )


# ---------------------------------------------------------------------------
# Pure-JAX MatterBackend implementation (zero `quimb` dependency)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class JaxMPSConfig:
    r"""Hyperparameters for pure-JAX `JaxMPSBackend` (`dmrg2` & `tdvp2_step`)."""

    max_bond: int = 128
    bond_dims: tuple[int, ...] | None = None
    cutoff: float = 1e-10
    mpo_cutoff: float = 1e-12
    max_sweeps: int = 12
    dmrg_tol: float = 1e-10
    penalty: float = 20.0
    max_number_var: float = 1e-6
    lanczos_m: int = 16
    lanczos_restarts: int = 3
    lanczos_tol: float | None = None
    imag_time_steps: int = 0
    imag_time_dtau: float = 0.05
    tdvp_krylov_m: int = 20
    tdvp_cutoff: float = 1e-12
    tdvp_max_bond: int | None = None
    apply_max_bond: int | None = None
    site_order: tuple[int, ...] | None = None
    seed: int = 42


@dataclass
class JaxMPSBackend:
    r"""100% pure-JAX Matrix Product State backend implementing gaussianx's `MatterBackend` protocol."""

    n_sites: int
    n_dn: int
    n_up: int
    config: JaxMPSConfig = field(default_factory=JaxMPSConfig)
    _site_order: tuple[int, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.n_sites < 2:
            raise ValueError(f"JaxMPSBackend requires n_sites >= 2, got {self.n_sites}.")
        if not (0 <= self.n_dn <= self.n_sites and 0 <= self.n_up <= self.n_sites):
            raise ValueError(
                f"Invalid electron counts (n_dn={self.n_dn}, n_up={self.n_up}) for n_sites={self.n_sites}."
            )
        self._site_order = normalize_site_order(self.n_sites, self.config.site_order)

    @property
    def site_order(self) -> tuple[int, ...]:
        """Validated permutation mapping MPS chain position to physical lattice site."""
        return self._site_order

    def _is_hamiltonian_complex(self, H_eff: EffectiveHubbardHamiltonian) -> bool:
        t_np = np.asarray(H_eff.t_mat)
        if np.iscomplexobj(t_np) and float(np.max(np.abs(np.imag(t_np)))) > 1e-15:
            return True
        if (
            H_eff.peierls_omega is not None
            and float(np.max(np.abs(np.asarray(H_eff.peierls_omega)))) > 1e-14
        ):
            return True
        return False

    @staticmethod
    def _number_stats_from_moments(mom: MatterMoments) -> tuple[float, float, float, float]:
        n_dn_mean = float(jnp.real(jnp.trace(mom.one_rdm_dn)))
        n_up_mean = float(jnp.real(jnp.trace(mom.one_rdm_up)))
        var_dn = max(0.0, float(jnp.sum(mom.nn_dd)) - n_dn_mean**2)
        var_up = max(0.0, float(jnp.sum(mom.nn_uu)) - n_up_mean**2)
        return n_dn_mean, n_up_mean, var_dn, var_up

    def number_variance(self, state: MPS) -> tuple[float, float]:
        r"""Return $(\operatorname{Var}(\hat N_\downarrow), \operatorname{Var}(\hat N_\uparrow))$ of an MPS."""
        _, _, var_dn, var_up = self._number_stats_from_moments(self.moments(state))
        return var_dn, var_up

    def expect_operator(
        self,
        state: MPS,
        H_eff: EffectiveHubbardHamiltonian,
    ) -> Array:
        r"""Compute exact unpenalized $\langle \psi | H_{\mathrm{eff}}^{\mathrm{el}} | \psi \rangle$."""
        H_mpo = build_effective_hubbard_jax_mpo(
            H_eff,
            site_order=self._site_order,
            penalty=0.0,
            mpo_cutoff=self.config.mpo_cutoff,
        )
        return jnp.asarray(mps_expect_mpo(state, H_mpo), dtype=jnp.float64)

    def moments(
        self,
        state: MPS,
        H_eff: EffectiveHubbardHamiltonian | None = None,
    ) -> MatterMoments:
        """Compute canonical one- and two-body `MatterMoments` (with unpenalized energy if `H_eff` given)."""
        return mps_moments(
            state,
            site_order=self._site_order,
            H_eff=H_eff,
            mpo_cutoff=self.config.mpo_cutoff,
        )

    def spin_correlations(self, state: MPS) -> Array:
        r"""Compute exact `(N, N)` vector spin–spin correlation matrix $\langle \mathbf{S}_i \cdot \mathbf{S}_j \rangle$."""
        return mps_spin_correlations(state, site_order=self._site_order)

    def solve_ground(
        self,
        H_eff: EffectiveHubbardHamiltonian,
        *,
        tol: float | None = None,
        max_sweeps: int | None = None,
        init_state: MPS | None = None,
    ) -> tuple[MPS, MatterMoments]:
        r"""Find ground state of `H_eff` via pure-JAX `dmrg2` and return `(mps, unpenalized_moments)`."""
        is_cplx = self._is_hamiltonian_complex(H_eff)
        H_pen = build_effective_hubbard_jax_mpo(
            H_eff,
            site_order=self._site_order,
            n_dn=self.n_dn,
            n_up=self.n_up,
            penalty=self.config.penalty,
            mpo_cutoff=self.config.mpo_cutoff,
        )

        if init_state is not None:
            p0 = init_state.astype(jnp.complex128) if is_cplx else init_state
        else:
            p0 = MPS.random_sector_fermion(
                self.n_sites,
                self.n_dn,
                self.n_up,
                is_complex=is_cplx,
                seed=self.config.seed,
            )

        if self.config.bond_dims is not None:
            bond_dims = list(self.config.bond_dims)
        elif init_state is not None:
            bond_dims = [self.config.max_bond]
        else:
            mb = self.config.max_bond
            bond_dims = list(dict.fromkeys([min(32, mb), min(64, mb), mb]))

        eff_tol = self.config.dmrg_tol if tol is None else float(tol)
        eff_sweeps = self.config.max_sweeps if max_sweeps is None else int(max_sweeps)

        res = dmrg2(
            H_pen,
            p0,
            max_bond=self.config.max_bond,
            bond_dims=bond_dims,
            cutoff=self.config.cutoff,
            max_sweeps=eff_sweeps,
            tol=eff_tol,
            lanczos_m=self.config.lanczos_m,
            lanczos_restarts=self.config.lanczos_restarts,
            lanczos_tol=self.config.lanczos_tol,
            imag_time_steps=self.config.imag_time_steps if init_state is None else 0,
            imag_time_dtau=self.config.imag_time_dtau,
        )
        psi = res.mps

        # Always compute UNPENALIZED <H_eff> and assert particle-number conservation
        mom = self.moments(psi, H_eff=H_eff)
        n_dn_mean, n_up_mean, var_dn, var_up = self._number_stats_from_moments(mom)
        tot_var = var_dn + var_up

        if (
            abs(n_dn_mean - self.n_dn) > 1e-3
            or abs(n_up_mean - self.n_up) > 1e-3
            or tot_var >= self.config.max_number_var
        ):
            raise RuntimeError(
                f"JaxMPSBackend.solve_ground violated particle-number conservation: "
                f"<N_dn>={n_dn_mean:.6f} (target {self.n_dn}), "
                f"<N_up>={n_up_mean:.6f} (target {self.n_up}), "
                f"Var(N_dn)+Var(N_up)={tot_var:.3e} >= max_number_var={self.config.max_number_var:.3e}. "
                f"Increase config.penalty, config.max_bond, or config.max_sweeps."
            )

        return psi, mom

    def step_real_time(
        self,
        state: MPS,
        H_eff: EffectiveHubbardHamiltonian,
        dt: float,
    ) -> tuple[MPS, MatterMoments]:
        r"""Advance `MPS` by $\exp(-i\,\mathrm{d}t\,H_{\mathrm{eff}}^{\mathrm{el}})$ via unpenalized pure-JAX `tdvp2_step`."""
        H_mpo = build_effective_hubbard_jax_mpo(
            H_eff,
            site_order=self._site_order,
            penalty=0.0,
            mpo_cutoff=self.config.mpo_cutoff,
        )
        max_bond = (
            self.config.max_bond
            if self.config.tdvp_max_bond is None
            else self.config.tdvp_max_bond
        )
        next_mps = tdvp2_step(
            state,
            H_mpo,
            dt,
            max_bond=max_bond,
            cutoff=self.config.tdvp_cutoff,
            krylov_m=self.config.tdvp_krylov_m,
            imag_time=False,
        )
        return next_mps, self.moments(next_mps, H_eff=H_eff)

    def step_imag_time(
        self,
        state: MPS | None,
        H_eff: EffectiveHubbardHamiltonian,
        dtau: float,
        *,
        n_steps: int = 1,
        penalty: float | None = None,
    ) -> tuple[MPS, MatterMoments]:
        r"""Advance `MPS` in imaginary time $\exp(-\mathrm{d}\tau\,H_{\mathrm{eff}}^{\mathrm{el}})$ via pure-JAX `tdvp2_step(..., imag_time=True)`.

        Uses the configured particle-number penalty during imaginary-time propagation
        to suppress sector leakage from SVD truncation, and returns unpenalized
        `MatterMoments`.
        """
        is_cplx = self._is_hamiltonian_complex(H_eff)
        eff_pen = self.config.penalty if penalty is None else float(penalty)
        H_mpo = build_effective_hubbard_jax_mpo(
            H_eff,
            site_order=self._site_order,
            n_dn=self.n_dn if eff_pen > 0.0 else None,
            n_up=self.n_up if eff_pen > 0.0 else None,
            penalty=eff_pen,
            mpo_cutoff=self.config.mpo_cutoff,
        )
        if state is None:
            psi = MPS.random_sector_fermion(
                self.n_sites,
                self.n_dn,
                self.n_up,
                is_complex=is_cplx,
                seed=self.config.seed,
            )
        else:
            psi = state.astype(jnp.complex128) if is_cplx else state

        max_bond = (
            self.config.max_bond
            if self.config.tdvp_max_bond is None
            else self.config.tdvp_max_bond
        )
        for _ in range(int(n_steps)):
            psi = tdvp2_step(
                psi,
                H_mpo,
                dtau,
                max_bond=max_bond,
                cutoff=self.config.tdvp_cutoff,
                krylov_m=self.config.tdvp_krylov_m,
                imag_time=True,
            )
        return psi, self.moments(psi, H_eff=H_eff)

    def density_density_time_derivative(
        self,
        state: MPS,
        H_eff: EffectiveHubbardHamiltonian,
    ) -> Array:
        r"""Return exact real `(N, N)` matrix $2\operatorname{Im}\langle\psi | n_i n_j | T_{\mathrm{eff}} \psi\rangle$."""
        apply_mb = (
            max(4 * self.config.max_bond, 256)
            if self.config.apply_max_bond is None
            else self.config.apply_max_bond
        )
        return mps_density_density_time_derivative(
            state,
            H_eff,
            site_order=self._site_order,
            mpo_cutoff=self.config.mpo_cutoff,
            apply_max_bond=apply_mb,
        )

    def pair_correlations(
        self,
        state: MPS,
        bonds: Sequence[tuple[int, int]] | Array | None = None,
    ) -> PairCorrelations:
        """Compute bare $s$-wave `P_s_ij` and singlet-bond `P_bond` correlation matrices."""
        return mps_pair_correlations(state, site_order=self._site_order, bonds=bonds)


__all__ = [
    "DMRGResult",
    "JaxMPSBackend",
    "JaxMPSConfig",
    "dmrg2",
]
