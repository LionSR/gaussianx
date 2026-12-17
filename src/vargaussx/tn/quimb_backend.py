r"""`quimb` Matrix Product State implementation of VarGaussX's `MatterBackend` protocol.

Provides `QuimbMPSConfig` and `QuimbMPSBackend`, connecting VarGaussX's Gaussian
partial-contraction and moving-frame pullback engine to `quimb.tensor.DMRG2`
(ground states), symmetric 2-site TDVP (`tdvp.py`, real time), and canonical
transfer-matrix sweeps (`observables.py`, 1-RDM, 2-RDM, pairing, and transition
$\mathrm{d}\langle n_i n_j\rangle/\mathrm{d}t$).

All `quimb` imports are strictly lazy via `_require_quimb()`, keeping core
`import vargaussx` 100% pure JAX.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import jax.numpy as jnp
import numpy as np
from jax import Array

from ..vqs.matter_backend import (
    EffectiveHubbardHamiltonian,
    MatterMoments,
    PairCorrelations,
)
from .mpo_builder import (
    _require_quimb,
    build_effective_hubbard_mpo,
    normalize_site_order,
    transpose_mpo_phys,
)
from .observables import (
    mps_density_density_time_derivative,
    mps_expect_mpo,
    mps_moments,
    mps_pair_correlations,
)
from .tdvp import tdvp2_step


@dataclass(frozen=True)
class QuimbMPSConfig:
    r"""Hyperparameters for `QuimbMPSBackend` (`DMRG2` ground states & 2-site TDVP).

    Attributes
    ----------
    max_bond : int
        Maximum MPS bond dimension $\chi$.
    bond_dims : tuple[int, ...] or None
        Optional explicit DMRG2 bond-dimension schedule across sweeps.
    cutoff : float
        SVD truncation cutoff inside DMRG2.
    mpo_cutoff : float
        SVD compression cutoff for the compiled effective Hamiltonian MPO.
    max_sweeps : int
        Maximum DMRG2 sweeps per ground-state solve.
    dmrg_tol : float
        Energy convergence tolerance for DMRG2.
    penalty : float
        Quadratic particle-number penalty $\Lambda [(\hat N_\uparrow - N_\uparrow)^2 + (\hat N_\downarrow - N_\downarrow)^2]$
        applied during DMRG2 ground-state solves (`0.0` is always used in real-time TDVP).
    max_number_var : float
        Upper bound asserted on $\operatorname{Var}(\hat N_\downarrow) + \operatorname{Var}(\hat N_\uparrow)$
        after every ground-state solve.
    tdvp_krylov_m : int
        Krylov subspace dimension for 2-site TDVP local matrix exponentials.
    tdvp_cutoff : float
        SVD truncation cutoff during 2-site TDVP splits.
    tdvp_max_bond : int or None
        Maximum bond dimension during TDVP (defaults to `max_bond`).
    apply_max_bond : int or None
        Maximum bond dimension for $T_{\mathrm{eff}} |\psi\rangle$ in `density_density_time_derivative`.
    site_order : tuple[int, ...] or None
        Permutation mapping MPS chain position `p` to physical lattice site `pi(p)`.
    seed : int
        Deterministic RNG seed for initial sector-pure trial states.
    verbosity : int
        `quimb.tensor.DMRG2` verbosity (`0` = silent).
    """

    max_bond: int = 128
    bond_dims: tuple[int, ...] | None = None
    cutoff: float = 1e-10
    mpo_cutoff: float = 1e-12
    max_sweeps: int = 12
    dmrg_tol: float = 1e-10
    penalty: float = 20.0
    max_number_var: float = 1e-6
    local_eig_tol: float | None = None
    local_eig_ncv: int = 16
    tdvp_krylov_m: int = 20
    tdvp_cutoff: float = 1e-12
    tdvp_max_bond: int | None = None
    apply_max_bond: int | None = None
    site_order: tuple[int, ...] | None = None
    seed: int = 42
    verbosity: int = 0


def _build_initial_sector_mps(
    n_sites: int,
    n_dn: int,
    n_up: int,
    *,
    is_complex: bool,
    seed: int,
) -> Any:
    r"""Build a small-bond normalized trial MPS strictly inside the $(N_\downarrow, N_\uparrow)$ sector.

    Combines staggered AFM/Néel, checkerboard CDW/doublon, and deterministic random
    configurations in the target $(N_\downarrow, N_\uparrow)$ sector so initial
    particle-number variance is identically zero and both AFM and CDW basins have
    nonzero initial overlap.
    """
    qtn = _require_quimb()
    N = n_sites
    rng = np.random.default_rng(seed)

    def _encode(dn_sites: Sequence[int], up_sites: Sequence[int]) -> tuple[int, ...]:
        code = [0] * N
        for s in up_sites:
            code[int(s)] += 1
        for s in dn_sites:
            code[int(s)] += 2
        return tuple(code)

    configs_set: list[tuple[int, ...]] = []

    def _add(cfg: tuple[int, ...]) -> None:
        if cfg not in configs_set:
            configs_set.append(cfg)

    even = list(range(0, N, 2))
    odd = list(range(1, N, 2))
    even_first = even + odd
    odd_first = odd + even

    # AFM / Néel-like states
    _add(_encode(odd_first[:n_dn], even_first[:n_up]))
    _add(_encode(even_first[:n_dn], odd_first[:n_up]))
    # CDW / bipolaronic states (doublons on even or odd sublattice)
    _add(_encode(even_first[:n_dn], even_first[:n_up]))
    _add(_encode(odd_first[:n_dn], odd_first[:n_up]))
    # Deterministic random sector states for full symmetry coverage
    for _ in range(4):
        dn_r = rng.choice(N, size=n_dn, replace=False) if n_dn > 0 else []
        up_r = rng.choice(N, size=n_up, replace=False) if n_up > 0 else []
        _add(_encode(dn_r, up_r))

    M = len(configs_set)
    dtype = np.complex128 if is_complex else np.float64
    if is_complex:
        weights = rng.normal(size=M) + 1j * rng.normal(size=M)
    else:
        weights = rng.normal(size=M)
    weights = weights / np.linalg.norm(weights)

    arrays: list[np.ndarray] = []
    for k in range(N):
        if k == 0:
            W = np.zeros((M, 4), dtype=dtype)
            for m, cfg in enumerate(configs_set):
                W[m, cfg[0]] = weights[m]
        elif k == N - 1:
            W = np.zeros((M, 4), dtype=dtype)
            for m, cfg in enumerate(configs_set):
                W[m, cfg[k]] = 1.0
        else:
            W = np.zeros((M, M, 4), dtype=dtype)
            for m, cfg in enumerate(configs_set):
                W[m, m, cfg[k]] = 1.0
        arrays.append(W)

    mps = qtn.MatrixProductState(arrays, shape="lrp")
    mps.canonicalize(0, inplace=True)
    nrm = float(np.real(mps.norm()))
    if nrm > 0.0:
        mps[0].modify(data=mps[0].data / nrm)
    return mps


@dataclass
class QuimbMPSBackend:
    r"""`quimb` MPS backend implementing VarGaussX's `MatterBackend` protocol."""

    n_sites: int
    n_dn: int
    n_up: int
    config: QuimbMPSConfig = field(default_factory=QuimbMPSConfig)
    _site_order: tuple[int, ...] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.n_sites < 2:
            raise ValueError(f"QuimbMPSBackend requires n_sites >= 2, got {self.n_sites}.")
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
        if H_eff.peierls_omega is not None and float(
            np.max(np.abs(np.asarray(H_eff.peierls_omega)))
        ) > 1e-14:
            return True
        return False

    def number_variance(self, state: Any) -> tuple[float, float]:
        r"""Return $(\operatorname{Var}(\hat N_\downarrow), \operatorname{Var}(\hat N_\uparrow))$ of an MPS."""
        mom = self.moments(state)
        n_dn_mean = float(np.real(np.trace(np.asarray(mom.one_rdm_dn))))
        n_up_mean = float(np.real(np.trace(np.asarray(mom.one_rdm_up))))
        var_dn = max(0.0, float(np.sum(np.asarray(mom.nn_dd))) - n_dn_mean**2)
        var_up = max(0.0, float(np.sum(np.asarray(mom.nn_uu))) - n_up_mean**2)
        return var_dn, var_up

    def expect_operator(
        self,
        state: Any,
        H_eff: EffectiveHubbardHamiltonian,
    ) -> Array:
        r"""Compute exact unpenalized $\langle \psi | H_{\mathrm{eff}}^{\mathrm{el}} | \psi \rangle$."""
        H_mpo = build_effective_hubbard_mpo(
            H_eff,
            site_order=self._site_order,
            penalty=0.0,
            mpo_cutoff=self.config.mpo_cutoff,
        )
        return jnp.asarray(mps_expect_mpo(state, H_mpo), dtype=jnp.float64)

    def moments(
        self,
        state: Any,
        H_eff: EffectiveHubbardHamiltonian | None = None,
    ) -> MatterMoments:
        """Compute canonical one- and two-body `MatterMoments` (with unpenalized energy if `H_eff` given)."""
        return mps_moments(
            state,
            site_order=self._site_order,
            H_eff=H_eff,
            mpo_cutoff=self.config.mpo_cutoff,
        )

    def solve_ground(
        self,
        H_eff: EffectiveHubbardHamiltonian,
        *,
        tol: float | None = None,
        max_sweeps: int | None = None,
        init_state: Any = None,
    ) -> tuple[Any, MatterMoments]:
        r"""Find ground state of `H_eff` via `quimb.tensor.DMRG2` and return `(mps, unpenalized_moments)`."""
        qtn = _require_quimb()
        is_cplx = self._is_hamiltonian_complex(H_eff)

        H_pen = build_effective_hubbard_mpo(
            H_eff,
            site_order=self._site_order,
            n_dn=self.n_dn,
            n_up=self.n_up,
            penalty=self.config.penalty,
            mpo_cutoff=self.config.mpo_cutoff,
        )
        H_pen_T = transpose_mpo_phys(H_pen)

        if init_state is not None:
            p0 = init_state.copy()
            if is_cplx:
                p0.astype_("complex128")
        else:
            p0 = _build_initial_sector_mps(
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

        dmrg = qtn.DMRG2(
            H_pen_T,
            bond_dims=bond_dims,
            cutoffs=self.config.cutoff,
            p0=p0,
        )
        loc_tol = (
            self.config.local_eig_tol
            if self.config.local_eig_tol is not None
            else min(max(eff_tol * 1e-1, 1e-9), 1e-7)
        )
        dmrg.opts["local_eig_tol"] = loc_tol
        dmrg.opts["local_eig_ncv"] = self.config.local_eig_ncv
        dmrg.opts["default_sweep_sequence"] = "RL"
        dmrg.solve(
            tol=eff_tol,
            max_sweeps=eff_sweeps,
            sweep_sequence="RL",
            verbosity=self.config.verbosity,
            suppress_warnings=True,
        )

        psi = dmrg.state.copy()
        psi.canonicalize(0, inplace=True)
        nrm = float(np.real(psi.norm()))
        if nrm > 0.0:
            psi[0].modify(data=psi[0].data / nrm)

        # Always compute UNPENALIZED <H_eff> and assert particle-number conservation!
        mom = self.moments(psi, H_eff=H_eff)
        n_dn_mean = float(np.real(np.trace(np.asarray(mom.one_rdm_dn))))
        n_up_mean = float(np.real(np.trace(np.asarray(mom.one_rdm_up))))
        var_dn = max(0.0, float(np.sum(np.asarray(mom.nn_dd))) - n_dn_mean**2)
        var_up = max(0.0, float(np.sum(np.asarray(mom.nn_uu))) - n_up_mean**2)
        tot_var = var_dn + var_up

        if (
            abs(n_dn_mean - self.n_dn) > 1e-3
            or abs(n_up_mean - self.n_up) > 1e-3
            or tot_var >= self.config.max_number_var
        ):
            raise RuntimeError(
                f"QuimbMPSBackend.solve_ground violated particle-number conservation: "
                f"<N_dn>={n_dn_mean:.6f} (target {self.n_dn}), "
                f"<N_up>={n_up_mean:.6f} (target {self.n_up}), "
                f"Var(N_dn)+Var(N_up)={tot_var:.3e} >= max_number_var={self.config.max_number_var:.3e}. "
                f"Increase config.penalty, config.max_bond, or config.max_sweeps."
            )

        return psi, mom

    def step_real_time(
        self,
        state: Any,
        H_eff: EffectiveHubbardHamiltonian,
        dt: float,
    ) -> tuple[Any, MatterMoments]:
        r"""Advance MPS by $\exp(-i\,\mathrm{d}t\,H_{\mathrm{eff}}^{\mathrm{el}})$ via unpenalized symmetric 2-site TDVP."""
        H_mpo = build_effective_hubbard_mpo(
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
        )
        return next_mps, self.moments(next_mps, H_eff=H_eff)

    def density_density_time_derivative(
        self,
        state: Any,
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
        state: Any,
        bonds: Sequence[tuple[int, int]] | Array | None = None,
    ) -> PairCorrelations:
        """Compute bare $s$-wave `P_s_ij` and singlet-bond `P_bond` correlation matrices."""
        return mps_pair_correlations(state, site_order=self._site_order, bonds=bonds)


__all__ = [
    "QuimbMPSBackend",
    "QuimbMPSConfig",
]
