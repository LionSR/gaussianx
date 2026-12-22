r"""`quimb` Matrix Product State implementation of gaussianx's `MatterBackend` protocol + multi-statistics `solve_dmrg2`.

Connects gaussianx's Gaussian partial-contraction and moving-frame pullback
engine directly to:

- `quimb.tensor.DMRG2` (`QuimbMPSBackend.solve_ground` and multi-statistics
  `solve_dmrg2` across fermions, bosons, spins, and heterogeneous chains),
- symmetric 2-site TDVP (`tdvp.py`, real time and imaginary time),
- canonical transfer-matrix sweeps (`observables.py`, 1-RDM, 2-RDM, spin–spin,
  pairing, entanglement entropy, and transition $\mathrm{d}\langle n_i n_j\rangle/\mathrm{d}t$).

All `quimb` imports are strictly lazy via `_require_quimb()`, keeping core
`import gaussianx` and `import gaussianx.tn` 100% pure JAX/NumPy until invoked.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
import math
from typing import Any

import jax.numpy as jnp
import numpy as np
from jax import Array

from ..results import SolveResult
from ..vqs.matter_backend import (
    EffectiveHubbardHamiltonian,
    MatterMoments,
    PairCorrelations,
)
from .mpo_builder import (
    _require_quimb,
    build_effective_hubbard_mpo,
    build_mpo,
    normalize_site_order,
    random_mps,
    random_sector_mps,
    transpose_mpo_phys,
)
from .observables import (
    mps_density_density_time_derivative,
    mps_expect_mpo,
    mps_moments,
    mps_pair_correlations,
    mps_spin_correlations,
)
from .sites import LocalSite
from .tdvp import tdvp2_step


def solve_dmrg2(
    op_or_mpo: Any,
    sites: Sequence[LocalSite] | None = None,
    *,
    bond_dims: int | Sequence[int] | None = None,
    max_bond: int = 64,
    cutoffs: float | Sequence[float] = 1e-10,
    mpo_cutoff: float = 1e-12,
    tol: float = 1e-10,
    max_sweeps: int = 12,
    min_sweeps: int = 0,
    p0: Any = None,
    penalty_terms: Sequence[tuple[Any, ...]] | None = None,
    site_order: Sequence[int] | None = None,
    local_eig_tol: float | None = None,
    local_eig_ncv: int = 16,
    seed: int = 42,
    verbosity: int = 0,
    threads: int | None = 1,
) -> SolveResult:
    r"""Solve the ground state of any gaussianx operator or `quimb` MPO via `quimb.tensor.DMRG2`.

    Works uniformly for Bose–Hubbard, Spinless/Spinful Holstein, Spin chains,
    Rabi–Hubbard, and arbitrary heterogeneous `OperatorSum` models.

    Parameters
    ----------
    op_or_mpo : Operator, OperatorSum, or quimb.tensor.MatrixProductOperator
        Either a compiled `quimb` MPO (when `sites is None`) or any operator
        supported by `build_mpo(op_or_mpo, sites, ...)`.
    sites : Sequence[LocalSite] or None, optional
        Local site descriptors; if provided, `op_or_mpo` is compiled with `build_mpo`.
    bond_dims : int, Sequence[int], or None, optional
        Explicit DMRG2 bond-dimension schedule across sweeps (defaults to ramp up
        to `max_bond`, or `[max_bond]` when warm-started with `p0`).
    max_bond : int, optional
        Target maximum MPS bond dimension when `bond_dims is None` (default `64`).
    cutoffs : float or Sequence[float], optional
        SVD truncation cutoff passed to `quimb.tensor.DMRG2` (default `1e-10`).
    mpo_cutoff : float, optional
        MPO SVD compression cutoff when compiling `op_or_mpo` (default `1e-12`).
    tol : float, optional
        Converged when the energy changes by less than this over two sweeps, one in each
        direction (default `1e-10`). Energies of consecutive sweeps are taken at opposite ends
        of the chain and differ by the truncation, so comparing them can fail forever.
    max_sweeps : int, optional
        Maximum number of sweeps, each in one direction (default `12`). At least three are
        needed to test convergence.
    min_sweeps : int, optional
        Minimum number of sweeps (default: one per entry of `bond_dims`).
    p0 : quimb.tensor.MatrixProductState or None, optional
        Optional initial trial MPS.
    penalty_terms : Sequence[tuple], optional
        Optional quadratic conservation penalties forwarded to `build_mpo`.
    site_order : Sequence[int] or None, optional
        Optional site permutation forwarded to `build_mpo`.
    threads : int or None, optional
        BLAS and OpenMP threads during the sweeps (default `1`). The many small contractions
        of a sweep make extra threads spin: an 80-site chain took 5.6 times longer with 8 threads
        than with one. Large bonds gain from a few threads: one sweep of a 100-site chain on
        8 cores took 10.3, 10.7 and 10.8 s with 1, 2 and 4 threads at bond dimension 32,
        272, 236 and 196 s at 128, and 1822, 1217 and 993 s at 256. Pass `threads=4` from bond
        dimension about 128. `None` leaves the thread pools as they are.

    Returns
    -------
    SolveResult
        The normalized MPS in `value`, the energy in `objective`, the number of sweeps in
        `steps`, and in `residual` the energy change over the last two sweeps (infinite
        before three sweeps), which `converged` compares with `tol`. `aux["max_bond"]` is the
        largest bond dimension of the MPS. Chains of one and two sites are diagonalized
        exactly, in zero sweeps.
    """
    qtn = _require_quimb()

    if sites is not None:
        H_mpo = build_mpo(
            op_or_mpo,
            sites,
            site_order=site_order,
            mpo_cutoff=mpo_cutoff,
            penalty_terms=penalty_terms,
        )
    else:
        H_mpo = op_or_mpo

    N = H_mpo.L
    if N == 1:
        H_mat = np.asarray(H_mpo.to_dense())
        H_mat = 0.5 * (H_mat + H_mat.conj().T)
        evals, evecs = np.linalg.eigh(H_mat)
        psi1 = qtn.MatrixProductState([evecs[:, 0]], shape="lrp")
        return SolveResult(psi1, 0.0, 0, True, float(np.real(evals[0])), {"max_bond": 1})
    if N == 2:
        dims = [int(H_mpo.phys_dim(i)) for i in range(2)]
        H_mat = np.asarray(H_mpo.to_dense())
        H_mat = 0.5 * (H_mat + H_mat.conj().T)
        evals, evecs = np.linalg.eigh(H_mat)
        psi2 = qtn.MatrixProductState.from_dense(
            evecs[:, 0], dims=dims, max_bond=int(max_bond), cutoff=1e-14
        )
        psi2.canonicalize(0, inplace=True)
        nrm = float(np.real(psi2.norm()))
        if nrm > 0.0:
            psi2[0].modify(data=psi2[0].data / nrm)
        return SolveResult(
            psi2, 0.0, 0, True, float(np.real(evals[0])), {"max_bond": int(psi2.max_bond())}
        )

    is_cplx = any(np.iscomplexobj(t.data) for t in H_mpo.tensors)
    H_T = transpose_mpo_phys(H_mpo)

    if bond_dims is not None:
        bond_dims_use = [int(bond_dims)] if isinstance(bond_dims, (int, np.integer)) else [
            int(b) for b in bond_dims
        ]
    elif p0 is not None:
        bond_dims_use = [int(max_bond)]
    else:
        mb = int(max_bond)
        bond_dims_use = list(dict.fromkeys([min(16, mb), min(32, mb), mb]))

    if p0 is not None:
        p0_use = p0.copy()
        if is_cplx:
            p0_use.astype_("complex128")
    else:
        dims = [int(H_mpo.phys_dim(i)) for i in range(N)]
        p0_use = random_mps(
            dims,
            bond_dim=min(8, bond_dims_use[0]),
            is_complex=is_cplx,
            seed=seed,
        )

    dmrg = qtn.DMRG2(
        H_T,
        bond_dims=bond_dims_use,
        cutoffs=cutoffs,
        p0=p0_use,
    )
    loc_tol = (
        float(local_eig_tol)
        if local_eig_tol is not None
        else min(max(float(tol) * 1e-1, 1e-10), 1e-7)
    )
    dmrg.opts["local_eig_tol"] = loc_tol
    dmrg.opts["local_eig_ncv"] = int(local_eig_ncv)
    dmrg.opts["default_sweep_sequence"] = "RL"

    def sweep(count):
        order = "LR" if len(dmrg.energies) % 2 else "RL"  # quimb restarts the order at every call
        dmrg.solve(tol=0.0, max_sweeps=count, sweep_sequence=order, verbosity=int(verbosity), suppress_warnings=True)

    def change():
        """Energy change over the last two sweeps, one in each direction."""
        return abs(dmrg.energies[-1] - dmrg.energies[-3]) if len(dmrg.energies) > 2 else math.inf

    def settled():
        return change() < float(tol)

    from threadpoolctl import threadpool_limits

    with threadpool_limits(limits=threads):
        sweep(min(max(int(min_sweeps), len(bond_dims_use)), int(max_sweeps)))
        while not settled() and len(dmrg.energies) < int(max_sweeps):
            sweep(1)

    psi = dmrg.state.copy()
    psi.canonicalize(0, inplace=True)
    nrm = float(np.real(psi.norm()))
    if nrm > 0.0:
        psi[0].modify(data=psi[0].data / nrm)

    return SolveResult(
        value=psi,
        residual=float(change()),
        steps=len(dmrg.energies),
        converged=bool(settled()),
        objective=float(np.real(dmrg.energy)),
        aux={"max_bond": int(psi.max_bond())},
    )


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
        applied during DMRG2 ground-state solves (`0.0` is always used in TDVP).
    max_number_var : float
        Upper bound asserted on $\mathrm{Var}(\hat N_\downarrow) + \mathrm{Var}(\hat N_\uparrow)$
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


@dataclass
class QuimbMPSBackend:
    r"""`quimb` MPS backend implementing gaussianx's `MatterBackend` protocol."""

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

    @staticmethod
    def _number_stats_from_moments(mom: MatterMoments) -> tuple[float, float, float, float]:
        n_dn_mean = float(np.real(np.trace(np.asarray(mom.one_rdm_dn))))
        n_up_mean = float(np.real(np.trace(np.asarray(mom.one_rdm_up))))
        var_dn = max(0.0, float(np.sum(np.asarray(mom.nn_dd))) - n_dn_mean**2)
        var_up = max(0.0, float(np.sum(np.asarray(mom.nn_uu))) - n_up_mean**2)
        return n_dn_mean, n_up_mean, var_dn, var_up

    def number_variance(self, state: Any) -> tuple[float, float]:
        r"""Return $(\mathrm{Var}(\hat N_\downarrow), \mathrm{Var}(\hat N_\uparrow))$ of an MPS."""
        _, _, var_dn, var_up = self._number_stats_from_moments(self.moments(state))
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
        is_cplx = self._is_hamiltonian_complex(H_eff)

        H_pen = build_effective_hubbard_mpo(
            H_eff,
            site_order=self._site_order,
            n_dn=self.n_dn,
            n_up=self.n_up,
            penalty=self.config.penalty,
            mpo_cutoff=self.config.mpo_cutoff,
        )

        if init_state is not None:
            p0 = init_state.copy()
            if is_cplx:
                p0.astype_("complex128")
        else:
            p0 = random_sector_mps(
                self.n_sites,
                self.n_dn,
                self.n_up,
                bond_dim=8,
                is_complex=is_cplx,
                seed=self.config.seed,
            )

        if self.config.bond_dims is not None:
            bond_dims = (
                [max(self.config.bond_dims)]
                if init_state is not None
                else list(self.config.bond_dims)
            )
        elif init_state is not None:
            bond_dims = [self.config.max_bond]
        else:
            mb = self.config.max_bond
            bond_dims = list(dict.fromkeys([min(32, mb), min(64, mb), mb]))

        eff_tol = self.config.dmrg_tol if tol is None else float(tol)
        eff_sweeps = self.config.max_sweeps if max_sweeps is None else int(max_sweeps)

        res = solve_dmrg2(
            H_pen,
            bond_dims=bond_dims,
            cutoffs=self.config.cutoff,
            tol=eff_tol,
            max_sweeps=eff_sweeps,
            p0=p0,
            local_eig_tol=self.config.local_eig_tol,
            local_eig_ncv=self.config.local_eig_ncv,
            verbosity=self.config.verbosity,
        )
        psi = res.value

        # Always compute <H_eff> without the penalty and assert particle-number conservation
        mom = self.moments(psi, H_eff=H_eff)
        n_dn_mean, n_up_mean, var_dn, var_up = self._number_stats_from_moments(mom)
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
            imag_time=False,
        )
        return next_mps, self.moments(next_mps, H_eff=H_eff)

    def step_imag_time(
        self,
        state: Any,
        H_eff: EffectiveHubbardHamiltonian,
        dtau: float,
    ) -> tuple[Any, MatterMoments]:
        r"""Advance MPS by renormalized $\exp(-\mathrm{d}\tau\,H_{\mathrm{eff}}^{\mathrm{el}})$ via unpenalized 2-site TDVP."""
        is_cplx = self._is_hamiltonian_complex(H_eff)
        cur = (
            random_sector_mps(
                self.n_sites,
                self.n_dn,
                self.n_up,
                bond_dim=8,
                is_complex=is_cplx,
                seed=self.config.seed,
            )
            if state is None
            else state
        )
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
            cur,
            H_mpo,
            dtau,
            max_bond=max_bond,
            cutoff=self.config.tdvp_cutoff,
            krylov_m=self.config.tdvp_krylov_m,
            imag_time=True,
        )
        return next_mps, self.moments(next_mps, H_eff=H_eff)

    def density_density_time_derivative(
        self,
        state: Any,
        H_eff: EffectiveHubbardHamiltonian,
    ) -> Array:
        r"""Return exact real `(N, N)` matrix $2\,\mathrm{Im}\,\langle\psi | n_i n_j | T_{\mathrm{eff}} \psi\rangle$."""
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

    def spin_correlations(self, state: Any) -> Array:
        r"""Compute exact vector spin–spin correlation matrix $\langle \mathbf{S}_i \cdot \mathbf{S}_j \rangle$."""
        return mps_spin_correlations(state, site_order=self._site_order)


__all__ = [
    "QuimbMPSBackend",
    "QuimbMPSConfig",
    "solve_dmrg2",
]
