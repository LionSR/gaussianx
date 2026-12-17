r"""Pure-JAX Tensor Network Reproduction of Jiang & Shi (`arXiv:2607.08176`) and Multi-Statistics Benchmarks.

Runs 100% in pure JAX (`gaussianx.tn.JaxMPSBackend`, `dmrg2`, `tdvp2_step`,
`ngsmps`) with ZERO `quimb` dependency, using `gaussianx.experiment` typed
`Config` / `Choice` / `Resources` / `cache_or_run` / `records` / `run_cli`.

Suites
------
1. `fig1` (`arXiv:2607.08176` Fig. 1(a, c)): 1D Generalized Hubbard–Holstein
   ($u = 8$, $\omega/t = 0.12$, nonlocal $g_{lj} = g_0/\sqrt{1+(l-j)^2}$,
   $r_g \in \{0, 1, 2, 4\}$) on $L = 8$ (`ExactMatterBackend` vs `JaxMPSBackend`)
   and $L = 16$ open chains at 25% doping ($N_e = 12$) and 12.5% doping ($N_e = 14$).
2. `fig3` (`arXiv:2607.08176` Fig. 3 / Appendix C): 2D half-filled Hubbard–Holstein
   ($\omega = 5t$, $u = 4$, $\lambda$ scan across AFM $u > 2\lambda$, intermediate
   metallic/pairing window $u \approx 2\lambda$, and CDW $u < 2\lambda$) on
   $2 \times 4$ (`JaxMPSBackend` vs `ExactMatterBackend`) and $2 \times 6$ ladders.
3. `multistat`: Pure-JAX 1D Bose–Hubbard ($L = 6$ vs exact `fock` ED; $L = 12$
   Mott–SF transition & `tdvp2_step` quench dynamics) and 1D spinless Holstein
   ($L = 4$ vs exact `fock` ED; $L = 12$ CDW crossover).

Run from the repository root::

    python benchmarks/ngsmps/reproduce_2607_08176.py
    python benchmarks/ngsmps/reproduce_2607_08176.py --suite fig1
    python benchmarks/ngsmps/reproduce_2607_08176.py --suite fig3
    python benchmarks/ngsmps/reproduce_2607_08176.py --suite multistat
"""

from __future__ import annotations

import csv
import math
import time
from pathlib import Path
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx import fock
from gaussianx.experiment import (
    Choice,
    Config,
    Resources,
    cache_or_run,
    records,
    run_cli,
)
from gaussianx.operator.bose_hubbard import BoseHubbard
from gaussianx.operator.coupled import DensityPhonon
from gaussianx.tn import (
    BosonSite,
    ElectronPhononSystem,
    JaxMPSBackend,
    JaxMPSConfig,
    MPS,
    build_mpo,
    dmrg2,
    dressed_pair_correlations,
    snake_order_2d,
    solve_ngsmps_ground,
    solve_spinless_holstein_ngsmps,
    tdvp2_step,
)
from gaussianx.vqs import ExactMatterBackend

BENCH_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Typed experiment configurations (gaussianx.experiment)
# ---------------------------------------------------------------------------


class ReproTask(Choice):
    """Tagged union base for pure-JAX TN / arXiv:2607.08176 reproduction tasks."""


class Nonlocal1DCheckL8(ReproTask):
    """L=8 1D Generalized Hubbard-Holstein (u=8, omega=0.12): JaxMPSBackend vs ExactMatterBackend."""

    L: int = 8
    n_dn: int = 3
    n_up: int = 3
    U: float = 8.0
    omega: float = 0.12
    lam: float = 0.15
    r_g: int = 2
    max_bond: int = 64

    @property
    def slug(self) -> str:
        return f"nl1d-L{self.L}-rg{self.r_g}-lam{self.lam:.2f}-chi{self.max_bond}"


class Nonlocal1DChainL16(ReproTask):
    """L=16 1D Generalized Hubbard-Holstein (u=8, omega=0.12) via pure-JAX JaxMPSBackend."""

    L: int = 16
    n_dn: int = 6
    n_up: int = 6
    U: float = 8.0
    omega: float = 0.12
    lam: float = 0.15
    r_g: int = 2
    max_bond: int = 48
    translation_invariant: bool = False

    @property
    def slug(self) -> str:
        tag = "star" if self.translation_invariant else "full"
        return f"nl1d-L{self.L}-ne{self.n_dn + self.n_up}-rg{self.r_g}-lam{self.lam:.2f}-{tag}-chi{self.max_bond}"


class Ladder2DScan(ReproTask):
    """2D half-filled Hubbard-Holstein (omega=5t, u=4) scan across u = 2*lambda."""

    Lx: int = 4
    Ly: int = 2
    U: float = 4.0
    omega: float = 5.0
    lam: float = 2.0
    max_bond: int = 64
    check_exact: bool = True

    @property
    def slug(self) -> str:
        return f"lad-{self.Lx}x{self.Ly}-lam{self.lam:.2f}-chi{self.max_bond}"


class BoseHubbardBench(ReproTask):
    """Pure-JAX 1D Bose-Hubbard ground state (L=6 vs fock ED; L=12 Mott-SF + TDVP quench)."""

    L: int = 6
    cutoff: int = 3
    U: float = 4.0
    mu_ratio: float = 0.5
    max_bond: int = 32
    check_exact: bool = True

    @property
    def slug(self) -> str:
        return f"bh-L{self.L}-U{self.U:.1f}-chi{self.max_bond}"


class BoseHubbardQuenchL12(ReproTask):
    """Pure-JAX L=12 Bose-Hubbard real-time quench (U_init -> U_final) via dmrg2 + tdvp2_step."""

    L: int = 12
    cutoff: int = 3
    U_init: float = 8.0
    U_final: float = 1.0
    mu_init: float = 4.0
    dt: float = 0.05
    n_steps: int = 10
    max_bond: int = 32

    @property
    def slug(self) -> str:
        return f"bh-quench-L{self.L}-U{self.U_init:.0f}to{self.U_final:.0f}-chi{self.max_bond}"


class SpinlessHolsteinBench(ReproTask):
    """Pure-JAX 1D Spinless Holstein NGSMPS (L=4 vs exact fock ED; L=12 CDW crossover)."""

    L: int = 4
    n_particles: int = 2
    omega: float = 1.5
    lam: float = 1.0
    max_bond: int = 24
    check_exact: bool = True

    @property
    def slug(self) -> str:
        return f"sl-holstein-L{self.L}-lam{self.lam:.2f}-chi{self.max_bond}"


class SuiteConfig(Config):
    """Top-level CLI configuration for the pure-JAX TN / arXiv:2607.08176 reproduction."""

    suite: Literal["all", "fig1", "fig3", "multistat"] = "all"
    root: str = str(BENCH_DIR / "runs")
    force: bool = False
    resources: Resources = Resources()


# ---------------------------------------------------------------------------
# Observable helpers
# ---------------------------------------------------------------------------


def _staggered_2d_sign(Lx: int, Ly: int) -> jnp.ndarray:
    signs = [(-1.0) ** (x + y) for x in range(Lx) for y in range(Ly)]
    return jnp.asarray(signs, dtype=jnp.float64)


def _bulk_nn_average(V: jnp.ndarray, L: int) -> float:
    """Average nearest-neighbor entry V[i, i+1] across central bulk bonds."""
    mid_bonds = [L // 2 - 2, L // 2 - 1, L // 2] if L >= 8 else [L // 2 - 1]
    vals = [float(V[i, i + 1]) for i in mid_bonds if 0 <= i < L - 1]
    return float(np.mean(vals))


# ---------------------------------------------------------------------------
# Task runners (100% pure JAX)
# ---------------------------------------------------------------------------


def _run_nonlocal_1d_l8(t: Nonlocal1DCheckL8) -> dict[str, Any]:
    t0 = time.perf_counter()
    with jax.enable_x64():
        g0 = math.sqrt(t.lam * t.omega)
        sys_nl = ElectronPhononSystem.chain_1d(t.L, t=1.0, U=t.U, omega=t.omega, g0=g0, r_g=t.r_g)
        W_init = 0.05 * jnp.linalg.solve(sys_nl.omega, sys_nl.g_eph)

        ed_be = ExactMatterBackend.from_sector(t.L, t.n_dn, t.n_up, lanczos_m=45)
        res_ed = solve_ngsmps_ground(
            sys_nl, ed_be, max_iter=30, tol=1e-9, squeezing="full", gauge="zero_far_field", init_W_x=W_init
        )

        jax_be = JaxMPSBackend(
            t.L,
            t.n_dn,
            t.n_up,
            config=JaxMPSConfig(
                max_bond=t.max_bond,
                bond_dims=(min(32, t.max_bond), t.max_bond),
                cutoff=1e-12,
                mpo_cutoff=1e-12,
                dmrg_tol=1e-9,
                max_sweeps=8,
                lanczos_m=20,
                lanczos_restarts=2,
                penalty=15.0,
                max_number_var=1e-5,
            ),
        )
        res_mps = solve_ngsmps_ground(
            sys_nl, jax_be, max_iter=30, tol=1e-9, squeezing="full", gauge="zero_far_field", init_W_x=W_init
        )
        vd, vu = jax_be.number_variance(res_mps.matter_state)

        return {
            "L": t.L,
            "n_e": t.n_dn + t.n_up,
            "r_g": t.r_g,
            "lam": t.lam,
            "E_per_site_ed": res_ed.energy / t.L,
            "E_per_site_mps": res_mps.energy / t.L,
            "dE_per_site": abs(res_mps.energy - res_ed.energy) / t.L,
            "V_inst_nn": _bulk_nn_average(res_mps.V_inst, t.L),
            "V_ret_nn": _bulk_nn_average(res_mps.V_ret, t.L),
            "V_nn_mps": _bulk_nn_average(res_mps.V_total, t.L),
            "V_nn_ed": _bulk_nn_average(res_ed.V_total, t.L),
            "t_renorm": res_mps.t_renorm_ratio,
            "num_var": vd + vu,
            "wall_s": time.perf_counter() - t0,
        }


def _run_nonlocal_1d_l16(t: Nonlocal1DChainL16) -> dict[str, Any]:
    t0 = time.perf_counter()
    with jax.enable_x64():
        g0 = math.sqrt(t.lam * t.omega)
        sys_nl = ElectronPhononSystem.chain_1d(t.L, t=1.0, U=t.U, omega=t.omega, g0=g0, r_g=t.r_g)
        W_init = 0.05 * jnp.linalg.solve(sys_nl.omega, sys_nl.g_eph)
        jax_be = JaxMPSBackend(
            t.L,
            t.n_dn,
            t.n_up,
            config=JaxMPSConfig(
                max_bond=t.max_bond,
                bond_dims=(16, min(32, t.max_bond), t.max_bond),
                cutoff=1e-10,
                mpo_cutoff=1e-12,
                dmrg_tol=1e-6,
                max_sweeps=5,
                lanczos_m=18,
                lanczos_restarts=1,
                penalty=15.0,
                max_number_var=5e-3,
            ),
        )
        res = solve_ngsmps_ground(
            sys_nl,
            jax_be,
            max_iter=12,
            tol=1e-5,
            squeezing="full",
            translation_invariant=t.translation_invariant,
            gauge="zero_far_field",
            init_W_x=W_init,
        )
        vd, vu = jax_be.number_variance(res.matter_state)
        dens_np = np.asarray(res.density, dtype=np.float64)
        bulk_dens = dens_np[2:-2]
        return {
            "L": t.L,
            "n_e": t.n_dn + t.n_up,
            "doping": 1.0 - (t.n_dn + t.n_up) / float(t.L),
            "r_g": t.r_g,
            "lam": t.lam,
            "E_per_site": res.energy / t.L,
            "V_inst_nn": _bulk_nn_average(res.V_inst, t.L),
            "V_ret_nn": _bulk_nn_average(res.V_ret, t.L),
            "V_nn": _bulk_nn_average(res.V_total, t.L),
            "t_renorm": res.t_renorm_ratio,
            "dens_std_bulk": float(np.std(bulk_dens)),
            "dens_max_min": float(np.max(dens_np) - np.min(dens_np)),
            "n_d": float(res.moments.double_occ),
            "num_var": vd + vu,
            "wall_s": time.perf_counter() - t0,
        }


def _run_ladder_2d(t: Ladder2DScan) -> dict[str, Any]:
    t0 = time.perf_counter()
    with jax.enable_x64():
        N = t.Lx * t.Ly
        n_half = N // 2
        g0 = math.sqrt(t.lam * t.omega)
        sys_2d = ElectronPhononSystem.ladder_2d(t.Lx, t.Ly, t=1.0, U=t.U, omega=t.omega, g0=g0, r_g=0)
        order = snake_order_2d(t.Lx, t.Ly)
        stagger = _staggered_2d_sign(t.Lx, t.Ly)

        jax_be = JaxMPSBackend(
            N,
            n_half,
            n_half,
            config=JaxMPSConfig(
                max_bond=t.max_bond,
                bond_dims=(min(32, t.max_bond), t.max_bond),
                cutoff=1e-10 if N > 8 else 1e-12,
                mpo_cutoff=1e-12,
                dmrg_tol=1e-5 if N > 8 else 1e-7,
                max_sweeps=5 if N > 8 else 6,
                lanczos_m=18 if N > 8 else 20,
                lanczos_restarts=1,
                penalty=20.0,
                max_number_var=5e-3 if N > 8 else 1e-4,
                site_order=order,
            ),
        )
        W_lf = jnp.linalg.solve(sys_2d.omega, sys_2d.g_eph)
        init_W = 0.85 * W_lf if t.omega >= 2.0 else 0.25 * W_lf
        res_mps = solve_ngsmps_ground(
            sys_2d,
            jax_be,
            max_iter=10 if N > 8 else 14,
            tol=1e-5 if N > 8 else 1e-7,
            squeezing="diagonal",
            gauge="zero_mode",
            init_W_x=init_W,
            multi_start=False,
        )
        vd, vu = jax_be.number_variance(res_mps.matter_state)
        S_rho_mps = float(stagger @ res_mps.density_density @ stagger) / N
        S_corr_mps = jax_be.spin_correlations(res_mps.matter_state)
        S_sig_mps = float(stagger @ S_corr_mps @ stagger) / N
        pairs_dr = dressed_pair_correlations(
            res_mps.weyl, res_mps.bosons, jax_be.pair_correlations(res_mps.matter_state)
        )
        P0_mps = float(jnp.real(jnp.sum(pairs_dr.P_s_ij))) / N

        out: dict[str, Any] = {
            "Lx": t.Lx,
            "Ly": t.Ly,
            "U": t.U,
            "omega": t.omega,
            "lam": t.lam,
            "u_minus_2lam": t.U - 2.0 * t.lam,
            "E_per_site_mps": res_mps.energy / N,
            "S_rho_pi": S_rho_mps,
            "S_sigma_pi": S_sig_mps,
            "P0_dressed": P0_mps,
            "n_d": float(res_mps.moments.double_occ),
            "t_renorm": res_mps.t_renorm_ratio,
            "num_var": vd + vu,
        }

        if t.check_exact and N <= 8:
            ed_be = ExactMatterBackend.from_sector(N, n_half, n_half, lanczos_m=45)
            res_ed = solve_ngsmps_ground(
                sys_2d,
                ed_be,
                max_iter=25,
                tol=1e-9,
                squeezing="diagonal",
                gauge="zero_mode",
                init_W_x=init_W,
                multi_start=False,
            )
            pairs_ed = dressed_pair_correlations(
                res_ed.weyl, res_ed.bosons, ed_be.pair_correlations(res_ed.matter_state)
            )
            out["E_per_site_ed"] = res_ed.energy / N
            out["dE_per_site"] = abs(res_mps.energy - res_ed.energy) / N
            out["S_rho_pi_ed"] = float(stagger @ res_ed.density_density @ stagger) / N
            out["S_sigma_pi_ed"] = 0.75 * float(stagger @ res_ed.moments.spin_spin @ stagger) / N
            out["P0_dressed_ed"] = float(jnp.real(jnp.sum(pairs_ed.P_s_ij))) / N

        out["wall_s"] = time.perf_counter() - t0
        return out


def _run_bose_hubbard(t: BoseHubbardBench) -> dict[str, Any]:
    t0 = time.perf_counter()
    with jax.enable_x64():
        mu = t.mu_ratio * t.U
        t_mat = -jnp.diag(jnp.ones(t.L - 1), 1) - jnp.diag(jnp.ones(t.L - 1), -1) - mu * jnp.eye(t.L)
        H_bh = BoseHubbard(t_mat, jnp.full((t.L,), t.U))
        sites = [BosonSite(cutoff=t.cutoff)] * t.L
        H_mpo = build_mpo(H_bh, sites, cutoff=1e-12)
        psi0 = MPS.random([t.cutoff + 1] * t.L, bond_dim=min(12, t.max_bond), seed=19)
        res = dmrg2(H_mpo, psi0, max_bond=t.max_bond, cutoff=1e-12, max_sweeps=10, tol=1e-10)

        n_op = sites[0].op("n")
        n2_op = sites[0].op("n2")
        n_avg = res.mps.expect_local(n_op).real
        n2_avg = res.mps.expect_local(n2_op).real
        var_n = float(jnp.mean(n2_avg - n_avg**2))
        s_vn = float(res.mps.entanglement_entropy(t.L // 2 - 1))

        out: dict[str, Any] = {
            "L": t.L,
            "U": t.U,
            "mu": mu,
            "E_per_site_dmrg": res.energy / t.L,
            "n_mean": float(jnp.mean(n_avg)),
            "var_n_mean": var_n,
            "S_vN_half": s_vn,
            "max_bond_used": res.mps.max_bond,
        }
        if t.check_exact and (t.cutoff + 1) ** t.L <= 4096:
            e_ed, _ = fock.ground_state(
                fock.compile_operator(H_bh, fock.BosonFock(t.L, cutoff=t.cutoff + 1), mode="matvec"),
                dense_threshold=0,
                tol=1e-11,
                m=45,
                max_restarts=4,
            )
            out["E_per_site_ed"] = float(e_ed) / t.L
            out["dE_total"] = abs(res.energy - float(e_ed))
        out["wall_s"] = time.perf_counter() - t0
        return out


def _run_bose_hubbard_quench(t: BoseHubbardQuenchL12) -> dict[str, Any]:
    t0 = time.perf_counter()
    with jax.enable_x64():
        t_init = -jnp.diag(jnp.ones(t.L - 1), 1) - jnp.diag(jnp.ones(t.L - 1), -1) - t.mu_init * jnp.eye(t.L)
        H_init = BoseHubbard(t_init, jnp.full((t.L,), t.U_init))
        t_fin = -jnp.diag(jnp.ones(t.L - 1), 1) - jnp.diag(jnp.ones(t.L - 1), -1)
        H_fin = BoseHubbard(t_fin, jnp.full((t.L,), t.U_final))
        sites = [BosonSite(cutoff=t.cutoff)] * t.L
        mpo_init = build_mpo(H_init, sites, cutoff=1e-12)
        mpo_fin = build_mpo(H_fin, sites, cutoff=1e-12)

        gs = dmrg2(
            mpo_init,
            MPS.random([t.cutoff + 1] * t.L, bond_dim=8, seed=29),
            max_bond=t.max_bond,
            cutoff=1e-12,
            max_sweeps=8,
            tol=1e-10,
        ).mps

        n_op, n2_op = sites[0].op("n"), sites[0].op("n2")
        E0 = float(mpo_fin.expect(gs))
        cur = gs
        times_l, E_l, var_l, sv_l = [0.0], [E0 / t.L], [], [float(cur.entanglement_entropy(t.L // 2 - 1))]
        n_avg = cur.expect_local(n_op).real
        var_l.append(float(jnp.mean(cur.expect_local(n2_op).real - n_avg**2)))

        for step_i in range(1, t.n_steps + 1):
            cur = tdvp2_step(cur, mpo_fin, t.dt, max_bond=t.max_bond, cutoff=1e-11, krylov_m=18, imag_time=False)
            times_l.append(step_i * t.dt)
            E_l.append(float(mpo_fin.expect(cur)) / t.L)
            n_avg = cur.expect_local(n_op).real
            var_l.append(float(jnp.mean(cur.expect_local(n2_op).real - n_avg**2)))
            sv_l.append(float(cur.entanglement_entropy(t.L // 2 - 1)))

        return {
            "L": t.L,
            "t_final": times_l[-1],
            "E0_per_site": E_l[0],
            "E_final_per_site": E_l[-1],
            "max_E_drift": float(np.max(np.abs(np.asarray(E_l) - E_l[0]))),
            "var_n_0": var_l[0],
            "var_n_mid": var_l[len(var_l) // 2],
            "var_n_final": var_l[-1],
            "S_vN_0": sv_l[0],
            "S_vN_mid": sv_l[len(sv_l) // 2],
            "S_vN_final": sv_l[-1],
            "S_vN_max": float(np.max(sv_l)),
            "wall_s": time.perf_counter() - t0,
        }


def _run_spinless_holstein(t: SpinlessHolsteinBench) -> dict[str, Any]:
    t0 = time.perf_counter()
    with jax.enable_x64():
        g0 = math.sqrt(t.lam * t.omega)
        sys_sl = ElectronPhononSystem.chain_1d(t.L, t=1.0, omega=t.omega, g0=g0, r_g=0, spinful=False)
        res = solve_spinless_holstein_ngsmps(
            sys_sl,
            t.n_particles,
            max_bond=t.max_bond,
            cutoff=1e-12,
            dmrg_tol=1e-10,
            max_iter=25,
            tol=1e-8,
            squeezing="full",
        )
        stagger = jnp.asarray([(-1.0) ** i for i in range(t.L)], dtype=jnp.float64)
        S_rho_pi = float(stagger @ res.density_density @ stagger) / t.L
        out: dict[str, Any] = {
            "L": t.L,
            "n_p": t.n_particles,
            "omega": t.omega,
            "lam": t.lam,
            "E_per_site_ngsmps": res.energy / t.L,
            "S_rho_pi": S_rho_pi,
            "t_renorm": res.t_renorm_ratio,
        }
        if t.check_exact and t.L <= 4:
            H_dp = DensityPhonon(
                sys_sl.t_bare, sys_sl.omega, sys_sl.omega, sys_sl.g_eph, constant=-0.5 * t.L * t.omega
            )
            prod_sp = fock.ProductSpace(
                (fock.FermionFock(t.L, n_particles=t.n_particles), fock.BosonFock(t.L, cutoff=5))
            )
            e_ed, _ = fock.ground_state(
                fock.compile_operator(H_dp, prod_sp, mode="matvec"),
                dense_threshold=0,
                tol=1e-10,
                m=45,
                max_restarts=4,
            )
            out["E_per_site_ed"] = float(e_ed) / t.L
            out["dE_per_site"] = (res.energy - float(e_ed)) / t.L
        out["wall_s"] = time.perf_counter() - t0
        return out


def _dispatch_task(task: ReproTask) -> dict[str, Any]:
    if isinstance(task, Nonlocal1DCheckL8):
        return _run_nonlocal_1d_l8(task)
    if isinstance(task, Nonlocal1DChainL16):
        return _run_nonlocal_1d_l16(task)
    if isinstance(task, Ladder2DScan):
        return _run_ladder_2d(task)
    if isinstance(task, BoseHubbardBench):
        return _run_bose_hubbard(task)
    if isinstance(task, BoseHubbardQuenchL12):
        return _run_bose_hubbard_quench(task)
    if isinstance(task, SpinlessHolsteinBench):
        return _run_spinless_holstein(task)
    raise TypeError(f"Unknown task {type(task).__name__}.")


# ---------------------------------------------------------------------------
# Suite builder & CSV export
# ---------------------------------------------------------------------------


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    scalar_keys = [k for k in rows[0].keys() if not isinstance(rows[0][k], (list, tuple, dict))]
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=scalar_keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in scalar_keys})


def build_suite(suite: str) -> list[ReproTask]:
    tasks: list[ReproTask] = []
    if suite in ("all", "fig1"):
        # 1a: Exact L=8 verification across r_g in {0, 1, 2, 4}
        for rg in (0, 1, 2, 4):
            tasks.append(Nonlocal1DCheckL8(L=8, n_dn=3, n_up=3, lam=0.15, r_g=rg, max_bond=64))
        # 1b: L=16 open chain, 25% doping (N_e=12) across r_g and lambda
        for rg in (0, 1, 2, 4):
            for lam in (0.05, 0.15, 0.25):
                tasks.append(Nonlocal1DChainL16(L=16, n_dn=6, n_up=6, lam=lam, r_g=rg, max_bond=48))
        # Soft-phonon phase-separation onset at stronger lambda (r_g=4) & 12.5% doping (N_e=14)
        for lam in (0.35, 0.45):
            tasks.append(Nonlocal1DChainL16(L=16, n_dn=6, n_up=6, lam=lam, r_g=4, max_bond=48))
        for rg in (0, 2, 4):
            tasks.append(Nonlocal1DChainL16(L=16, n_dn=7, n_up=7, lam=0.15, r_g=rg, max_bond=48))

    if suite in ("all", "fig3"):
        lams_2d = (0.5, 1.5, 1.9, 2.0, 2.1, 2.5, 3.0)
        for lam in lams_2d:
            tasks.append(Ladder2DScan(Lx=4, Ly=2, U=4.0, omega=5.0, lam=lam, max_bond=96, check_exact=True))
        for lam in lams_2d:
            tasks.append(Ladder2DScan(Lx=6, Ly=2, U=4.0, omega=5.0, lam=lam, max_bond=48, check_exact=False))

    if suite in ("all", "multistat"):
        for U_val in (1.0, 2.0, 3.5, 5.0, 8.0):
            tasks.append(BoseHubbardBench(L=6, cutoff=3, U=U_val, max_bond=32, check_exact=True))
        for U_val in (1.0, 2.0, 3.5, 5.0, 8.0):
            tasks.append(BoseHubbardBench(L=12, cutoff=3, U=U_val, max_bond=32, check_exact=False))
        tasks.append(BoseHubbardQuenchL12(L=12, cutoff=3, U_init=8.0, U_final=1.0, dt=0.05, n_steps=10, max_bond=32))
        for lam in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0):
            tasks.append(SpinlessHolsteinBench(L=4, n_particles=2, omega=1.5, lam=lam, max_bond=24, check_exact=True))
        for lam in (0.0, 0.25, 0.5, 1.0, 1.5, 2.0):
            tasks.append(SpinlessHolsteinBench(L=12, n_particles=6, omega=1.5, lam=lam, max_bond=32, check_exact=False))

    return tasks


def run_suite(cfg: SuiteConfig) -> None:
    root = Path(cfg.root)
    tasks = build_suite(cfg.suite)
    t_all = time.perf_counter()
    results_by_kind: dict[str, list[dict[str, Any]]] = {}

    for idx, task in enumerate(tasks, 1):
        kind = type(task).__name__
        run = cache_or_run(
            task,
            lambda _r, t=task: _dispatch_task(t),
            root=root,
            force=cfg.force,
        )
        res = dict(run.metrics)
        results_by_kind.setdefault(kind, []).append(res)
        print(f"[{idx:02d}/{len(tasks):02d}] {task.slug} done ({res.get('wall_s', 0.0):.2f}s)", flush=True)

    # Export clean CSV summaries
    csv_map = {
        "Nonlocal1DCheckL8": "repro_2607_fig1_L8_exact.csv",
        "Nonlocal1DChainL16": "repro_2607_fig1_L16.csv",
        "Ladder2DScan": "repro_2607_fig3_ladders.csv",
        "BoseHubbardBench": "repro_bose_hubbard.csv",
        "SpinlessHolsteinBench": "repro_spinless_holstein.csv",
    }
    for kind, fname in csv_map.items():
        if kind in results_by_kind:
            _write_csv(BENCH_DIR / fname, results_by_kind[kind])

    # Print formatted numerical summary tables
    if "Nonlocal1DCheckL8" in results_by_kind:
        print("\n=== Suite 1a: 1D Generalized HH L=8 (u=8, omega=0.12, N_e=6) — Exact vs JaxMPS ===")
        for r in results_by_kind["Nonlocal1DCheckL8"]:
            print(
                f"r_g={int(r['r_g'])} lam={r['lam']:.2f}: E/L(ED)={r['E_per_site_ed']:.8f} E/L(MPS)={r['E_per_site_mps']:.8f} "
                f"|dE|/L={r['dE_per_site']:.2e} V_inst={r['V_inst_nn']:+.4f} V_ret={r['V_ret_nn']:+.4f} "
                f"V_nn={r['V_nn_mps']:+.4f} (ED {r['V_nn_ed']:+.4f}) t~/t={r['t_renorm']:.4f}"
            )

    if "Nonlocal1DChainL16" in results_by_kind:
        print("\n=== Suite 1b: 1D Generalized HH L=16 (u=8, omega=0.12) — Pure-JAX JaxMPS ===")
        for r in results_by_kind["Nonlocal1DChainL16"]:
            print(
                f"N_e={int(r['n_e']):2d} r_g={int(r['r_g'])} lam={r['lam']:.2f}: E/L={r['E_per_site']:.6f} "
                f"V_inst={r['V_inst_nn']:+.4f} V_ret={r['V_ret_nn']:+.4f} V_nn={r['V_nn']:+.4f} "
                f"t~/t={r['t_renorm']:.4f} std(n)={r['dens_std_bulk']:.4f} dn_pp={r['dens_max_min']:.4f}"
            )

    if "Ladder2DScan" in results_by_kind:
        print("\n=== Suite 2: 2D Half-Filled HH Ladders (omega=5t, u=4) — u = 2*lambda scan ===")
        for r in results_by_kind["Ladder2DScan"]:
            ed_str = f" |dE|/N={r['dE_per_site']:.2e}" if "dE_per_site" in r else ""
            print(
                f"{int(r['Lx'])}x{int(r['Ly'])} lam={r['lam']:.2f} (u-2l={r['u_minus_2lam']:+.1f}): "
                f"E/N={r['E_per_site_mps']:.6f}{ed_str} S_rho={r['S_rho_pi']:.4f} "
                f"S_sig={r['S_sigma_pi']:.4f} P0={r['P0_dressed']:.4f} n_d={r['n_d']:.4f} t~/t={r['t_renorm']:.4f}"
            )

    if "BoseHubbardBench" in results_by_kind:
        print("\n=== Suite 3a: Pure-JAX 1D Bose-Hubbard (cutoff=3) ===")
        for r in results_by_kind["BoseHubbardBench"]:
            ed_str = f" |dE|={r['dE_total']:.2e}" if "dE_total" in r else ""
            print(
                f"L={int(r['L']):2d} U={r['U']:.1f}: E/L={r['E_per_site_dmrg']:.8f}{ed_str} "
                f"<n>={r['n_mean']:.4f} Var(n)={r['var_n_mean']:.4f} S_vN={r['S_vN_half']:.4f}"
            )

    if "BoseHubbardQuenchL12" in results_by_kind:
        r = results_by_kind["BoseHubbardQuenchL12"][0]
        print("\n=== Suite 3a-quench: Pure-JAX L=12 Bose-Hubbard Quench (U=8 -> 1, tdvp2_step) ===")
        print(
            f"t_final={r['t_final']:.2f}: E0/L={r['E0_per_site']:.6f} E_fin/L={r['E_final_per_site']:.6f} "
            f"max|dE/L|={r['max_E_drift']:.2e} Var(n): {r['var_n_0']:.4f}->{r['var_n_final']:.4f} "
            f"S_vN: {r['S_vN_0']:.4f}->{r['S_vN_final']:.4f} (max {r['S_vN_max']:.4f})"
        )

    if "SpinlessHolsteinBench" in results_by_kind:
        print("\n=== Suite 3b: Pure-JAX 1D Spinless Holstein NGSMPS (omega=1.5) ===")
        for r in results_by_kind["SpinlessHolsteinBench"]:
            ed_str = f" E_ED/L={r['E_per_site_ed']:.6f} dE/L={r['dE_per_site']:+.4f}" if "E_per_site_ed" in r else ""
            print(
                f"L={int(r['L']):2d} lam={r['lam']:.2f}: E/L={r['E_per_site_ngsmps']:.6f}{ed_str} "
                f"S_rho(pi)={r['S_rho_pi']:.4f} t~/t={r['t_renorm']:.4f}"
            )

    print(f"\nCompleted suite={cfg.suite!r} ({len(tasks)} tasks) in {time.perf_counter() - t_all:.1f}s.", flush=True)


if __name__ == "__main__":
    run_cli(SuiteConfig, run_suite)
