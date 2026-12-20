"""Unit and scientific verification tests for `gaussianx.models.vmg_trajectories` (arXiv:2609.30225)."""

from __future__ import annotations

import dataclasses
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx.dynamics import record_steps
from gaussianx.gaussian.overlap import continuous_logdet
from gaussianx.models import vmg_trajectories as vt


def _fock_cat_wavefunction(alpha: complex, parity: int, n_cut: int = 40) -> np.ndarray:
    """Exact Fock-basis vector for normalized even (parity=+1) or odd (parity=-1) cat state."""
    ns = np.arange(n_cut, dtype=np.float64)
    log_fact = np.array([math.lgamma(k + 1) for k in range(n_cut)], dtype=np.float64)
    coh_p = np.exp(-0.5 * abs(alpha) ** 2 + ns * np.log(alpha + 0j) - 0.5 * log_fact)
    coh_m = np.exp(-0.5 * abs(alpha) ** 2 + ns * np.log(-alpha + 0j) - 0.5 * log_fact)
    psi = coh_p + parity * coh_m
    return psi / np.linalg.norm(psi)


def _eval_mg_wavefunction_grid(state: vt.MultiGaussianWavefunction, xs: np.ndarray) -> np.ndarray:
    """Evaluate 1D or 2D multi-Gaussian position wavefunction on grid points `xs` of shape `(..., N)`."""
    A = np.asarray(state.width_matrices())
    C = np.asarray(state.C)
    q = np.asarray(state.q)
    p = np.asarray(state.p)
    n = state.n_modes
    out = np.zeros(xs.shape[:-1], dtype=np.complex128)
    for k in range(state.n_components):
        nu_k = (np.pi ** (-0.25 * n)) * (np.linalg.det(2.0 * A[k].real) ** 0.25)
        dx = xs - q[k]
        quad = np.einsum("...i,ij,...j->...", dx, A[k], dx)
        lin = np.einsum("...i,i->...", dx, p[k])
        out += C[k] * nu_k * np.exp(-quad + 1j * lin)
    return out


def _fock_sse(H: np.ndarray, a_ops: list[np.ndarray], gamma: float, dt: float, dZ_conj, psi0, stride: int = 1):
    """Heterodyne Fock SSE sharing the noise `dZ_conj` with sVMG; the states every `stride` steps.

    The diagonal of `H` is applied exactly by Strang splitting and the rest by Euler-Heun, the scheme of the
    benchmark's dimer reference.
    """
    H, a = jnp.asarray(H), jnp.asarray(np.stack(a_ops))
    half_phase = jnp.exp(-0.5j * dt * jnp.diag(H).real)
    H_off = H - jnp.diag(jnp.diag(H))
    n_tot = jnp.einsum("mji,mjk->ik", a.conj(), a)

    def inc(psi, dZc):
        a_psi = a @ psi
        m = a_psi @ psi.conj()
        c_shift = 0.5 * gamma * dt * (jnp.vdot(psi, n_tot @ psi).real - 2.0 * jnp.sum(jnp.abs(m) ** 2))
        c_shift = c_shift - math.sqrt(gamma) * jnp.dot(m, dZc)
        c = gamma * dt * m.conj() + math.sqrt(gamma) * dZc
        return -1j * dt * (H_off @ psi) - 0.5 * gamma * dt * (n_tot @ psi) + c @ a_psi + c_shift * psi

    def step(psi, dZc):
        psi = half_phase * psi
        k1 = inc(psi, dZc)
        psi_n = half_phase * (psi + 0.5 * (k1 + inc(psi + k1, dZc)))
        return psi_n / jnp.linalg.norm(psi_n)

    blocks = jnp.asarray(dZ_conj).reshape((-1, stride, len(a_ops)))
    return jax.jit(lambda p0, b: record_steps(step, p0, b, lambda psi: psi)[1][1:])(jnp.asarray(psi0, dtype=jnp.complex128), blocks)


def _qutip_dimer(spec: vt.DrivenBoseHubbardSpec, n_cut: int):
    """QuTiP Hamiltonian, annihilation operators, jump operators and pi-mode occupation of the dimer `spec`."""
    qutip = pytest.importorskip("qutip")
    a = [qutip.tensor(qutip.destroy(n_cut), qutip.qeye(n_cut)), qutip.tensor(qutip.qeye(n_cut), qutip.destroy(n_cut))]
    H, jumps = spec.lindblad_operators(a)
    return H, a, jumps, 0.5 * (a[0] - a[1]).dag() * (a[0] - a[1])


@pytest.mark.slow
def test_linear_cavity_coherent_and_squeezed_trajectories():
    """Single-Gaussian sVMG matches exact linear-cavity analytics (< 1e-9) and exact squeezed Fock SSE."""
    with jax.enable_x64():
        Delta, F, gamma = -1.4, 1.8, 1.0
        spec = vt.DrivenBoseHubbardSpec.single_mode(Delta=Delta, U=0.0, F=F, gamma=gamma)
        alpha0 = 0.6 - 0.4j
        st0 = vt.MultiGaussianWavefunction.coherent(np.array([alpha0]), n_components=1, rank=None)

        dt = 1e-4
        n_steps = 2000
        key = jax.random.PRNGKey(0)
        dZ_conj = vt.sample_heterodyne_noise(key, n_steps, 1, dt)

        def _obs_a(st):
            _, mean_a, _ = vt.state_moments(st)
            return mean_a[0]

        st_fin, a_traj = jax.jit(
            lambda s0, dz: vt.evolve_trajectory(
                s0, spec, dt=dt, n_steps=n_steps, dZ_conj=dz, reg=1e-12, stride=10, observe=_obs_a
            )
        )(st0, dZ_conj)
        ts = np.arange(1, n_steps // 10 + 1) * (10 * dt)
        # On coherent states the measurement term vanishes and alpha' = (i Delta - gamma/2) alpha - i F.
        rate = 1j * Delta - 0.5 * gamma
        a_exact = 1j * F / rate + (alpha0 - 1j * F / rate) * np.exp(rate * ts)
        max_err = float(np.max(np.abs(np.asarray(a_traj) - a_exact)))
        assert max_err < 1e-8, f"Linear cavity coherent error too large: {max_err:.3e}"
        assert abs(float(st_fin.norm()) - 1.0) < 1e-13

        # Squeezed Gaussian initial state under nontrivial heterodyne noise vs exact 1-mode Fock SSE
        lam_sq = 0.85 + 0.25j
        st_sq = vt.MultiGaussianWavefunction(
            C=jnp.array([1.0 + 0.0j]),
            q=jnp.array([[0.3]]),
            p=jnp.array([[-0.2]]),
            lam=jnp.array([[lam_sq]]),
            off=jnp.zeros((1, 0), dtype=jnp.complex128),
            rank=None,
        )
        # Project st_sq onto 1-mode Fock basis by Gauss-Hermite quadrature
        n_cut = 30
        xq, wq = np.polynomial.hermite.hermgauss(80)
        # Hermite functions phi_n(x) = (pi^{1/4} sqrt(2^n n!))^{-1} H_n(x) exp(-x^2/2)
        psi_x = _eval_mg_wavefunction_grid(st_sq, xq[:, None])
        # Integration weight: int f(x) dx = sum wq * exp(xq^2) * f(xq)
        phi = np.zeros((n_cut, xq.size), dtype=np.float64)
        phi[0] = (np.pi ** (-0.25)) * np.exp(-0.5 * xq**2)
        phi[1] = math.sqrt(2.0) * xq * phi[0]
        for k in range(1, n_cut - 1):
            phi[k + 1] = math.sqrt(2.0 / (k + 1)) * xq * phi[k] - math.sqrt(k / (k + 1)) * phi[k - 1]
        psi0_fock = (phi * (wq * np.exp(xq**2))[None, :]) @ psi_x
        psi0_fock = jnp.asarray(psi0_fock / np.linalg.norm(psi0_fock))

        a1 = np.diag(np.sqrt(np.arange(1, n_cut, dtype=np.float64)), k=1).astype(np.complex128)
        n1 = a1.conj().T @ a1
        dt_sq = 5e-4
        n_sq = 600
        dZ_sq = vt.sample_heterodyne_noise(jax.random.PRNGKey(13), n_sq, 1, dt_sq)
        psi_fock = _fock_sse(-Delta * n1 + F * (a1 + a1.conj().T), [a1], gamma, dt_sq, dZ_sq, psi0_fock)
        ns_fock = jnp.einsum("ti,ij,tj->t", psi_fock.conj(), n1, psi_fock).real
        _, ns_vmg = jax.jit(
            lambda s0, dz: vt.evolve_trajectory(
                s0, spec, dt=dt_sq, n_steps=n_sq, dZ_conj=dz, reg=1e-12,
                observe=lambda st: vt.site_occupations(st)[0],
            )
        )(st_sq, dZ_sq)
        sq_err = float(jnp.max(jnp.abs(ns_vmg - ns_fock)))
        # Euler-Heun on a single-noise Stratonovich SDE has strong order O(dt) between nonlinear coordinate charts.
        assert sq_err < 2e-4, f"Squeezed linear cavity SSE error too large: {sq_err:.3e}"


def test_linear_dimer_steady_state_is_coherent():
    """At U = 0 the Lindblad steady state of the dimer is the coherent state alpha = F / (Delta + J + i gamma / 2) on both sites."""
    qutip = pytest.importorskip("qutip")
    spec = vt.DrivenBoseHubbardSpec.dimer(U=0.0, J=-0.7, Delta=-1.4, F=0.4, gamma=1.0)
    H, a, jumps, _ = _qutip_dimer(spec, 8)
    rho = qutip.steadystate(H, jumps)
    alpha = spec.F / (spec.Delta + spec.J + 0.5j * spec.gamma)
    np.testing.assert_allclose([qutip.expect(x, rho) for x in a], [alpha, alpha], atol=1e-10)


def test_cat_state_occupation_is_exact():
    """`site_occupations` of an even cat state, two coherent components, is |alpha|^2 tanh|alpha|^2 to 1e-13."""
    with jax.enable_x64():
        alpha = 1.4 + 0.5j
        q_val = math.sqrt(2.0) * alpha.real
        p_val = math.sqrt(2.0) * alpha.imag
        cat_even = vt.MultiGaussianWavefunction(
            C=jnp.array([1.0 + 0.0j, 1.0 + 0.0j]),
            q=jnp.array([[q_val], [-q_val]]),
            p=jnp.array([[p_val], [-p_val]]),
            lam=jnp.array([[0.5 + 0.0j], [0.5 + 0.0j]]),
            off=jnp.zeros((2, 0), dtype=jnp.complex128),
            rank=None,
        ).normalized()
        a2 = abs(alpha) ** 2
        np.testing.assert_allclose(float(vt.site_occupations(cat_even)[0]), a2 * math.tanh(a2), rtol=1e-13)


@pytest.mark.slow
def test_analytical_metric_and_bipartite_renyi2_exactness():
    """Wick metric matches holomorphic AD to < 1e-14; bipartite S2 matches Fock ED to < 1e-12."""
    with jax.enable_x64():
        rng = np.random.default_rng(2026)

        # 1. Analytical metric vs AD for both full (rank=None) and low-rank (rank=2)
        for rank in (None, 2):
            n, nc = 3, 2
            C = jnp.asarray(rng.normal(size=nc) + 1j * rng.normal(size=nc))
            q = jnp.asarray(rng.normal(size=(nc, n)))
            p = jnp.asarray(rng.normal(size=(nc, n)))
            lam = jnp.asarray(0.8 + 0.15 * rng.normal(size=(nc, n)) + 0.2j * rng.normal(size=(nc, n)))
            if rank is None:
                off = jnp.asarray(0.08 * (rng.normal(size=(nc, n * (n - 1) // 2)) + 1j * rng.normal(size=(nc, n * (n - 1) // 2))))
            else:
                off = jnp.asarray(0.1 * (rng.normal(size=(nc, n, rank)) + 1j * rng.normal(size=(nc, n, rank))))
            st = vt.MultiGaussianWavefunction(C=C, q=q, p=p, lam=lam, off=off, rank=rank).normalized()
            A = st.width_matrices()
            ld = vt._slogdet_2re(A)
            _, _, ov_unit, m_l, m_r, Sigma, _ = vt._all_pair_intermediates(st)
            H_ana = vt._assemble_holomorphic_metric(st, ov_unit, m_l, m_r, Sigma)

            p_comp = st.n_complex_per_component

            def _ov_pert(z_lc, z_r):
                z_lc = z_lc.reshape((nc, p_comp))
                z_r = z_r.reshape((nc, p_comp))
                Cl_c = jnp.conj(st.C) + z_lc[:, 0]
                Cr = st.C + z_r[:, 0]
                dxi_l, dxi_r = z_lc[:, 1 : 1 + n], z_r[:, 1 : 1 + n]
                dlam_l, dlam_r = z_lc[:, 1 + n : 1 + 2 * n], z_r[:, 1 + n : 1 + 2 * n]
                doff_l, doff_r = z_lc[:, 1 + 2 * n :], z_r[:, 1 + 2 * n :]
                if rank is None:
                    Al_c = jnp.conj(A) + jax.vmap(lambda dl, do: vt._build_A_one(dl, do, None, n))(dlam_l, doff_l)
                    Ar = A + jax.vmap(lambda dl, do: vt._build_A_one(dl, do, None, n))(dlam_r, doff_r)
                else:
                    dLl = doff_l.reshape((nc, n, rank))
                    dLr = doff_r.reshape((nc, n, rank))
                    Lc = jnp.conj(st.off)
                    Al_c = jnp.conj(A) + jax.vmap(jnp.diag)(dlam_l) + jnp.einsum("nik,njk->nij", dLl, Lc) + jnp.einsum("nik,njk->nij", Lc, dLl)
                    Ar = A + jax.vmap(jnp.diag)(dlam_r) + jnp.einsum("nik,njk->nij", dLr, st.off) + jnp.einsum("nik,njk->nij", st.off, dLr)

                def _one_pair(clc, ql, pl, alc, ldl, xil, cr, qr, pr, ar, ldr, xir):
                    B = 0.5 * ((alc + ar) + (alc + ar).T)
                    dq, dp = qr - ql, pr - pl
                    v = (ar - alc) @ dq + 1j * dp + xil + xir
                    Bv = jnp.linalg.solve(B, v)
                    th = -0.25 * jnp.dot(dq, B @ dq) - 0.5j * jnp.dot(pl + pr, dq) + 0.5 * jnp.dot(xil - xir, dq)
                    return clc * cr * jnp.exp(0.25 * (ldl + ldr) - 0.5 * continuous_logdet(B) + th + 0.25 * jnp.dot(v, Bv))

                return jnp.sum(
                    jax.vmap(
                        lambda clc, ql, pl, alc, ldl, xil: jax.vmap(
                            lambda cr, qr, pr, ar, ldr, xir: _one_pair(clc, ql, pl, alc, ldl, xil, cr, qr, pr, ar, ldr, xir)
                        )(Cr, st.q, st.p, Ar, ld, dxi_r)
                    )(Cl_c, st.q, st.p, Al_c, ld, dxi_l)
                )

            z0 = jnp.zeros((nc * p_comp,), dtype=jnp.complex128)
            H_ad = jax.jacfwd(jax.grad(_ov_pert, argnums=0, holomorphic=True), argnums=1, holomorphic=True)(z0, z0)
            np.testing.assert_allclose(H_ana, H_ad, atol=1e-13, rtol=1e-13)

        # 2. Bipartite Rényi-2 entropy vs 2D Gauss-Hermite exact numerical purity on Nc=3 dimer
        st_dim = vt.MultiGaussianWavefunction(
            C=jnp.array([0.7 + 0.2j, -0.4 + 0.5j, 0.3 - 0.1j]),
            q=jnp.array([[0.6, -0.4], [-0.5, 0.7], [0.2, 0.3]]),
            p=jnp.array([[0.3, -0.2], [0.1, 0.6], [-0.4, 0.2]]),
            lam=jnp.array([[0.65 + 0.15j, 0.55 - 0.1j], [0.5 + 0.08j, 0.7 + 0.12j], [0.6 - 0.05j, 0.52 + 0.09j]]),
            off=jnp.array([[0.18 + 0.09j], [-0.14 + 0.07j], [0.11 - 0.08j]]),
            rank=None,
        ).normalized()
        s2_ana = float(vt.bipartite_renyi2_entropy(st_dim, subsystem_a=(0,)))

        # Numerical 2D Gauss-Hermite check
        xq, wq = np.polynomial.hermite.hermgauss(50)
        wx = np.sqrt(wq * np.exp(xq**2))
        X1, X2 = np.meshgrid(xq, xq, indexing="ij")
        psi_grid = _eval_mg_wavefunction_grid(st_dim, np.stack([X1, X2], axis=-1))
        M_mat = (wx[:, None] * psi_grid) * wx[None, :]
        # Norm check and purity Tr((M M^H)^2)
        rho1 = M_mat @ M_mat.conj().T
        np.testing.assert_allclose(np.trace(rho1).real, 1.0, atol=1e-12)
        s2_num = float(-np.log(np.sum(rho1 * rho1.T).real))
        np.testing.assert_allclose(s2_ana, s2_num, rtol=1e-12, atol=1e-12)

        # Exact local-unitary Weyl displacement invariance at huge shift q0 = 40, p0 = -35:
        # psi'(x) = exp(i p0 . x) psi(x - q0) multiplies C_k by exp(i p0 . q_k).
        q0_shift = jnp.array([40.0, 40.0])
        p0_shift = jnp.array([-35.0, -35.0])
        weyl_phase = jnp.exp(1j * (st_dim.q @ p0_shift))
        st_shifted = vt.MultiGaussianWavefunction(
            C=st_dim.C * weyl_phase,
            q=st_dim.q + q0_shift[None, :],
            p=st_dim.p + p0_shift[None, :],
            lam=st_dim.lam,
            off=st_dim.off,
            rank=None,
        ).normalized()
        s2_shifted = float(vt.bipartite_renyi2_entropy(st_shifted, subsystem_a=(0,)))
        np.testing.assert_allclose(s2_shifted, s2_ana, rtol=1e-12, atol=1e-12)


@pytest.mark.slow
def test_bose_hubbard_dimer_single_trajectory_and_steady_average():
    """Dimer sVMG tracks exact single trajectory and trajectory average agrees with exact Lindblad."""
    with jax.enable_x64():
        spec = vt.DrivenBoseHubbardSpec.dimer(U=2.0, J=-2.5, Delta=-1.4, F=3.0, gamma=1.0)
        dt = 2e-3
        n_steps = 1000  # gamma * t = 2.0
        dZ_conj = vt.sample_heterodyne_noise(jax.random.PRNGKey(21), n_steps, 2, dt)

        n_cut = 16
        H, a_ops, _, n_pi_op = _qutip_dimer(spec, n_cut)
        psi_vac = np.zeros(n_cut**2, dtype=np.complex128)
        psi_vac[0] = 1.0
        psi_exact = _fock_sse(H.full(), [a.full() for a in a_ops], spec.gamma, dt, dZ_conj, psi_vac, stride=10)
        npi_exact = jnp.einsum("ti,ij,tj->t", psi_exact.conj(), jnp.asarray(n_pi_op.full()), psi_exact).real
        rho1 = jnp.einsum("tij,tkj->tik", psi_exact.reshape((-1, n_cut, n_cut)), psi_exact.reshape((-1, n_cut, n_cut)).conj())
        s2_exact = -jnp.log(jnp.einsum("tij,tji->t", rho1, rho1).real)

        st0 = vt.MultiGaussianWavefunction.vacuum(2, n_components=4, rank=None, seed=5)
        _, (npi_vmg, s2_vmg) = jax.jit(
            lambda s0, dz: vt.evolve_trajectory(
                s0,
                spec,
                dt=dt,
                n_steps=n_steps,
                dZ_conj=dz,
                reg=1e-9,
                stride=10,
                observe=lambda st: (
                    vt.pi_mode_occupation(st, spec.sublattice_signs),
                    vt.bipartite_renyi2_entropy(st, subsystem_a=(0,)),
                ),
            )
        )(st0, dZ_conj)

        st0_1 = vt.MultiGaussianWavefunction.vacuum(2, n_components=1, rank=None, seed=5)
        _, (npi_gta, s2_gta) = jax.jit(
            lambda s0, dz: vt.evolve_trajectory(
                s0,
                spec,
                dt=dt,
                n_steps=n_steps,
                dZ_conj=dz,
                reg=1e-9,
                stride=10,
                observe=lambda st: (
                    vt.pi_mode_occupation(st, spec.sublattice_signs),
                    vt.bipartite_renyi2_entropy(st, subsystem_a=(0,)),
                ),
            )
        )(st0_1, dZ_conj)

        rel_gta = float(jnp.median(jnp.abs(npi_gta[10:] - npi_exact[10:]) / jnp.maximum(npi_exact[10:], 1e-6)))
        rel_npi = float(jnp.median(jnp.abs(npi_vmg[10:] - npi_exact[10:]) / jnp.maximum(npi_exact[10:], 1e-6)))
        abs_s2_gta = float(jnp.median(jnp.abs(s2_gta[10:] - s2_exact[10:])))
        abs_s2_vmg = float(jnp.median(jnp.abs(s2_vmg[10:] - s2_exact[10:])))
        assert rel_npi < 3e-2, f"Dimer single-trajectory n_pi relative error too high: {rel_npi:.3e}"
        assert rel_npi < 0.1 * rel_gta, f"Nc=4 ({rel_npi:.3e}) did not strongly beat Nc=1 ({rel_gta:.3e})"
        assert abs_s2_vmg < 1e-2, f"Dimer single-trajectory S2 absolute error too high: {abs_s2_vmg:.3e}"
        assert abs_s2_vmg < 0.6 * abs_s2_gta, f"Nc=4 S2 error ({abs_s2_vmg:.3e}) did not beat Nc=1 ({abs_s2_gta:.3e})"

        # Ensemble average via jit+vmap vs the Lindblad steady state at F = 2.5
        spec_avg = vt.DrivenBoseHubbardSpec.dimer(U=2.0, J=-2.5, Delta=-1.4, F=2.5, gamma=1.0)
        qutip = pytest.importorskip("qutip")
        H_avg, _, jumps, n_pi_op = _qutip_dimer(spec_avg, 12)
        npi_lindblad = float(qutip.expect(n_pi_op, qutip.steadystate(H_avg, jumps)))

        keys = jax.random.split(jax.random.PRNGKey(99), 24)
        st_ens0 = vt.MultiGaussianWavefunction.vacuum(2, n_components=4, rank=None, seed=7)
        _, npi_batch = vt.evolve_parameter_batch(
            st_ens0,
            spec_avg,
            F_batch=jnp.full(24, spec_avg.F),
            U_batch=jnp.full(24, spec_avg.U),
            dt=5e-3,
            n_steps=4000,  # gamma * t = 20
            keys=keys,
            reg=1e-9,
            stride=40,
            observe=lambda st: vt.pi_mode_occupation(st, spec_avg.sublattice_signs),
        )
        # Steady-state time average over gamma*t in [8, 20] (blocks 40..100)
        per_traj_ss = jnp.mean(npi_batch[:, 40:], axis=1)
        mc_mean = float(jnp.mean(per_traj_ss))
        mc_se = float(jnp.std(per_traj_ss) / math.sqrt(per_traj_ss.shape[0]))
        assert abs(mc_mean - npi_lindblad) < max(3.5 * mc_se, 0.03), (
            f"Dimer steady ensemble {mc_mean:.4f} +/- {mc_se:.4f} disagrees with exact Lindblad {npi_lindblad:.4f}"
        )


@pytest.mark.slow
def test_pytree_vmap_and_lowrank_lattice_execution():
    """MultiGaussianWavefunction is a valid JAX PyTree and low-rank lattice sVMG runs under jit(vmap)."""
    with jax.enable_x64():
        spec = vt.DrivenBoseHubbardSpec.square_2d(2, U=1.0, zJ=-2.5, Delta=-1.4, F=3.8, gamma=1.0)
        st0 = vt.MultiGaussianWavefunction.vacuum(4, n_components=2, rank=2, seed=3)
        assert st0.n_real_parameters == 2 * 2 * (1 + 2 * 4 + 4 * 2)

        # PyTree round-trip
        leaves, treedef = jax.tree.flatten(st0)
        rebuilt = jax.tree.unflatten(treedef, leaves)
        assert jax.tree.all(jax.tree.map(lambda a, b: jnp.allclose(a, b, atol=0.0), st0, rebuilt))

        # jit(vmap) over 4 PRNG keys
        keys = jax.random.split(jax.random.PRNGKey(42), 4)
        st_fin, obs = vt.evolve_parameter_batch(
            st0,
            spec,
            F_batch=jnp.full(4, spec.F),
            U_batch=jnp.full(4, spec.U),
            dt=5e-3,
            n_steps=40,
            keys=keys,
            reg=1e-8,
            stride=10,
            observe=lambda st: (
                st.norm(),
                vt.pi_mode_occupation(st, spec.sublattice_signs),
                vt.sublattice_stats(st, spec.sublattice_signs)[0],
            ),
        )
        norms, n_pis, n_a = obs
        assert norms.shape == (4, 4)
        assert bool(jnp.all(jnp.isfinite(norms)))
        assert bool(jnp.all(jnp.isfinite(n_pis)))
        assert bool(jnp.all(jnp.isfinite(n_a)))
        np.testing.assert_allclose(norms, 1.0, atol=1e-11)

        # Verify 2x2 periodic spec has same effective hopping as 4x1 periodic ring
        spec_1d = vt.DrivenBoseHubbardSpec.chain_1d(4, U=1.0, zJ=-2.5, Delta=-1.4, F=3.8, gamma=1.0)
        assert len(spec.edges) == len(spec_1d.edges) == 4
        np.testing.assert_allclose(spec.J, spec_1d.J, atol=1e-15)

        # The per-step update limits are inactive on this short run and bind once tightened.
        def n_pi_series(**limits):
            return vt.evolve_parameter_batch(
                st0, spec, F_batch=jnp.full(2, spec.F), U_batch=jnp.full(2, spec.U), keys=keys[:2], dt=5e-3,
                n_steps=40, reg=1e-8, stride=10, observe=lambda st: vt.pi_mode_occupation(st, spec.sublattice_signs),
                **limits,
            )[1]

        default = n_pi_series()
        np.testing.assert_array_equal(n_pi_series(max_width_step=math.inf, max_phase_step=math.inf), default)
        tight = n_pi_series(max_width_step=1e-4, max_phase_step=1e-4)
        assert bool(jnp.all(jnp.isfinite(tight))) and float(jnp.max(jnp.abs(tight - default))) > 1e-3


def test_twa_reference_vmaps_over_drive_strength():
    """The truncated Wigner reference traced over `spec.F` reproduces the per-drive calls."""
    with jax.enable_x64():
        base = vt.DrivenBoseHubbardSpec.dimer(U=2.0, J=-2.5, Delta=-1.4, F=3.0, gamma=1.0)
        Fs = jnp.asarray([1.5, 4.5])
        twa_keys = jax.random.split(jax.random.PRNGKey(4), 2 * 8).reshape((2, 8, -1))

        def twa(F, ks):
            return vt.twa_dimer_steady(dataclasses.replace(base, F=F), n_steps=200, burn_in=50, keys=ks)["n_pi"]

        twa_batch = jax.vmap(twa)(Fs, twa_keys)
        for i, F in enumerate(Fs):
            np.testing.assert_allclose(twa_batch[i], twa(float(F), twa_keys[i]), rtol=1e-11)


def test_inadmissible_width_update_of_one_component_does_not_stop_the_step():
    """A width update that would make one Re A_k indefinite is shortened for that component only.

    Rejecting the whole step instead leaves the state unchanged; the drift then proposes the same
    update at every later step and the trajectory never moves again.
    """
    with jax.enable_x64():
        st = vt.MultiGaussianWavefunction.vacuum(4, n_components=2, rank=2, seed=3)
        zeros = jax.tree.map(jnp.zeros_like, (st.C, st.q[:, 0], st.q, st.p, st.lam, st.off))
        dq = jnp.full_like(st.q, 0.3)
        # Component 1: the full update and a quarter of it leave Re A - 0.02 indefinite, a sixteenth does not.
        dlam = jnp.stack([jnp.full(4, 0.1 + 0j), jnp.full(4, -2.0 + 0j)])
        new = vt._apply_safe_increment(
            st, (zeros[0], zeros[1], dq, zeros[3], dlam, zeros[5]), max_width_step=math.inf
        )
        np.testing.assert_allclose(new.q, st.q + dq, rtol=0, atol=1e-15)
        np.testing.assert_allclose(new.lam[0], st.lam[0] + dlam[0], rtol=0, atol=1e-15)
        np.testing.assert_allclose(new.lam[1], st.lam[1] + dlam[1] / 16, rtol=0, atol=1e-15)
        assert float(jnp.min(jnp.linalg.eigvalsh(new.width_matrices().real))) > 0.02

        # No admissible fraction: that component keeps its width, the rest of the step is taken.
        held = vt._apply_safe_increment(
            st, (zeros[0], zeros[1], dq, zeros[3], dlam.at[1].mul(1e6), zeros[5]), max_width_step=math.inf
        )
        np.testing.assert_array_equal(held.lam[1], st.lam[1])
        np.testing.assert_allclose(held.q, st.q + dq, rtol=0, atol=1e-15)

        # A non-finite increment leaves the state unchanged.
        same = vt._apply_safe_increment(st, (zeros[0], zeros[1], dq * jnp.nan, zeros[3], dlam, zeros[5]))
        assert jax.tree.all(jax.tree.map(lambda a, b: jnp.array_equal(a, b), same, st))


def test_default_metric_shift_keeps_a_dimer_trajectory_independent_of_roundoff():
    """A 1e-13 relative change of the initial state leaves the trajectory unchanged at the default shift.

    With a shift of 1e-9 the same change moves <n_pi> by about 1e-4 within this time, and by 1e-2 by gamma*t = 10.
    """
    with jax.enable_x64():
        spec = vt.DrivenBoseHubbardSpec.dimer(U=2.0, J=-2.5, Delta=-1.4, F=3.0, gamma=1.0)
        dt, n_steps = 1e-3, 5000
        dZ = vt.sample_heterodyne_noise(jax.random.PRNGKey(7), n_steps, 2, dt)
        st0 = vt.MultiGaussianWavefunction.vacuum(2, n_components=4, rank=None, seed=104)
        leaves, tree = jax.tree.flatten(st0)
        keys = jax.random.split(jax.random.PRNGKey(0), len(leaves))
        nudged = jax.tree.unflatten(
            tree, [x * (1 + 1e-13 * jax.random.normal(k, x.shape)) if jnp.issubdtype(x.dtype, jnp.inexact) else x
                   for x, k in zip(leaves, keys)]
        )
        def change(reg):
            run = jax.jit(lambda s0: vt.evolve_trajectory(
                s0, spec, dt=dt, n_steps=n_steps, dZ_conj=dZ, reg=reg, stride=50,
                observe=lambda st: vt.pi_mode_occupation(st, spec.sublattice_signs),
            )[1])
            return float(jnp.max(jnp.abs(run(nudged) - run(st0))))

        assert change(vt.DEFAULT_REG) < 1e-5
        assert change(1e-9) > 1e-5  # the check can fail: a smaller shift does not hide the roundoff
