"""Comprehensive unit tests for Tier-2 domain library upgrades (Wave 9).

Covers all 5 cohesive library upgrades:
1. Bosonic Qubit / GKP Wigner primitives (`gaussian.wigner` & `vqs.WignerGaussianSum`).
2. Bose Polaron grid reuse (`with_params`), alias-free radial Hankel transform,
   `n0 = 0` IR guard, `gs_mode="GSU"`, `fix_phi_zero`, and `jax.vmap` Landau landscape.
3. Fermi Polaron 1D Ramsey observer hook, 2D radial RPA collective modes, and
   Boson Kondo tabulated Rydberg potential interpolation, warm start, `ftol`, and continuation.
4. Incremental rank-2/rank-4 Schur-complement nested Jordan–Wigner strings (`nested_jw_strings`,
   `all_interval_zz_correlations`) and `ions.domain_wall(..., rms=True)`.
5. NGSED staggered CDW multi-start seed, `effective_interaction` canonical gauges,
   momentum-dependent `g_q`, and Boutin–Bauer `perturb_sites` / `spin_flip_pair` seeds.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx.gaussian import fermions, strings, wick, wigner
from gaussianx.minimizers import (
    BoutinBauer,
    VarPro,
    minimize_gaussian_sum,
    perturb_sites,
    spin_flip_pair,
)
from gaussianx.models import bose_polaron as bp
from gaussianx.models import boson_kondo as bk
from gaussianx.models import fermi_polaron as fp
from gaussianx.models import ions, ngsed
from gaussianx.models.wigner_vmg import fock_wigner_1mode
from gaussianx.operator import Hubbard
from gaussianx.vqs import (
    BosonGaussian,
    BosonKet,
    ExactMatterBackend,
    GaussianSum,
    SlaterKet,
    SpinSlater,
    WignerGaussianSum,
)


# ===========================================================================
# 1. Bosonic Qubit / GKP Wigner Primitives (2103.05530)
# ===========================================================================


def test_wigner_complex_weights_and_shared_cov_fast_path():
    """Verify complex weights and shared-cov fast path match per-component eval under jit/vmap."""
    with jax.enable_x64():
        rng = np.random.default_rng(101)
        M = 2
        n_g = 7
        d = 2 * M
        c_half = rng.normal(size=n_g) + 1j * rng.normal(size=n_g)
        c_cplx = jnp.asarray(np.concatenate([c_half, np.conj(c_half)]), dtype=jnp.complex128)
        mu_half = rng.normal(size=(n_g, d)) + 1j * rng.normal(size=(n_g, d))
        mu_cplx = jnp.asarray(np.concatenate([mu_half, np.conj(mu_half)], axis=0), dtype=jnp.complex128)
        a_re, b_im = jnp.real(mu_cplx), jnp.imag(mu_cplx)
        A = rng.normal(size=(d, d))
        Sigma_shared = jnp.asarray(0.5 * np.eye(d) + 0.1 * (A @ A.T), dtype=jnp.float64)
        Sigma_batch = jnp.broadcast_to(Sigma_shared[None, :, :], (2 * n_g, d, d))
        xi = jnp.asarray(rng.normal(size=(19, d)), dtype=jnp.float64)

        for even_parity in (False, True):
            w_shared = jax.jit(
                lambda x: wigner.wigner_eval(x, c_cplx, a_re, b_im, Sigma_shared, even_parity=even_parity)
            )(xi)
            w_batch = wigner.wigner_eval(xi, c_cplx, a_re, b_im, Sigma_batch, even_parity=even_parity)
            w_explicit = wigner.wigner_eval(
                xi, c_cplx, a_re, b_im, Sigma_batch, even_parity=even_parity, shared_cov=True
            )
            np.testing.assert_allclose(w_shared, w_batch, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(w_explicit, w_batch, rtol=1e-13, atol=1e-13)

            # Verify vmap over query points
            w_vmap = jax.vmap(
                lambda x1: wigner.wigner_eval(x1, c_cplx, a_re, b_im, Sigma_shared, even_parity=even_parity)
            )(xi)
            np.testing.assert_allclose(w_vmap, w_batch, rtol=1e-13, atol=1e-13)

            obs_shared = wigner.wigner_observables(c_cplx, a_re, b_im, Sigma_shared, even_parity=even_parity)
            obs_batch = wigner.wigner_observables(c_cplx, a_re, b_im, Sigma_batch, even_parity=even_parity)
            for k in obs_batch:
                np.testing.assert_allclose(obs_shared[k], obs_batch[k], rtol=1e-13, atol=1e-13)

        # Shared block-diagonal covariance (M, 2, 2) vs (N_G, M, 2, 2)
        S_blk = wigner.squeezed_covariance_blocks(jnp.array([0.25, 0.4]), jnp.array([0.3, -0.7]))
        S_blk_batch = jnp.broadcast_to(S_blk[None, :, :, :], (2 * n_g, M, 2, 2))
        w_blk_s = wigner.wigner_eval(xi, c_cplx, a_re, b_im, S_blk, block_diag=True)
        w_blk_b = wigner.wigner_eval(xi, c_cplx, a_re, b_im, S_blk_batch, block_diag=True)
        np.testing.assert_allclose(w_blk_s, w_blk_b, rtol=1e-13, atol=1e-13)

        # WignerGaussianSum cov_kind="shared" vs "dense"
        st_shared = WignerGaussianSum(
            c=c_cplx,
            alpha=a_re,
            beta=b_im,
            cov_params=Sigma_shared,
            cov_kind="shared",
            even_parity=False,
        )
        st_dense = WignerGaussianSum(
            c=c_cplx,
            alpha=a_re,
            beta=b_im,
            cov_params=Sigma_batch,
            cov_kind="dense",
            even_parity=False,
        )
        assert st_shared.is_shared_cov
        assert not st_dense.is_shared_cov
        np.testing.assert_allclose(st_shared.eval(xi), st_dense.eval(xi), rtol=1e-13, atol=1e-13)


def test_wigner_lcg_kron_prune_compress():
    """Verify exact tensor product, weight pruning, and duplicate merging/cancellation."""
    with jax.enable_x64():
        cat_a = WignerGaussianSum.from_cat(1.1 - 0.3j, parity=+1)
        cat_b = WignerGaussianSum.from_cat(0.7 + 0.4j, parity=-1)
        # Explicit r keeps the Fock LCG weights O(1 / r^2) ~ 10 so products are testable to 1e-13;
        # the default r ~ 2e-3 has cancelling weights ~ 3e5 and only ~1e-11 round-off accuracy.
        fock_1 = WignerGaussianSum.from_fock(1, r=0.3)

        # Shared x Shared preserves cov_kind="shared"
        prod_ss = cat_a.kron(cat_b)
        prod_ss_cls = WignerGaussianSum.kron(cat_a, cat_b)
        assert prod_ss.is_shared_cov
        assert prod_ss.n_modes == 2
        assert prod_ss.n_gaussians == cat_a.n_gaussians * cat_b.n_gaussians

        rng = np.random.default_rng(7)
        xi_a = jnp.asarray(rng.normal(size=(15, 2)), dtype=jnp.float64)
        xi_b = jnp.asarray(rng.normal(size=(15, 2)), dtype=jnp.float64)
        xi_ab = jnp.concatenate([xi_a, xi_b], axis=1)
        np.testing.assert_allclose(
            prod_ss.eval(xi_ab), cat_a.eval(xi_a) * cat_b.eval(xi_b), rtol=1e-13, atol=1e-13
        )
        np.testing.assert_allclose(prod_ss_cls.eval(xi_ab), prod_ss.eval(xi_ab), rtol=1e-14, atol=1e-14)

        # Shared x Dense produces cov_kind="dense" and satisfies product identity
        prod_sd = cat_a.kron(fock_1)
        assert not prod_sd.is_shared_cov
        np.testing.assert_allclose(
            prod_sd.eval(xi_ab), cat_a.eval(xi_a) * fock_1.eval(xi_b), rtol=1e-13, atol=1e-13
        )

        # Duplicate merging + opposite-sign cancellation in compress()
        c0 = cat_a.c
        mu0 = cat_a.alpha + 1j * cat_a.beta
        S0 = cat_a.cov_params
        # Split component 0 into two halves + add a canceling +/- pair + tiny noise term
        c_dup = jnp.concatenate(
            [
                jnp.array([0.4 * c0[0], 0.6 * c0[0]]),
                c0[1:],
                jnp.array([0.25 + 0.1j, -0.25 - 0.1j, 1e-13]),
            ]
        )
        mu_dup = jnp.concatenate(
            [
                mu0[:1],
                mu0[:1],
                mu0[1:],
                jnp.array([[0.5, -0.2], [0.5, -0.2], [3.0, -3.0]], dtype=jnp.complex128),
            ],
            axis=0,
        )
        st_dup = WignerGaussianSum(
            c=c_dup, alpha=mu_dup.real, beta=mu_dup.imag, cov_params=S0, cov_kind="shared", even_parity=False
        )
        st_pruned = st_dup.prune(tol=1e-11)
        assert st_pruned.n_gaussians == st_dup.n_gaussians - 1
        st_comp = st_dup.compress(tol=1e-11, merge_tol=1e-9)
        assert st_comp.n_gaussians == cat_a.n_gaussians
        np.testing.assert_allclose(st_comp.eval(xi_a), cat_a.eval(xi_a), rtol=1e-13, atol=1e-13)


def test_wigner_homodyne_marginal_and_conditional():
    """Verify exact Bayes rule W(xi_A, x_B) = p(x_B) W_{A|x_B}(xi_A) on an entangled 2-mode state."""
    with jax.enable_x64():
        cat_a = WignerGaussianSum.from_cat(1.0, parity=+1)
        cat_b = WignerGaussianSum.from_cat(0.8j, parity=-1)
        st_sep = cat_a.kron(cat_b)

        # Apply 50:50 beamsplitter symplectic matrix to entangle modes 0 and 1
        inv_s2 = 1.0 / math.sqrt(2.0)
        X_bs = jnp.asarray(
            [
                [inv_s2, 0.0, inv_s2, 0.0],
                [0.0, inv_s2, 0.0, inv_s2],
                [-inv_s2, 0.0, inv_s2, 0.0],
                [0.0, -inv_s2, 0.0, inv_s2],
            ],
            dtype=jnp.float64,
        )
        st_ent = st_sep.apply_cptp(X_bs, jnp.zeros((4, 4), dtype=jnp.float64))
        assert st_ent.is_shared_cov

        # Integrate out p_1 numerically and compare with p(q_1) * W_{0|q_1}(q_0, p_0)
        p1_grid = jnp.linspace(-7.0, 7.0, 281, dtype=jnp.float64)
        dp1 = float(p1_grid[1] - p1_grid[0])
        q1_val = 0.42
        xi0_pts = jnp.asarray([[0.15, -0.25], [-0.8, 0.6], [1.1, 0.2]], dtype=jnp.float64)

        cond_st, prob_q1 = st_ent.homodyne_conditional(q1_val, modes=1, quadrature="q", return_prob=True)
        marg_q1 = st_ent.homodyne_marginal(jnp.asarray(q1_val), modes=1, quadrature="q")
        np.testing.assert_allclose(prob_q1, marg_q1, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(cond_st.observables()["trace"], 1.0, rtol=1e-13, atol=1e-13)

        # Numerical marginalization over p_1
        w_cond = cond_st.eval(xi0_pts)
        for idx in range(xi0_pts.shape[0]):
            xi_line = jnp.stack(
                [
                    jnp.full_like(p1_grid, xi0_pts[idx, 0]),
                    jnp.full_like(p1_grid, xi0_pts[idx, 1]),
                    jnp.full_like(p1_grid, q1_val),
                    p1_grid,
                ],
                axis=1,
            )
            num_int = float(jnp.sum(st_ent.eval(xi_line)) * dp1)
            np.testing.assert_allclose(float(prob_q1 * w_cond[idx]), num_int, rtol=1e-10, atol=1e-10)

        # Marginal probability integrates to 1 over q_1 and p_1 (and arbitrary angle)
        q_grid = jnp.linspace(-8.0, 8.0, 321, dtype=jnp.float64)
        dq = float(q_grid[1] - q_grid[0])
        for kw in ({"quadrature": "q"}, {"quadrature": "p"}, {"angles": 0.37}):
            p_vals = st_ent.homodyne_marginal(q_grid, modes=1, **kw)
            np.testing.assert_allclose(float(jnp.sum(p_vals) * dq), 1.0, rtol=1e-10, atol=1e-10)

        # Imperfect homodyne detector (meas_cov > 0) + per-component covariance path + jit/vmap
        st_dense = WignerGaussianSum.from_fock(1, r=0.3).kron(cat_b).apply_cptp(X_bs, jnp.zeros((4, 4)))
        assert not st_dense.is_shared_cov
        meas_cov = jnp.array([[0.18]], dtype=jnp.float64)
        cond_d, prob_d = st_dense.homodyne_conditional(
            0.3, modes=1, quadrature="p", meas_cov=meas_cov, return_prob=True
        )
        np.testing.assert_allclose(cond_d.observables()["trace"], 1.0, rtol=1e-12, atol=1e-12)
        assert float(prob_d) > 0.0

        # jit & vmap on Layer-0 homodyne_conditional
        c_e, mu_e, S_e = st_ent.c, st_ent.alpha + 1j * st_ent.beta, st_ent.cov_params
        outs = jnp.array([-0.5, 0.0, 0.6], dtype=jnp.float64)
        _, _, _, probs_vmap = jax.jit(
            jax.vmap(lambda r: wigner.homodyne_conditional(r, c_e, mu_e, S_e, meas_indices=2))
        )(outs)
        probs_marg = wigner.homodyne_marginal(outs, c_e, mu_e, S_e, meas_indices=2)
        np.testing.assert_allclose(probs_vmap, probs_marg, rtol=1e-13, atol=1e-13)


def test_wigner_builders_cat_fock_gkp_and_readout():
    """Verify cat, Fock, and GKP builders against Fock ED Wigner functions & numeric bin integrals."""
    with jax.enable_x64():
        n_cut = 40
        a = np.diag(np.sqrt(np.arange(1, n_cut, dtype=np.float64)), k=1).astype(np.complex128)
        ad = a.conj().T
        q_g = np.linspace(-3.0, 3.0, 17, dtype=np.float64)
        p_g = np.linspace(-3.0, 3.0, 15, dtype=np.float64)
        Q, P = np.meshgrid(q_g, p_g, indexing="ij")
        xi_grid = jnp.asarray(np.stack([Q.ravel(), P.ravel()], axis=1), dtype=jnp.float64)

        # 1. Exact cat states (parity +1 and -1, complex alpha, even_parity False/True)
        alpha_c = 0.85 - 0.45j
        D_p = np.asarray(jax.scipy.linalg.expm(jnp.asarray(alpha_c * ad - np.conj(alpha_c) * a)))
        D_m = np.asarray(jax.scipy.linalg.expm(jnp.asarray(-alpha_c * ad + np.conj(alpha_c) * a)))
        vac = np.eye(n_cut, 1)
        for parity in (+1, -1):
            ket = D_p @ vac + parity * (D_m @ vac)
            ket = ket / np.linalg.norm(ket)
            rho_cat = ket @ ket.conj().T
            W_ed = fock_wigner_1mode(rho_cat, q_g, p_g)
            for ep in (False, True):
                st_cat = WignerGaussianSum.from_cat(alpha_c, parity=parity, even_parity=ep)
                W_lcg = np.asarray(st_cat.eval(xi_grid)).reshape(Q.shape)
                np.testing.assert_allclose(W_lcg, W_ed.T, rtol=1e-11, atol=1e-11)

        # 2. Fock states |n><n| for n = 0, 1, 2, 3. The (n + 1)-term thermal sum is a forward
        # finite difference in x = r^2: truncation error O(r^2), cancelling weights O(r^{-2n}).
        # The default r keeps |c| <~ 1e8 and reaches 1e-3 only for n <= 2; n = 3 needs r = 0.01.
        def fock_error(n, r=None):
            rho_n = np.zeros((n_cut, n_cut), dtype=np.complex128)
            rho_n[n, n] = 1.0
            W_ed = fock_wigner_1mode(rho_n, q_g, p_g).T
            st_fock = WignerGaussianSum.from_fock(n, r=r)
            W_lcg = np.asarray(st_fock.eval(xi_grid)).reshape(Q.shape)
            return st_fock, float(np.max(np.abs(W_lcg - W_ed)))

        for n, r in ((0, None), (1, None), (2, None), (3, 0.01)):
            st_fock, err = fock_error(n, r)
            assert err < (1e-13 if n == 0 else 1e-3)
            obs = st_fock.observables()
            # sum(c) = 1 holds only up to round-off of the cancelling O(r^{-2n}) weights
            trace_tol = 8.0 * np.finfo(np.float64).eps * float(jnp.sum(jnp.abs(st_fock.c)))
            np.testing.assert_allclose(obs["trace"], 1.0, rtol=0.0, atol=trace_tol)
            np.testing.assert_allclose(obs["n_mean"], float(n), atol=2e-3)

        # First-order convergence in r^2: halving r divides the error by 4
        for n in (1, 2, 3):
            np.testing.assert_allclose(fock_error(n, 0.1)[1] / fock_error(n, 0.05)[1], 4.0, rtol=0.1)

        # 3. Finite-energy GKP states & Fourier bin readout vs numerical marginal integration
        delta = 0.35
        gkp_0 = WignerGaussianSum.from_gkp(delta, theta=0.0)
        gkp_1 = WignerGaussianSum.from_gkp(delta, theta=math.pi)
        gkp_plus = WignerGaussianSum.from_gkp(delta, theta=0.5 * math.pi, phi=0.0)
        assert gkp_0.is_shared_cov

        p0_q = float(gkp_0.gkp_bin_probability(quadrature="q"))
        p1_q = float(gkp_1.gkp_bin_probability(quadrature="q"))
        pp_q = float(gkp_plus.gkp_bin_probability(quadrature="q"))
        pp_p = float(gkp_plus.gkp_bin_probability(quadrature="p"))
        assert p0_q > 0.99
        assert p1_q < 0.01
        # Fourier duality |+_GKP> = F|0_GKP> commutes with the envelope exp(-Delta^2 n), so the
        # q/p readouts swap exactly. The finite-energy |0>/|1> components are neither equally
        # normalized nor orthogonal (the envelope favours the q = 0 peak), which biases the
        # |+> q-readout slightly above 1/2 (0.50159 from an independent Fock-space wavefunction).
        p0_p = float(gkp_0.gkp_bin_probability(quadrature="p"))
        np.testing.assert_allclose(pp_q, p0_p, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(pp_p, p0_q, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(pp_q, 0.5015860, atol=1e-6)

        # Adaptive quadrature of the homodyne marginal over the even bins of |0_GKP>
        from scipy.integrate import quad

        s = math.sqrt(math.pi)
        marg_0 = lambda x: float(gkp_0.homodyne_marginal(jnp.asarray(x), modes=0, quadrature="q"))
        p0_num = sum(quad(marg_0, (2 * n - 0.5) * s, (2 * n + 0.5) * s, epsabs=1e-13)[0] for n in range(-5, 6))
        np.testing.assert_allclose(p0_q, p0_num, rtol=0.0, atol=1e-11)


# ===========================================================================
# 2. Bose Polaron Grid Reuse, Alias-Free Radial Transform & vmap Landscape
# ===========================================================================


def test_bose_polaron_with_params_and_ir_guard():
    """Verify `with_params` reuses precomputed grids/matrices with exact equivalence + n0=0 IR guard."""
    with jax.enable_x64():
        # SphericalBosePolaron
        grid = bp.SphericalMomentumGrid.piecewise_gauss_legendre(
            cutoff=2.0, breakpoints=(0.0, 1e-2, 0.2, 1.0, 2.0), n_per_segment=4
        )
        sp1 = bp.SphericalBosePolaron.create(0.1, a=-2.0, n0=1e-3, a_B=0.05, grid=grid, l_max=2)
        sp2 = sp1.with_params(a=-1.2, n0=2e-3, a_B=0.08)
        sp_ref = bp.SphericalBosePolaron.create(0.1, a=-1.2, n0=2e-3, a_B=0.08, grid=grid, l_max=2)
        assert sp2.grid is sp1.grid
        rng = np.random.default_rng(11)
        phi = jnp.asarray(rng.normal(scale=0.1, size=grid.size))
        G = jnp.zeros((3, grid.size, grid.size))
        F = jnp.zeros((3, grid.size, grid.size))
        np.testing.assert_allclose(sp2.energy(phi, G, F), sp_ref.energy(phi, G, F), rtol=1e-14, atol=1e-14)

        # n0=0 IR guard on SphericalBosePolaron
        sp0 = sp1.with_params(n0=0.0, a_B=0.0)
        assert np.isfinite(float(sp0.energy(phi, G, F)))

        # BeyondBogoliubovBosePolaron.with_params reuses grids, T, K_unit, W_pair_unit, W_DE_unit
        bb1 = bp.BeyondBogoliubovBosePolaron.create(1.0, -1.0 / 3.0, 1e-4, 0.02, l_max=2, cutoff=4.0, n_grid=14)
        bb2 = bb1.with_params(inv_a_IB=-1.0 / 1.5, a_B=0.04, n0=2e-4)
        bb_ref = bp.BeyondBogoliubovBosePolaron.create(
            1.0, -1.0 / 1.5, 2e-4, 0.04, l_max=2, grid=bb1.grid, r_grid=bb1.r_grid
        )
        for name in ("grid", "r_grid", "T", "K_unit", "W_pair_unit", "W_DE_unit"):
            assert getattr(bb2, name) is getattr(bb1, name)
        assert (bb1.inv_a_IB, bb1.a_B, bb1.n0) == (-1.0 / 3.0, 0.02, 1e-4)
        res_c2 = bb2.solve_coherent(max_iter=60)
        res_cr = bb_ref.solve_coherent(max_iter=60)
        np.testing.assert_allclose(res_c2["E"], res_cr["E"], rtol=1e-13, atol=1e-13)

        # n0=0 IR guard on BeyondBogoliubovBosePolaron (default grid + finite energy & grad)
        bb_vac = bp.BeyondBogoliubovBosePolaron.create(1.0, -0.5, 0.0, 0.02, l_max=1, cutoff=4.0, n_grid=10)
        assert np.all(np.isfinite(bb_vac.k)) and np.all(np.isfinite(bb_vac.r))
        res_vac = bb_vac.solve_gaussian(max_iter=40, tol=1e-7)
        assert np.isfinite(res_vac["E"]) and np.isfinite(res_vac["gnorm"])


def test_bose_polaron_alias_free_hankel_transform():
    """Verify the PCHIP dense-grid spherical Bessel transform against the exact Gaussian Hankel pair."""
    from scipy.special import spherical_jn

    with jax.enable_x64():
        sigma = 0.75
        # psi(k) = k * exp(-sigma k^2 / 2) => psi_0(r) = sigma^(-3/2) * exp(-r^2 / (2 sigma))
        r_eval = np.array([0.0, 0.3, 1.0, 2.5, 5.0, 9.0, 20.0, 40.0], dtype=np.float64)
        psi_exact = (sigma ** (-1.5)) * np.exp(-0.5 * (r_eval**2) / sigma)

        def errors(n_per_segment):
            grid = bp.SphericalMomentumGrid.piecewise_gauss_legendre(
                cutoff=12.0, breakpoints=(0.0, 0.2, 1.0, 4.0, 12.0), n_per_segment=n_per_segment
            )
            k_np, w_np = np.asarray(grid.k, dtype=np.float64), np.asarray(grid.w, dtype=np.float64)
            psi_k = k_np * np.exp(-0.5 * sigma * k_np**2)
            vec = np.sqrt(w_np) * psi_k
            psi_r = bp.spherical_bessel_transform_alias_free(k_np, w_np, vec, r_eval, l=0, cutoff=12.0)
            two_col = bp.spherical_bessel_transform_alias_free(
                k_np, w_np, np.stack([vec, 2.0 * vec], axis=1), r_eval, l=0, cutoff=12.0
            )
            np.testing.assert_allclose(two_col, np.stack([psi_r, 2.0 * psi_r], axis=1), rtol=1e-13, atol=1e-15)
            direct = math.sqrt(2.0 / math.pi) * (spherical_jn(0, np.outer(r_eval, k_np)) * (w_np * k_np * psi_k)).sum(1)
            return np.abs(psi_r - psi_exact), np.abs(direct - psi_exact)

        # The interpolant is PCHIP (not spectral): the error is set by the node spacing and
        # converges at better than third order under refinement of the quadrature grid.
        e12, d12 = errors(12)
        e24, _ = errors(24)
        e48, _ = errors(48)
        assert e12.max() < 5e-3 and e24.max() < 5e-4 and e48.max() < 3e-5
        assert e12.max() / e24.max() > 8.0 and e24.max() / e48.max() > 8.0
        # Alias-free claim: at r >> 1 / dk the raw 12-point quadrature aliases, the dense transform does not.
        far = r_eval >= 9.0
        assert np.all(d12[far] > 20.0 * e12[far])

        # radial_profiles_alias_free on BeyondBogoliubovBosePolaron
        n0 = 1e-4
        bb = bp.BeyondBogoliubovBosePolaron.create(1.0, -0.4, n0, 0.02, l_max=1, cutoff=4.0, n_grid=14)
        sol = bb.solve_gaussian(max_iter=60, tol=1e-8)
        r_test = np.linspace(0.2, 300.0, 12, dtype=np.float64)
        prof = bb.radial_profiles_alias_free(r_test, gs=sol, cs=bb.solve_coherent(), n_ir=400, n_uv=1201)
        for key in ("rho_gs", "rho_cs"):
            assert prof[key].shape == r_test.shape
            assert np.all(np.isfinite(prof[key])) and np.all(prof[key] >= 0.0)
            # The bath relaxes to the condensate density far from the impurity
            np.testing.assert_allclose(prof[key][-1], n0, rtol=2e-2)
        np.testing.assert_allclose(prof["dNdR_gs"], 4.0 * math.pi * r_test**2 * (prof["rho_gs"] - n0), rtol=1e-13)


def test_bose_polaron_gsu_and_fix_phi_zero():
    """Verify `gs_mode='GSU'` matches unrenormalized bath repulsion and `fix_phi_zero=True` keeps phi == 0."""
    with jax.enable_x64():
        bb = bp.BeyondBogoliubovBosePolaron.create(1.0, -0.5, 2e-4, 0.08, l_max=1, cutoff=4.0, n_grid=12)
        res_gs = bb.solve_gaussian(gs_mode="GS", max_iter=80, tol=1e-9)
        res_gsu = bb.solve_gaussian(gs_mode="GSU", max_iter=80, tol=1e-9)
        assert res_gsu["gs_mode"] == "GSU"

        # Manual unrenormalized reference: replace the Born coupling U_B by the bare U
        bb_unren = bb.with_params()
        bb_unren.U_B, bb_unren.V_BB_k_UB = bb.U, bb.V_BB_k_U
        res_unren = bb_unren.solve_gaussian(gs_mode="GS", max_iter=80, tol=1e-9)
        np.testing.assert_allclose(res_gsu["E"], res_unren["E"], rtol=1e-10, atol=1e-10)
        assert abs(res_gsu["E"] - res_gs["E"]) > 1e-6
        with pytest.raises(ValueError, match="gs_mode"):
            bb.solve_gaussian(gs_mode="CS")

        # fix_phi_zero=True keeps phi identically zero and gives variational upper bound
        res_phi0 = bb.solve_gaussian(fix_phi_zero=True, max_iter=80, tol=1e-9)
        np.testing.assert_array_equal(res_phi0["phi"], np.zeros_like(res_phi0["phi"]))
        assert np.isfinite(res_phi0["E"])
        assert res_phi0["E"] >= res_gs["E"] - 1e-8
        # ... and is stationary in xi: restarting from it does not lower the energy
        res_again = bb.solve_gaussian(init=res_phi0["state"], fix_phi_zero=True, max_iter=80, tol=1e-9)
        np.testing.assert_allclose(res_again["E"], res_phi0["E"], rtol=0.0, atol=1e-9)


def test_landau_bose_polaron_vmap_landscape():
    """Verify `jax.vmap` landscape grid and 2D sweep match scalar `analyze_landscape` pointwise."""
    with jax.enable_x64():
        model = bp.LandauBosePolaron.create(1.0, 0.05)
        model_w = model.with_params(aB_over_LU=0.08)
        np.testing.assert_allclose(model_w.U, bp.LandauBosePolaron.create(1.0, 0.08).U, rtol=1e-14)
        np.testing.assert_allclose(model.with_params(M_over_m=3.0).M, 3.0, rtol=1e-14)

        n0 = 1e-3
        # Span invalid (<=0), polaron-only, double-well, and cluster regimes
        a_eff_grid = np.array([-0.5, 0.2, 0.5, 1.0, 1.8, 3.0, 6.0, 15.0, -4.0], dtype=np.float64)

        def check(vec, refs):
            for key in ("valid", "is_double_well", "ground_phase"):
                np.testing.assert_array_equal(vec[key], np.array([r[key] for r in refs], dtype=vec[key].dtype))
            for key in ("phi_polaron", "E_polaron", "phi_cluster", "E_cluster", "E_ground"):
                expected = np.array([r[key] for r in refs], dtype=np.float64)
                np.testing.assert_allclose(vec[key], expected, rtol=1e-12, atol=1e-12, equal_nan=True)

        refs = [model.analyze_landscape(float(ae), n0, n_grid=250) for ae in a_eff_grid]
        check(model.analyze_landscape_grid(a_eff_grid, n0, n_grid=250), refs)
        check(model.analyze_landscape_grid(inv_a_grid=1.0 / a_eff_grid, n0=n0, n_grid=250), refs)
        assert len({r["ground_phase"] for r in refs}) >= 2

        # 2D sweep over (aB_over_LU, inv_a)
        aB_grid = np.array([0.02, 0.08], dtype=np.float64)
        inv_a_2d = np.array([-1.0, 0.2, 1.0], dtype=np.float64)
        sweep = bp.LandauBosePolaron.analyze_landscape_sweep(1.0, aB_grid[:, None], inv_a_2d[None, :], n0, n_grid=200)
        assert sweep["E_polaron"].shape == (2, 3)
        for i, aB in enumerate(aB_grid):
            m_i = bp.LandauBosePolaron.create(1.0, float(aB))
            refs_i = [m_i.analyze_landscape(1.0 / float(ia), n0, n_grid=200) for ia in inv_a_2d]
            check({k: v[i] for k, v in sweep.items()}, refs_i)


# ===========================================================================
# 3. Fermi Polaron (1D Observer, 2D Radial RPA) & Boson Kondo Enhancements
# ===========================================================================


def test_fermi_polaron_1d_observer_hook():
    """Verify default `observer=None` and in-scan `observer(X, t)` PyTree sampling with a stride."""
    with jax.enable_x64():
        H = fp.FermiPolaron1D.ring(N=3, gamma=-1.5, M=1.0, lam_mult=3.0, Q=0.6)
        X0 = H.fermi_sea_orbitals(dtype=jnp.complex128)
        dt, n_steps = 0.05, 9

        res_none = fp.evolve_1d_ramsey(H, X0, dt, n_steps, order=2)
        assert res_none.observed is None

        def bath_momentum(X, t):
            return jnp.real(jnp.sum(H.k[:, None] * (jnp.abs(X) ** 2)))

        res_1 = fp.evolve_1d_ramsey(H, X0, dt, n_steps, order=2, observer=bath_momentum)
        np.testing.assert_allclose(res_1.S, res_none.S, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(res_1.X_final, res_none.X_final, rtol=1e-13, atol=1e-13)
        assert res_1.observed.shape == (n_steps + 1,)

        # PyTree observer with a stride that does not divide n_steps, for both integrator orders
        def obs(X, t):
            return {"t": t, "P_bath": bath_momentum(X, t), "norm": jnp.real(jnp.sum(jnp.abs(X) ** 2))}

        res_3 = fp.evolve_1d_ramsey(H, X0, dt, n_steps, order=2, observer=obs, observer_stride=2)
        np.testing.assert_allclose(res_3.S, res_none.S, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(res_3.observed["t"], res_none.t[::2][: n_steps // 2 + 1], rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(res_3.observed["P_bath"], res_1.observed[::2][: n_steps // 2 + 1], rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(res_3.observed["norm"], float(H.N), rtol=1e-12, atol=1e-12)

        res_4 = fp.evolve_1d_ramsey(H, X0, dt, n_steps, order=4, observer=obs, observer_stride=3)
        np.testing.assert_allclose(res_4.observed["t"], dt * np.arange(0, n_steps + 1, 3), rtol=1e-13, atol=1e-13)
        # The last sample coincides with the final frame when the stride divides n_steps
        np.testing.assert_allclose(res_4.observed["P_bath"][-1], bath_momentum(res_4.X_final, 0.0), rtol=1e-13)
        assert np.ptp(np.asarray(res_4.observed["P_bath"])) > 1e-3


def test_fermi_polaron_2d_radial_rpa_collective_modes():
    """Verify `rpa_collective_modes_2d_radial` against exact linearized TDHF EOM Jacobian."""
    with jax.enable_x64():
        H = fp.FermiPolaron2DRadial.from_scattering(1.0, m_imp=1.5, dp_over_kF=0.5, k_lam_over_kF=3.0, n_lam=2)
        assert (H.n_p, H.N_F) == (6, 2)
        sol = fp.solve_2d_radial(H, max_iter=400, tol=1e-12)
        assert sol.residual < 1e-10
        rpa = fp.rpa_collective_modes_2d_radial(H, sol, return_sectors=True)
        w_all = fp.rpa_collective_modes_2d_radial(H, sol.X0, sol.Xr)
        np.testing.assert_allclose(w_all, rpa["all"], rtol=1e-14, atol=1e-14)
        assert rpa["even"].size > 0 and rpa["odd"].size > 0

        # Independent, convention-free reference: Hessian of E_0 over Thouless rotations
        # X_c(Z) = (U_o + U_e Z)(1 - Z^dag Z / 2) of every one of the 2 n_lam + 1 channels,
        # without assuming the n <-> -n symmetry. With Z = x + i y the quadratic form is
        # x^T (A + B) x + y^T (A - B) y, so omega^2 = eig(H_xx H_yy) / 4.
        n_lam, n_p = H.n_lam, H.n_p
        Xs = [sol.Xr[abs(n) - 1] if n else sol.X0 for n in range(-n_lam, n_lam + 1)]
        Uos = [jnp.linalg.qr(X)[0] for X in Xs]
        Ues = [jnp.linalg.svd(jnp.eye(n_p) - U @ U.T)[0][:, : n_p - U.shape[1]] for U in Uos]
        offs = np.cumsum([0] + [Ue.shape[1] * Uo.shape[1] for Ue, Uo in zip(Ues, Uos)])
        tot = int(offs[-1])

        def energy(v):
            Gs = []
            for c, (Ue, Uo) in enumerate(zip(Ues, Uos)):
                Z = (v[offs[c] : offs[c + 1]] + 1j * v[tot + offs[c] : tot + offs[c + 1]]).reshape(
                    Ue.shape[1], Uo.shape[1]
                )
                X = (Uo + Ue @ Z) @ (jnp.eye(Uo.shape[1]) - 0.5 * Z.conj().T @ Z)
                Gs.append(X.conj() @ X.T)
            return H.energy(jnp.stack(Gs))

        v0 = jnp.zeros((2 * tot,), dtype=jnp.float64)
        np.testing.assert_allclose(jax.grad(energy)(v0), 0.0, atol=1e-10)
        hess = np.asarray(jax.hessian(energy)(v0))
        H_xx, H_yy = hess[:tot, :tot], hess[tot:, tot:]
        np.testing.assert_allclose(hess[:tot, tot:], 0.0, atol=1e-12)
        w_ref = np.sort(np.sqrt(np.linalg.eigvals(H_xx @ H_yy).real)) / 2.0
        np.testing.assert_allclose(w_all, w_ref, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(np.sort(np.concatenate([rpa["even"], rpa["odd"]])), w_all, rtol=0.0, atol=0.0)


def test_boson_kondo_tabulated_potential_warm_start_and_continuation():
    """Verify tabulated Rydberg interpolation, warm-start `ftol`, and two-chunk Ramsey continuation."""
    from scipy.interpolate import PchipInterpolator

    with jax.enable_x64():
        # 1. interpolate_rydberg_potential (pchip & linear, jit & vmap); unsorted tables are sorted
        r_tab = jnp.linspace(0.2, 5.0, 41, dtype=jnp.float64)[::-1]
        V_T_tab = -2.0 * jnp.exp(-r_tab**2)
        V_S_tab = 0.5 * jnp.exp(-0.5 * r_tab**2)
        r_q = jnp.array([0.1, 0.2, 1.35, 3.2, 5.0, 6.0], dtype=jnp.float64)
        inside = np.array([False, True, True, True, True, False])

        lin = jax.jit(lambda x: bk.interpolate_rydberg_potential(x, r_tab, V_T_tab, method="linear"))(r_q)
        pch = jax.jit(lambda x: bk.interpolate_rydberg_potential(x, r_tab, V_T_tab, V_S_tab, fill_value=7.0))(r_q)
        np.testing.assert_array_equal(np.asarray(pch["V_T"])[~inside], 7.0)
        np.testing.assert_array_equal(np.asarray(lin["V_T"])[~inside], 0.0)
        np.testing.assert_array_equal(lin["g_r"], 0.0)
        np.testing.assert_allclose(
            np.asarray(lin["V_T"])[inside], np.interp(r_q[inside], r_tab[::-1], V_T_tab[::-1]), rtol=1e-14
        )
        for key, tab in (("V_T", V_T_tab), ("V_S", V_S_tab)):
            ref = PchipInterpolator(np.asarray(r_tab[::-1]), np.asarray(tab[::-1]))(np.asarray(r_q[inside]))
            np.testing.assert_allclose(np.asarray(pch[key])[inside], ref, rtol=1e-13, atol=1e-15)
        np.testing.assert_allclose(pch["V_T"][2], -2.0 * math.exp(-(1.35**2)), atol=1e-4)
        np.testing.assert_allclose(pch["V_0"], 0.25 * (3.0 * pch["V_T"] + pch["V_S"]), rtol=1e-14)
        np.testing.assert_allclose(pch["g_r"], pch["V_T"] - pch["V_S"], rtol=1e-14)
        v_vm = jax.vmap(lambda ri: bk.interpolate_rydberg_potential(ri, r_tab, V_T_tab, V_S_tab, fill_value=7.0)["V_T"])(r_q)
        np.testing.assert_allclose(v_vm, pch["V_T"], rtol=1e-14, atol=1e-14)

        # 2. build_rydberg_bath round-trip: tabulating the pseudopotentials on the bath mesh reproduces the bath
        bath_ref = bk.build_rydberg_bath(n_modes=6, n_grid=200)
        for method in ("pchip", "linear"):
            bath_tab = bk.build_rydberg_bath(
                n_modes=6,
                n_grid=200,
                tabulated_potential=(bath_ref.r_grid, bath_ref.V_T, bath_ref.V_S),
                interp_method=method,
            )
            for name in ("eps", "g_mn", "V_0", "g_r"):
                ref = np.asarray(getattr(bath_ref, name))
                np.testing.assert_allclose(getattr(bath_tab, name), ref, rtol=1e-9, atol=1e-9 * np.abs(ref).max())
            np.testing.assert_allclose(np.abs(bath_tab.c_n), np.abs(bath_ref.c_n), rtol=1e-8, atol=1e-10)

        # 3. Warm-start continuation + ftol in solve_ground_state
        eps = jnp.array([1.2, 1.5, 1.2, 1.5])
        g = -4.0 * jnp.array([[1.0, 0.25], [0.25, 0.7]])  # supercritical: displaced, hz-dependent ground state
        ham = lambda hz: bk.BosonicKondoHamiltonian(  # noqa: E731
            eps=eps, gx=g, gy=g, gz=g, hz=jnp.asarray(hz), lam=jnp.asarray(0.0), sector_sign=1.0
        )
        seed = BosonGaussian.coherent(jnp.array([0.2, -0.15, 0.1, 0.05]))
        solve = lambda hz, st, **kw: bk.solve_ground_state(ham(hz), st, dt=0.05, tol=1e-10, max_steps=20000, **kw)  # noqa: E731
        sol1 = solve(0.35, seed)
        assert float(jnp.max(jnp.abs(sol1.state.Delta_R))) > 0.5
        sol2_cold, sol2_warm = solve(0.38, seed), solve(0.38, sol1.state)
        E2 = float(ham(0.38).energy(sol2_cold.state))
        np.testing.assert_allclose(ham(0.38).energy(sol2_warm.state), E2, rtol=1e-10, atol=1e-10)
        assert 0 < sol2_warm.steps < sol2_cold.steps
        # ftol stops earlier than the residual criterion, at a correspondingly looser energy
        sol2_loose, sol2_tight = solve(0.38, sol1.state, ftol=1e-9), solve(0.38, sol1.state, ftol=1e-13)
        assert 0 < sol2_loose.steps < sol2_tight.steps < sol2_warm.steps
        err_loose, err_tight = (float(ham(0.38).energy(s.state)) - E2 for s in (sol2_loose, sol2_tight))
        assert 1e-9 < err_loose < 1e-6 and -1e-12 < err_tight < 1e-9

        # 4. Two-chunk Ramsey continuation: restart from `final_ket` with the original ket as reference
        H = bk.BosonicKondoHamiltonian(
            eps=jnp.array([-1.2, 0.7, -1.2, 0.7]),
            gx=jnp.array([[-0.9, 0.25], [0.25, -0.4]]),
            gy=jnp.array([[-0.9, 0.25], [0.25, -0.4]]),
            gz=jnp.array([[-0.9, 0.25], [0.25, -0.4]]),
            hz=jnp.asarray(0.3),
            lam=jnp.asarray(2.5),
            sector_sign=1.0,
        )
        ket0 = BosonKet(BosonGaussian.coherent(jnp.array([0.0, 0.0, 0.65, -0.35])), jnp.asarray(0.0))
        dt, n_half = 0.002, 40
        full = bk.evolve_bosonic_kondo(H, ket0, dt=dt, n_steps=2 * n_half, stride=4)
        part1 = bk.evolve_bosonic_kondo(H, ket0, dt=dt, n_steps=n_half, stride=4)
        part2 = bk.evolve_bosonic_kondo(H, part1.final_ket, dt=dt, n_steps=n_half, stride=4, ref_ket=ket0)
        half = n_half // 4
        assert abs(complex(full.S[half]) - 1.0) > 1e-3
        for name in ("S", "mz", "E", "N_up"):
            np.testing.assert_allclose(getattr(part2, name), getattr(full, name)[half:], rtol=1e-11, atol=1e-11)
        # Without `ref_ket` the overlap reference silently restarts at the chunk boundary
        np.testing.assert_allclose(
            bk.evolve_bosonic_kondo(H, part1.final_ket, dt=dt, n_steps=n_half, stride=4).S[0], 1.0, atol=1e-13
        )


# ===========================================================================
# 4. Incremental Schur-Complement Nested JW Strings & ions.domain_wall(rms=...)
# ===========================================================================


def _random_fermion_cov(rng: np.random.Generator, N: int, *, complex_val: bool = True, paired: bool = True) -> jnp.ndarray:
    r"""Build a valid Nambu covariance $\Gamma_f = \langle C C^\dagger \rangle$, $C = (c, c^\dagger)$, of shape (2N, 2N)."""
    if paired:
        # Random Hermitian BdG Hamiltonian -> mixed thermal covariance at beta = 1.1
        A = rng.normal(size=(N, N)) + (1j * rng.normal(size=(N, N)) if complex_val else 0.0)
        h = 0.5 * (A + A.conj().T)
        B = rng.normal(size=(N, N)) + (1j * rng.normal(size=(N, N)) if complex_val else 0.0)
        delta = 0.4 * (B - B.T)
        H_bdg = np.block([[h, delta], [delta.conj().T, -h.T]])
        return fermions.thermal_covariance(jnp.asarray(1.1 * H_bdg))
    # Number-conserving half-filled translation-invariant ring with n_l = 1/2 on every site
    k = 2.0 * np.pi * np.arange(N) / N
    occ_k = np.zeros(N, dtype=np.float64)
    occ_k[np.argsort(-np.cos(k), kind="stable")[: N // 2]] = 1.0
    F = np.exp(1j * np.outer(np.arange(N), k)) / math.sqrt(N)
    rho = (F.conj() * occ_k[None, :]) @ F.T  # rho_ij = <c_i^dag c_j>
    zero = np.zeros((N, N), dtype=np.complex128)
    return jnp.asarray(np.block([[np.eye(N) - rho.T, zero], [zero, rho]]))


def test_nested_jw_strings_schur_vs_exact_all_regimes():
    """Verify Schur-complement `nested_jw_strings` & `all_interval_zz_correlations` across all pivot regimes."""
    with jax.enable_x64():
        rng = np.random.default_rng(2025)

        # Regime A: Generic complex mixed paired state (rank-2 fast path)
        N = 8
        Gf_gen = _random_fermion_cov(rng, N, complex_val=True, paired=True)
        out = jax.jit(lambda g: strings.nested_jw_strings(g, include_pairing=True, include_zz=True))(Gf_gen)
        P_ref = strings.parity(Gf_gen)
        H_ref = strings.hopping(Gf_gen)
        Pair_ref = strings.pairing(Gf_gen)
        np.testing.assert_allclose(out["parity"], P_ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(out["hopping"], H_ref, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(out["pairing"], Pair_ref, rtol=1e-12, atol=1e-12)

        # Regime B: Half-filled translation-invariant chain where Gamma_{m, l, N+l} == 0 on EVERY site (rank-4 path!)
        N_hf = 10
        Gf_hf = _random_fermion_cov(rng, N_hf, complex_val=True, paired=False)
        Gm_hf = fermions.majorana_covariance(Gf_hf)
        np.testing.assert_allclose(np.diag(np.asarray(Gm_hf)[:N_hf, N_hf:]), 0.0, atol=1e-14)
        out_hf = jax.jit(lambda g: strings.nested_jw_strings(g, include_pairing=True, include_zz=True))(Gf_hf)
        np.testing.assert_allclose(out_hf["parity"], strings.parity(Gf_hf), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(out_hf["hopping"], strings.hopping(Gf_hf), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(out_hf["pairing"], strings.pairing(Gf_hf), rtol=1e-12, atol=1e-12)

        # Regime C: Singular disconnected state (decoupled Bell dimers where 4x4 block can be singular -> fallback!)
        N_s = 8
        Gm_sing = np.zeros((2 * N_s, 2 * N_s), dtype=np.float64)
        # Pair site 0 with site 3 (skipping 1,2), site 1 with site 2, site 4..7 empty/full
        # Build valid skew-symmetric orthogonal Majorana covariance via permutation of dimers
        pairs = [(0, 3), (1, 2), (4, 5), (6, 7)]
        for a_i, b_i in pairs:
            Gm_sing[a_i, b_i] = 1.0
            Gm_sing[b_i, a_i] = -1.0
            Gm_sing[N_s + a_i, N_s + b_i] = 1.0
            Gm_sing[N_s + b_i, N_s + a_i] = -1.0
        Gf_sing = fermions.nambu_covariance(jnp.asarray(Gm_sing))
        np.testing.assert_allclose(fermions.majorana_covariance(Gf_sing), Gm_sing, atol=1e-13)
        out_sing = strings.nested_jw_strings(Gf_sing, include_pairing=True, include_zz=True)
        np.testing.assert_allclose(out_sing["parity"], strings.parity(Gf_sing), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(out_sing["hopping"], strings.hopping(Gf_sing), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(out_sing["pairing"], strings.pairing(Gf_sing), rtol=1e-12, atol=1e-12)

        # Regime D: Batched (3, 2N, 2N) input under jax.jit
        Gf_batch = jnp.stack(
            [
                _random_fermion_cov(rng, N, complex_val=True, paired=True),
                _random_fermion_cov(rng, N, complex_val=True, paired=False),
                Gf_sing,
            ],
            axis=0,
        )
        out_b = jax.jit(lambda g: strings.nested_jw_strings(g, include_pairing=True, include_zz=True))(Gf_batch)
        np.testing.assert_allclose(out_b["hopping"], jax.vmap(strings.hopping)(Gf_batch), rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(out_b["parity"], jax.vmap(strings.parity)(Gf_batch), rtol=1e-12, atol=1e-12)

        # Regime E: reverse-mode gradients agree along physical covariances. (Raw-entry gradients
        # need not: the two evaluations read different triangles of the skew Majorana covariance.)
        W_test = jnp.asarray(rng.normal(size=(6, 6)), dtype=jnp.float64)
        theta0 = jnp.asarray(rng.normal(size=(4, 6, 6)), dtype=jnp.float64)

        def thermal(theta):
            A, B = theta[0] + 1j * theta[1], theta[2] + 1j * theta[3]
            h, delta = 0.5 * (A + A.conj().T), 0.4 * (B - B.T)
            return fermions.thermal_covariance(1.1 * jnp.block([[h, delta], [delta.conj().T, -h.T]]))

        refs = {"hopping": strings.hopping, "pairing": strings.pairing, "parity": strings.parity,
                "zz_string": strings.all_interval_zz_correlations}  # fmt: skip
        for key, ref in refs.items():
            g_fast = jax.grad(
                lambda t: jnp.real(jnp.sum(W_test * strings.nested_jw_strings(thermal(t), include_zz=True)[key]))
            )(theta0)
            g_ref = jax.grad(lambda t: jnp.real(jnp.sum(W_test * ref(thermal(t)))))(theta0)
            assert float(jnp.max(jnp.abs(g_ref))) > 1e-3
            np.testing.assert_allclose(g_fast, g_ref, rtol=1e-10, atol=1e-11)

        # Closed-interval Z strings: Schur sweep == Pfaffian table in every regime
        for Gf in (Gf_gen, Gf_hf, Gf_sing):
            np.testing.assert_allclose(
                strings.nested_jw_strings(Gf, include_zz=True)["zz_string"],
                strings.all_interval_zz_correlations(Gf),
                rtol=1e-12,
                atol=1e-12,
            )
        np.testing.assert_allclose(
            out_b["zz_string"], strings.all_interval_zz_correlations(Gf_batch), rtol=1e-12, atol=1e-12
        )


def test_jw_string_tables_match_exact_spin_chain():
    """Verify every string table against a dense 2^N thermal state of the Jordan-Wigner spin chain."""
    from scipy.linalg import expm

    with jax.enable_x64():
        rng = np.random.default_rng(404)
        N = 4
        A = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
        B = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
        h, delta = 0.5 * (A + A.conj().T), 0.4 * (B - B.T)
        Omega = 0.9 * np.block([[h, delta], [delta.conj().T, -h.T]])
        Gf = fermions.thermal_covariance(jnp.asarray(Omega))

        # sigma^z = 2 n - 1 and sigma^+_l = exp(i pi sum_{k<l} n_k) c_l^dag
        sz, sp, eye2 = np.diag([1.0, -1.0]), np.array([[0.0, 1.0], [0.0, 0.0]]), np.eye(2)

        def site(op, l):
            out = np.eye(1)
            for k in range(N):
                out = np.kron(out, op if k == l else eye2)
            return out

        Z = [site(sz, l) for l in range(N)]
        Sp = [site(sp, l) for l in range(N)]
        chain = lambda ops: np.linalg.multi_dot([np.eye(2**N), np.eye(2**N), *ops])  # noqa: E731
        cdag = [chain([-Z[k] for k in range(l)]) @ Sp[l] for l in range(N)]
        C = [c.conj().T for c in cdag] + cdag
        H = 0.5 * sum(Omega[a, b] * C[a].conj().T @ C[b] for a in range(2 * N) for b in range(2 * N))
        rho = expm(-H)
        rho /= np.trace(rho)
        avg = lambda op: np.trace(rho @ op)  # noqa: E731
        np.testing.assert_allclose(
            Gf, [[avg(C[a] @ C[b].conj().T) for b in range(2 * N)] for a in range(2 * N)], atol=1e-12
        )

        hop, pair, par, zz = (np.zeros((N, N), dtype=np.complex128) for _ in range(4))
        for i in range(N):
            for j in range(N):
                lo, hi = min(i, j), max(i, j)
                hop[i, j] = avg(Sp[i] @ Sp[j].T)
                pair[i, j] = 0.0 if i == j else avg(Sp[i].T @ Sp[j].T)
                par[i, j] = avg(chain([-Z[l] for l in range(lo + 1, hi)]))
                zz[i, j] = avg(chain(Z[lo : hi + 1]))

        out = strings.nested_jw_strings(Gf, include_pairing=True, include_zz=True)
        exact = {"hopping": hop, "pairing": pair, "parity": par, "zz_string": zz}
        tables = {"hopping": strings.hopping, "pairing": strings.pairing, "parity": strings.parity,
                  "zz_string": strings.all_interval_zz_correlations}  # fmt: skip
        for key, ref in exact.items():
            np.testing.assert_allclose(tables[key](Gf), ref, rtol=1e-11, atol=1e-11)
            np.testing.assert_allclose(out[key], ref, rtol=1e-11, atol=1e-11)


def test_ions_domain_wall_rms_option():
    """Verify `ions.domain_wall` backward-compatible default `rms=False` and `rms=True`."""
    with jax.enable_x64():
        pos = jnp.array([-1.5, -0.5, 0.5, 1.5], dtype=jnp.float64)
        n = jnp.array([0.9, 0.7, 0.2, 0.1], dtype=jnp.float64)
        w_sq = ions.domain_wall(n, pos, 0.0)
        w_sq_exp = ions.domain_wall(n, pos, 0.0, rms=False)
        w_rms = ions.domain_wall(n, pos, 0.0, rms=True)
        np.testing.assert_allclose(w_sq, w_sq_exp, rtol=1e-14, atol=1e-14)
        np.testing.assert_allclose(w_rms, jnp.sqrt(w_sq), rtol=1e-14, atol=1e-14)

        # Edge case: zero domain wall (exact step) returns finite value & finite gradient
        n_step = jnp.array([1.0, 1.0, 0.0, 0.0], dtype=jnp.float64)
        assert float(ions.domain_wall(n_step, pos, 0.0, rms=True)) == 0.0
        for profile in (n, n_step):
            g_rms = jax.grad(lambda nv: ions.domain_wall(nv, pos, 0.0, rms=True))(profile)
            assert np.all(np.isfinite(np.asarray(g_rms)))


# ===========================================================================
# 5. NGSED CDW/Gauge/g_q & Boutin–Bauer `perturb_sites` / `spin_flip_pair`
# ===========================================================================


def test_ngsed_staggered_cdw_seed_and_effective_interaction_gauge():
    """Verify staggered CDW multi-start seed and canonical gauges in `effective_interaction`."""
    with jax.enable_x64():
        N = 4
        t_bare = np.zeros((N, N), dtype=np.float64)
        for i in range(N - 1):
            t_bare[i, i + 1] = t_bare[i + 1, i] = 1.0
        backend = ExactMatterBackend.from_sector(N, n_dn=2, n_up=2)

        # Strong-coupling Holstein CDW regime (U=0, g=1.6, omega=1.0)
        st_multi = ngsed.solve_ngsmps_realspace_ground(
            jnp.asarray(t_bare), U=0.0, g_eph=1.6, omega_0=1.0, backend=backend, max_iter=25, multi_start=True
        )
        st_single = ngsed.solve_ngsmps_realspace_ground(
            jnp.asarray(t_bare), U=0.0, g_eph=1.6, omega_0=1.0, backend=backend, max_iter=25, multi_start=False
        )
        assert st_multi.energy <= st_single.energy + 1e-8

        # Canonical gauge checks on effective_interaction
        g_val, om_val = 1.4, 0.8
        W_lf = (g_val / om_val) * jnp.eye(N, dtype=jnp.float64)
        V_loc = ngsed.effective_interaction(W_lf, g_val, om_val, gauge="localized")
        V_zd = ngsed.effective_interaction(W_lf, g_val, om_val, gauge="zero_disp")
        expected_lf = -(2.0 * g_val**2 / om_val) * np.eye(N)
        np.testing.assert_allclose(V_loc, expected_lf, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(V_zd, expected_lf, rtol=1e-13, atol=1e-13)

        # Arbitrary per-row constant shifts leave BOTH gauges strictly invariant
        rng = np.random.default_rng(33)
        N_big = 8
        idx = np.arange(N_big)
        dist = np.minimum(np.abs(idx[:, None] - idx[None, :]), N_big - np.abs(idx[:, None] - idx[None, :]))
        W_base = jnp.asarray((g_val / om_val) * np.exp(-1.2 * dist), dtype=jnp.float64)
        row_shift = jnp.asarray(rng.normal(scale=0.7, size=(N_big, 1)), dtype=jnp.float64)
        W_shifted = W_base + row_shift

        for gauge, pbc in (("localized", False), ("localized", True), ("zero_disp", False)):
            V1 = ngsed.effective_interaction(W_base, g_val, om_val, gauge=gauge, pbc_1d=pbc)
            V2 = ngsed.effective_interaction(W_shifted, g_val, om_val, gauge=gauge, pbc_1d=pbc)
            np.testing.assert_allclose(V1, V2, rtol=1e-12, atol=1e-12)
            # Symmetric matrix
            np.testing.assert_allclose(V1, V1.T, rtol=1e-14, atol=1e-14)

        # Accepts RealSpaceNGSState directly
        V_from_state = ngsed.effective_interaction(st_multi, 1.6, 1.0, gauge="localized")
        V_from_mat = ngsed.effective_interaction(st_multi.weyl.W_x, 1.6, 1.0, gauge="localized")
        np.testing.assert_allclose(V_from_state, V_from_mat, rtol=1e-14, atol=1e-14)


def test_ngsed_momentum_dependent_gq():
    """Verify momentum-dependent `g_q` across ground state, exact ED, observables, and TD-NGSED."""
    with jax.enable_x64():
        # 2x2 periodic lattice (all q are self-conjugate so exact_hubbard_holstein_ed applies!)
        lat = ngsed.PeriodicLattice.square(2, 2)
        N = lat.n_sites
        U, omega, t = 2.0, 1.5, 1.0

        # Uniform vector g_q == scalar g identically
        g_scalar = 0.75
        g_unif = jnp.full((N,), g_scalar, dtype=jnp.float64)
        st_s = ngsed.solve_ngsed_ground(lat, n_up=2, n_dn=2, U=U, omega=omega, g=g_scalar, t=t, max_iter=40, tol=1e-10)
        st_v = ngsed.solve_ngsed_ground(lat, n_up=2, n_dn=2, U=U, omega=omega, g=g_unif, t=t, max_iter=40, tol=1e-10)
        obs_s = ngsed.ngsed_observables(lat, st_s, U=U, omega=omega, g=g_scalar, t=t)
        obs_v = ngsed.ngsed_observables(lat, st_v, U=U, omega=omega, g=g_unif, t=t)
        np.testing.assert_allclose(obs_v["E"], obs_s["E"], rtol=1e-11, atol=1e-11)

        # Non-uniform inversion-even g_q: stronger coupling at q=(pi,pi) than q=0
        g_q = np.full((N,), 0.6, dtype=np.float64)
        g_q[lat.q_idx_zero] = 0.35
        g_q[lat.q_idx_pi] = 1.05
        g_q_j = jnp.asarray(g_q, dtype=jnp.float64)

        st_gq = ngsed.solve_ngsed_ground(lat, n_up=2, n_dn=2, U=U, omega=omega, g=g_q_j, t=t, max_iter=50, tol=1e-10)
        obs_gq = ngsed.ngsed_observables(lat, st_gq, U=U, omega=omega, g=g_q_j, t=t)
        ed_gq = ngsed.exact_hubbard_holstein_ed(lat, n_up=2, n_dn=2, U=U, omega=omega, g=g_q_j, t=t, n_ph_max=6)

        # Variational principle: E_NGSED >= E_ED, and accurate on 2x2
        assert float(obs_gq["E"]) >= float(ed_gq["E"]) - 1e-8
        assert abs(float(obs_gq["E"]) - float(ed_gq["E"])) < 0.25

        # Real-time TD-NGSED with momentum-dependent g_q conserves energy (gl4 & krylov)
        obs_fn = lambda _t, st: ngsed.ngsed_observables(lat, st, U=U, omega=omega, g=g_q_j, t=t)["E"]
        for integ in ("gl4", "krylov"):
            _, _, e_traj = ngsed.evolve_td_ngsed(
                lat, st_gq, U=U, omega=omega, g=g_q_j, t=t, dt=0.02, n_steps=10, observe=obs_fn, integrator=integ
            )
            np.testing.assert_allclose(e_traj, e_traj[0], rtol=1e-7, atol=1e-7)


def test_lcgs_perturb_sites_and_spin_flip_pair():
    """Verify `perturb_sites` exact locality/orthonormality and `spin_flip_pair` escaping RHF saddle."""
    with jax.enable_x64():
        L, K = 8, 4
        rng = np.random.default_rng(55)
        Ud = jnp.asarray(np.linalg.qr(rng.normal(size=(L, K)))[0], dtype=jnp.float64)
        Uu = jnp.asarray(np.linalg.qr(rng.normal(size=(L, K)))[0], dtype=jnp.float64)
        st_spin = SpinSlater(down=Ud, up=Uu)
        st_slater = SlaterKet(orbitals=Ud)
        sites = [0, 1, 2, 3]
        outside, inside = np.arange(4, 8), np.arange(4)
        key = jax.random.PRNGKey(123)

        # 1. perturb_sites on SpinSlater under jit (spin="both", "down", "up", "same")
        p_both = jax.jit(lambda s, k: perturb_sites(s, sites, k, scale=0.4, spin="both"))(st_spin, key)
        np.testing.assert_array_equal(p_both.down[outside], Ud[outside])
        np.testing.assert_array_equal(p_both.up[outside], Uu[outside])
        np.testing.assert_allclose(p_both.down.T @ p_both.down, np.eye(K), atol=1e-14)
        np.testing.assert_allclose(p_both.up.T @ p_both.up, np.eye(K), atol=1e-14)
        assert float(jnp.linalg.norm(p_both.down[inside] - Ud[inside])) > 1e-2

        p_down = perturb_sites(st_spin, slice(0, 4), key, scale=0.4, spin="down")
        np.testing.assert_array_equal(p_down.up, Uu)
        np.testing.assert_array_equal(p_down.down[outside], Ud[outside])

        p_up = perturb_sites(st_spin, sites, key, scale=0.4, spin="up")
        np.testing.assert_array_equal(p_up.down, Ud)
        np.testing.assert_array_equal(p_up.up[outside], Uu[outside])

        # spin="same" applies identical rotation to down and up
        st_eq = SpinSlater(down=Ud, up=Ud)
        p_same = perturb_sites(st_eq, sites, key, scale=0.4, spin="same")
        np.testing.assert_allclose(p_same.down, p_same.up, rtol=1e-14, atol=1e-14)

        # Complex SlaterKet + GaussianSum batching
        Uc = jnp.asarray(np.linalg.qr(rng.normal(size=(L, K)) + 1j * rng.normal(size=(L, K)))[0], dtype=jnp.complex128)
        p_sl = perturb_sites(SlaterKet(orbitals=Uc), sites, key, scale=0.3)
        np.testing.assert_array_equal(p_sl.orbitals[outside], Uc[outside])
        np.testing.assert_allclose(p_sl.orbitals.conj().T @ p_sl.orbitals, np.eye(K), atol=1e-14)
        assert float(jnp.linalg.norm(p_sl.orbitals[inside] - Uc[inside])) > 1e-2

        # Real SlaterKet: the row rotation is orthogonal with a generator of Frobenius norm `scale`
        p_real = perturb_sites(st_slater, sites, key, scale=0.3)
        assert isinstance(p_real, SlaterKet)
        np.testing.assert_array_equal(p_real.orbitals[outside], Ud[outside])
        Q, *_ = np.linalg.lstsq(np.asarray(Ud[inside]).T, np.asarray(p_real.orbitals[inside]).T, rcond=None)
        Q = Q.T
        np.testing.assert_allclose(Q.T @ Q, np.eye(len(sites)), atol=1e-13)
        A_gen = 2.0 * np.linalg.solve(Q + np.eye(len(sites)), Q - np.eye(len(sites)))
        np.testing.assert_allclose(A_gen, -A_gen.T, atol=1e-13)
        np.testing.assert_allclose(np.linalg.norm(A_gen), 0.3, rtol=1e-12)

        # Batched branches of a GaussianSum receive independent rotations; invalid selections raise
        gs_b = perturb_sites(GaussianSum.from_branches(jnp.ones(2), [st_spin, st_spin]), sites, key, scale=0.4)
        np.testing.assert_array_equal(gs_b.branches.down[:, outside], jnp.stack([Ud, Ud])[:, outside])
        np.testing.assert_allclose(gs_b.branches.up.mT @ gs_b.branches.up, np.broadcast_to(np.eye(K), (2, K, K)), atol=1e-14)
        assert float(jnp.linalg.norm(gs_b.branches.down[0] - gs_b.branches.down[1])) > 1e-2
        for bad in ([0, 0, 1], [], [L]):
            with pytest.raises((ValueError, IndexError)):
                perturb_sites(st_spin, bad, key)

        # 2. spin_flip_pair construction & expansion
        gs2 = spin_flip_pair(st_spin)
        assert gs2.n_branches == 2
        np.testing.assert_array_equal(gs2.branch(0).down, Ud)
        np.testing.assert_array_equal(gs2.branch(0).up, Uu)
        np.testing.assert_array_equal(gs2.branch(1).down, Uu)
        np.testing.assert_array_equal(gs2.branch(1).up, Ud)

        gs4 = spin_flip_pair(gs2)
        np.testing.assert_array_equal(gs4.branches.down, jnp.stack([Ud, Uu, Uu, Ud]))
        np.testing.assert_array_equal(gs4.branches.up, jnp.stack([Uu, Ud, Ud, Uu]))
        with pytest.raises(ValueError, match="key"):
            spin_flip_pair(st_spin, target_branches=4)

        gs6 = spin_flip_pair(st_spin, target_branches=6, sites=sites, key=key, scale=0.35)
        assert gs6.n_branches == 6
        # Branch pairs (0,1), (2,3), (4,5) are exact spin-flip partners and preserve rows outside `sites`
        for p_idx in range(3):
            ba, bb_s = gs6.branch(2 * p_idx), gs6.branch(2 * p_idx + 1)
            np.testing.assert_array_equal(ba.down, bb_s.up)
            np.testing.assert_array_equal(ba.up, bb_s.down)
            np.testing.assert_array_equal(ba.down[outside], Ud[outside])
            np.testing.assert_allclose(ba.down.T @ ba.down, np.eye(K), atol=1e-14)

        # 3. Physics check: 6-site SIAM where R=1 RHF is stuck at a saddle point, while spin_flip_pair escapes!
        L_s, K_s = 6, 3
        U_imp, t_hop, u_over_gamma = 2.0, 1.0, 6.0
        t_prime = math.sqrt((U_imp / u_over_gamma) * t_hop)
        t_mat = np.zeros((L_s, L_s), dtype=np.float64)
        t_mat[0, 0] = -0.5 * U_imp
        t_mat[0, 1] = t_mat[1, 0] = -t_prime
        for r in range(2, L_s):
            t_mat[r - 1, r] = t_mat[r, r - 1] = -t_hop
        U_vec = np.zeros((L_s,), dtype=np.float64)
        U_vec[0] = U_imp
        H_siam = Hubbard(jnp.asarray(t_mat), jnp.asarray(U_vec))

        # R=1 spin-symmetric RHF seed
        _, V_rhf = np.linalg.eigh(t_mat)
        U_rhf = jnp.asarray(V_rhf[:, :K_s], dtype=jnp.float64)
        gs_rhf = GaussianSum.from_branches(jnp.array([1.0]), [SpinSlater(U_rhf, U_rhf)])
        sol_rhf = minimize_gaussian_sum(H_siam, gs_rhf, strategy="varpro", max_steps=120, tol=1e-9)

        # Broken-symmetry UHF seed paired via spin_flip_pair -> R=2 singlet strictly below RHF!
        hd, hu = t_mat.copy(), t_mat.copy()
        hd[0, 0] -= 0.6
        hu[0, 0] += 0.6
        uhf_branch = SpinSlater(
            down=jnp.asarray(np.linalg.eigh(hd)[1][:, :K_s], dtype=jnp.float64),
            up=jnp.asarray(np.linalg.eigh(hu)[1][:, :K_s], dtype=jnp.float64),
        )
        gs_pair = spin_flip_pair(uhf_branch)
        sol_pair = BoutinBauer(max_steps=150, tol=1e-9, lr=0.25).minimize_state(H_siam, gs_pair)
        sol_uhf = minimize_gaussian_sum(
            H_siam, GaussianSum.from_branches(jnp.array([1.0]), [uhf_branch]), max_steps=300, tol=1e-9
        )
        # RHF converges to a spin-symmetric stationary point; UHF lowers it; the pair lowers both
        b_rhf = sol_rhf.x.branch(0)
        assert bool(sol_rhf.converged)
        np.testing.assert_allclose(b_rhf.down @ b_rhf.down.T, b_rhf.up @ b_rhf.up.T, atol=1e-10)
        assert float(sol_uhf.value) < float(sol_rhf.value) - 0.02
        assert float(sol_pair.objective) < float(sol_uhf.value) - 0.05
