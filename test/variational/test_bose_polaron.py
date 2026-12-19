"""Unit and physics verification tests for `gaussianx.models.bose_polaron` (2108.03175 & 2306.09075)."""

import ast
import math
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx import fock
from gaussianx.gaussian import bosons, overlap
from gaussianx.models import bose_polaron as bp
from gaussianx.operator import BosePolaronRecoil
from gaussianx.vqs import BosonGaussian


def test_no_forbidden_imports_in_bose_polaron():
    """Ensure `src/gaussianx/models/bose_polaron/` stays pure JAX + NumPy."""
    pkg_dir = Path(__file__).resolve().parents[2] / "src" / "gaussianx" / "models" / "bose_polaron"
    py_files = sorted(pkg_dir.glob("*.py"))
    assert py_files, f"No Python modules found under {pkg_dir}"
    forbidden = {"scipy", "netket", "feedforwardtns", "diffrax", "fermix"}
    found = set()
    for path in py_files:
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    found.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                found.add(node.module.split(".")[0])
    assert not (found & forbidden), f"Forbidden imports detected: {found & forbidden}"


def test_spherical_polaron_fields_match_jax_grad():
    """Verify AD `jax.grad(energy)` matches analytic `(eta, (2l+1) E_l, (2l+1) D_l)` to machine precision."""
    with jax.enable_x64():
        grid = bp.SphericalMomentumGrid.piecewise_gauss_legendre(
            cutoff=1.0, breakpoints=(0.0, 1e-3, 1e-2, 0.1, 0.5, 1.0), n_per_segment=4
        )
        assert abs(float(jnp.sum(grid.w)) - 1.0) < 1e-14

        rng = np.random.default_rng(7)
        for n0, a_B in [(0.0, 0.0), (1e-3, 0.05)]:
            model = bp.SphericalBosePolaron.create(6.0 / 133.0, a=-2.3, n0=n0, a_B=a_B, grid=grid, l_max=4)
            Nk = grid.size
            phi = jnp.asarray(rng.normal(scale=0.2, size=Nk))
            A = rng.normal(scale=0.05, size=(5, Nk, Nk))
            B = rng.normal(scale=0.05, size=(5, Nk, Nk))
            G = jnp.asarray(0.5 * (A + np.swapaxes(A, -1, -2)))
            F = jnp.asarray(0.5 * (B + np.swapaxes(B, -1, -2)))

            g_phi, g_G, g_F = jax.grad(model.energy, argnums=(0, 1, 2))(phi, G, F)
            eta, E_mat, D_mat = model.fields(phi, G, F)
            mult = (2.0 * jnp.arange(5, dtype=jnp.float64) + 1.0)[:, None, None]

            np.testing.assert_allclose(0.5 * g_phi, eta, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(g_G / mult, E_mat, rtol=1e-13, atol=1e-13)
            np.testing.assert_allclose(g_F / mult, D_mat, rtol=1e-13, atol=1e-13)


@pytest.mark.slow
def test_cross_check_against_3d_bose_polaron_recoil_and_012_sector():
    """Exact 12-mode octahedral 3-design cross-check vs `BosePolaronRecoil` and `fock.BosonFock(..., total_cutoff=True)`."""
    with jax.enable_x64():
        # 2 radial shells x 6 octahedral unit vectors = 12 3D momentum modes (exact spherical 3-design for l = 0, 1!)
        k_rad = np.array([0.35, 0.85], dtype=np.float64)
        w_rad = np.array([0.5, 0.5], dtype=np.float64)
        grid = bp.SphericalMomentumGrid(k=jnp.asarray(k_rad), w=jnp.asarray(w_rad), cutoff=1.0)
        dirs = np.array(
            [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]],
            dtype=np.float64,
        )  # (6, 3)

        # Orthonormal spherical-wave basis on the 6-vertex octahedron for l=0 (1 mode) and l=1 (3 real Cartesian modes):
        #   e_{0} = (1/sqrt(6)) [1, 1, 1, 1, 1, 1]
        #   e_{1,alpha} = sqrt(3/6) * dirs[:, alpha] = (1/sqrt(2)) * dirs[:, alpha]
        # Note: in plane-wave -> spherical wave: b_k = sum_{lm} (-i)^l Y_{lm}(Omega) b_{klm}, so the l=1 phase (-i)^1
        # flips the sign of F^{(1)} relative to F^{(0)} in real-space Cartesian basis!
        U_ang = np.zeros((6, 4), dtype=np.complex128)
        U_ang[:, 0] = 1.0 / math.sqrt(6.0)
        for alpha in range(3):
            U_ang[:, 1 + alpha] = (-1j) * dirs[:, alpha] / math.sqrt(2.0)
        # Check U_ang^dag U_ang == I_4:
        np.testing.assert_allclose(U_ang.conj().T @ U_ang, np.eye(4), atol=1e-14)

        # Build 12x12 3D momentum grid & BosePolaronRecoil operator at n0=0, a_B=0 (exact vacuum Hamiltonian):
        M_over_m = 6.0 / 133.0
        m = 1.0
        M = M_over_m * m
        mu_r = m * M / (m + M)
        a = -2.5
        model = bp.SphericalBosePolaron.create(M_over_m, a=a, n0=0.0, a_B=0.0, grid=grid, l_max=1, m=m)
        g = float(model.g)

        k_vecs = np.array([kr * d for kr in k_rad for d in dirs], dtype=np.float64)  # (12, 3)
        omega_3d = np.sum(k_vecs**2, axis=1) / (2.0 * mu_r)
        # s-wave contact interaction acts on the normalized l=0 mode per shell:
        # V_{1b} = (g / (2 pi^2)) * |u_s><u_s| where u_s = sqrt(w_r) k_r * e_0(dir)
        u_3d = np.array([math.sqrt(wr) * kr / math.sqrt(6.0) for kr, wr in zip(k_rad, w_rad) for _ in range(6)])
        V_3d = (g / (2.0 * np.pi**2)) * np.outer(u_3d, u_3d)
        W_3d = (k_vecs @ k_vecs.T) / M

        H_3d = BosePolaronRecoil(
            omega=jnp.asarray(omega_3d), V=jnp.asarray(V_3d), W=jnp.asarray(W_3d)
        )

        # Construct a general pure spherical-wave Gaussian state (phi, xi^{(0)}, xi^{(1)}) and map to 12-mode BosonGaussian!
        rng = np.random.default_rng(123)
        phi_s = rng.normal(scale=0.3, size=2)
        A0 = rng.normal(scale=0.15, size=(2, 2)); xi0 = 0.5 * (A0 + A0.T)
        A1 = rng.normal(scale=0.15, size=(2, 2)); xi1 = 0.5 * (A1 + A1.T)
        xi = jnp.asarray(np.stack([xi0, xi1], axis=0))
        G_s, F_s = model.xi_to_GF(xi)

        # Embed into 12-mode plane-wave (rho = <b^dag b>, kap = <b b>, alpha = <b>) via U_full = kron(I_2, U_ang):
        # For real (phi_s, G_s, F_s):
        #   alpha_pw = kron(phi_s, U_ang[:, 0])
        #   rho_pw = <b_j^dag b_i> = sum_{l,a} U_{ia} G^{(l)} U_{ja}^* + alpha_i alpha_j^*
        #   kap_pw = <b_i b_j>     = sum_{l,a} U_{ia} F^{(l)} U_{ja}   + alpha_i alpha_j
        # (Notice U_{ia} * U_{ja} automatically supplies (-i)^2 = -1 on l=1, matching the (-1)^l sign in F!)
        alpha_pw = np.kron(phi_s, U_ang[:, 0])
        G_pw = np.zeros((12, 12), dtype=np.complex128)
        F_pw = np.zeros((12, 12), dtype=np.complex128)
        G_np, F_np = np.asarray(G_s), np.asarray(F_s)
        for r1 in range(2):
            for r2 in range(2):
                blk_G = G_np[0, r1, r2] * np.outer(U_ang[:, 0], U_ang[:, 0].conj())
                blk_F = F_np[0, r1, r2] * np.outer(U_ang[:, 0], U_ang[:, 0])
                for a_idx in range(3):
                    blk_G += G_np[1, r1, r2] * np.outer(U_ang[:, 1 + a_idx], U_ang[:, 1 + a_idx].conj())
                    blk_F += F_np[1, r1, r2] * np.outer(U_ang[:, 1 + a_idx], U_ang[:, 1 + a_idx])
                G_pw[6 * r1 : 6 * (r1 + 1), 6 * r2 : 6 * (r2 + 1)] = blk_G
                F_pw[6 * r1 : 6 * (r1 + 1), 6 * r2 : 6 * (r2 + 1)] = blk_F

        # Note: all G_pw, F_pw, alpha_pw are REAL (since (-i)*(-i) = -1 is real and (-i)*(+i) = +1 is real!)
        assert np.max(np.abs(alpha_pw.imag)) < 1e-15
        assert np.max(np.abs(G_pw.imag)) < 1e-15
        assert np.max(np.abs(F_pw.imag)) < 1e-15
        G_pw = G_pw.real
        F_pw = F_pw.real
        alpha_pw = alpha_pw.real

        Delta_R = jnp.concatenate([2.0 * jnp.asarray(alpha_pw), jnp.zeros(12, dtype=jnp.float64)])
        Gxx = np.eye(12) + 2.0 * G_pw + 2.0 * F_pw
        Gpp = np.eye(12) + 2.0 * G_pw - 2.0 * F_pw
        Gamma_b = jnp.asarray(np.block([[Gxx, np.zeros((12, 12))], [np.zeros((12, 12)), Gpp]]))
        st_3d = BosonGaussian(Delta_R, Gamma_b)

        E_3d = float(H_3d.energy(st_3d))
        E_sph = float(model.energy(jnp.asarray(phi_s), G_s, F_s))
        np.testing.assert_allclose(E_sph, E_3d, rtol=1e-13, atol=1e-13)

        # Cross-check quasiparticle residue Z against gaussianx `gaussian.overlap.amplitude`!
        vac_3d = BosonGaussian.vacuum(12)
        Z_overlap = float(jnp.abs(overlap.amplitude(vac_3d.Delta_R, vac_3d.Gamma_b, st_3d.Delta_R, st_3d.Gamma_b)) ** 2)
        Z_sph_GF = float(model.quasiparticle_residue(jnp.asarray(phi_s), G_s, F_s))
        Z_sph_xi = float(model.quasiparticle_residue_from_xi(jnp.asarray(phi_s), xi))
        np.testing.assert_allclose(Z_sph_GF, Z_overlap, rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(Z_sph_xi, Z_overlap, rtol=1e-13, atol=1e-13)

        # Cross-check exact 2-boson bound-state energy on 12-mode BosonFock(12, 2, total_cutoff=True) vs `efimov_trimer_energy`!
        # Project H_012 onto the exact l <= 1 spherical-wave L=0 2-boson subspace (6-vertex octahedron also contains
        # two l=2 e_g modes, so restricting to l=0,1 isolates the exact l_max=1 truncation!):
        a_strong = -12.0
        model_s = bp.SphericalBosePolaron.create(M_over_m, a=a_strong, n0=0.0, a_B=0.0, grid=grid, l_max=1, m=m)
        V_3d_s = (float(model_s.g) / (2.0 * np.pi**2)) * np.outer(u_3d, u_3d)
        sp_012 = fock.BosonFock(12, 2, total_cutoff=True)
        H_012 = np.asarray(
            fock.to_dense(
                BosePolaronRecoil(
                    omega=jnp.asarray(omega_3d), V=jnp.asarray(V_3d_s), W=jnp.asarray(W_3d)
                ),
                sp_012,
            )
        )
        pairs = sp_012.basis_tuples[13:]
        # Build orthonormal L=0 pair states |r1, r2; l> for l=0,1 (3 symmetric (r1,r2) pairs x 2 l-values = 6 states):
        pair_idx = {p: idx for idx, p in enumerate(pairs)}
        vecs_L0 = []
        for l_ch, cols in [(0, [0]), (1, [1, 2, 3])]:
            for r1 in range(2):
                for r2 in range(r1, 2):
                    # Sum_a U_{6*r1 + d1, col} U_{6*r2 + d2, col} b^\dagger_{6*r1+d1} b^\dagger_{6*r2+d2} |0>
                    vec = np.zeros(len(pairs), dtype=np.complex128)
                    for c_idx in cols:
                        v1 = np.zeros(12, dtype=np.complex128)
                        v2 = np.zeros(12, dtype=np.complex128)
                        v1[6 * r1 : 6 * (r1 + 1)] = U_ang[:, c_idx]
                        v2[6 * r2 : 6 * (r2 + 1)] = U_ang[:, c_idx]
                        for i in range(12):
                            for j in range(12):
                                p_lo, p_hi = (i, j) if i <= j else (j, i)
                                norm_fac = math.sqrt(2.0) if i == j else 1.0
                                vec[pair_idx[(p_lo, p_hi)]] += v1[i] * v2[j] * norm_fac
                    vec /= np.linalg.norm(vec)
                    vecs_L0.append(vec)
        Q_L0 = np.column_stack(vecs_L0)
        np.testing.assert_allclose(Q_L0.conj().T @ Q_L0, np.eye(6), atol=1e-14)
        H_2b_L0 = Q_L0.conj().T @ H_012[13:, 13:] @ Q_L0
        eigs_2b_L0 = np.linalg.eigvalsh(0.5 * (H_2b_L0 + H_2b_L0.conj().T))
        E_3b_stm = bp.efimov_trimer_energy(M_over_m, a_strong, grid, l_max=1, m=m)
        assert E_3b_stm < 0.0
        np.testing.assert_allclose(E_3b_stm, float(eigs_2b_L0[0]), rtol=1e-12, atol=1e-12)


def test_efimov_table_I_all_six_species():
    """Verify exact 3-body Efimov thresholds a_-*Lambda against 2108.03175 Table I across all 6 species."""
    with jax.enable_x64():
        grid = bp.SphericalMomentumGrid.piecewise_gauss_legendre(
            cutoff=1.0,
            breakpoints=(0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 1.0),
            n_per_segment=12,
        )
        table_I = [
            ("168Er", 6.0 / 168.0, -5.20),
            ("133Cs", 6.0 / 133.0, -5.69),
            ("87Rb", 6.0 / 87.0, -6.91),
            ("41K", 6.0 / 41.0, -11.1),
            ("23Na", 6.0 / 23.0, -19.0),
            ("7Li", 6.0 / 7.0, -135.0),
        ]
        for name, ratio, ref in table_I:
            res = bp.efimov_trimer_threshold(ratio, grid, l_max=None)
            rel_err = abs(res["a_minus_Lambda"] - ref) / abs(ref)
            assert rel_err < 0.01, f"{name}: got {res['a_minus_Lambda']:.3f}, expected {ref} (err={rel_err:.4%})"

        # Fundamental lower bound for Li-Cs (2108.03175 Eq. (24)): -pi * 6 / (2 * 133) = -0.07086...
        res_cs = bp.efimov_trimer_threshold(6.0 / 133.0, grid)
        np.testing.assert_allclose(res_cs["a_c_lim"], -math.pi * 6.0 / (2.0 * 133.0), rtol=1e-14)


def test_vacuum_cluster_cooperative_binding_and_purity():
    """Verify fixed-<N> vacuum cluster solver satisfies purity, <N> conservation, and cooperative binding."""
    with jax.enable_x64():
        grid = bp.SphericalMomentumGrid.piecewise_gauss_legendre(
            cutoff=1.0, breakpoints=(0.0, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 1.0), n_per_segment=5
        )
        prev = None
        e_per_n_list = []
        r_list = []
        for target_N in [1.0, 4.0, 16.0]:
            res = bp.solve_vacuum_cluster(6.0 / 133.0, a=-6.0, target_N=target_N, grid=grid, l_max=6, init_xi=prev)
            prev = res["xi"]
            assert res["bound"]
            assert abs(res["N"] - target_N) < 1e-10 * target_N
            # Energy decomposition sums exactly to total:
            np.testing.assert_allclose(
                res["E_kin_bos"] + res["E_kin_imp"] + res["E_int"], res["E"], rtol=1e-13, atol=1e-13
            )
            # Exact purity: (I + 2G)^2 - 4 F^2 == I for every l:
            G, F = res["G"], res["F"]
            eye = np.eye(grid.size)
            for l in range(G.shape[0]):
                Gxx = eye + 2.0 * G[l] + 2.0 * F[l]
                Gpp = eye + 2.0 * G[l] - 2.0 * F[l]
                assert np.max(np.abs(Gxx @ Gpp - eye)) < 1e-11
            e_per_n_list.append(res["E_per_N_in_invM"])
            r_list.append(res["R"])

        # Cooperative binding: E/<N> strictly decreases (more deeply bound) and R shrinks with <N>:
        assert e_per_n_list[0] > e_per_n_list[1] > e_per_n_list[2]
        assert r_list[0] > r_list[1] > r_list[2]


@pytest.mark.slow
def test_bose_polaron_weak_coupling_and_instability():
    """Verify finite-n0 polaron matches mean-field at weak coupling and breaks down near a_- at low density."""
    with jax.enable_x64():
        grid = bp.SphericalMomentumGrid.piecewise_gauss_legendre(
            cutoff=1.0, breakpoints=(0.0, 1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 1.0), n_per_segment=5
        )
        # Weak coupling matches mean-field closely:
        res_w = bp.solve_bose_polaron(6.0 / 133.0, a=-0.5, n0=50.0 ** (-3), a_B=0.1, grid=grid, l_max=6)
        assert res_w["stable"] and res_w["converged"]
        assert abs(res_w["rel_dE"]) < 1e-2
        assert 0.9 < res_w["Z"] < 1.0
        # Verify E_p <= E_MF (variational improvement over coherent state!):
        assert res_w["E_p"] <= res_w["E_MF"] + 1e-12

        # Low-density breakdown approaches a_- = -5.69:
        inst = bp.find_polaron_instability_a(
            6.0 / 133.0, n0=300.0 ** (-3), a_B=0.1, grid=grid, l_max=8, a_start=-5.0, a_min=-6.0, coarse_step=0.1
        )
        assert -5.72 < inst["a_star"] < -5.55


@pytest.mark.slow
def test_landau_bose_polaron_2306_09075():
    """Verify 2306.09075 Sec. 6 Landau model: Fig. 9 U=0 landscape, Fig. 10 regimes, Fig. 11 critical point."""
    with jax.enable_x64():
        # 1. U = 0 landscape (Fig. 9):
        mod0 = bp.LandauBosePolaron.create(6.0 / 133.0, aB_over_LU=0.0, L_U=2.0, sigma_g=1.0)
        np.testing.assert_allclose(float(mod0.a_eff_minus_zero_U), -12.586023, rtol=1e-5)
        n0_9 = 1.25e-5
        xs = jnp.linspace(0.0, 0.7, 701)
        E_m6 = np.asarray(mod0.energy_zero_repulsion(xs, -6.0, n0_9) * mod0.mu_r * (n0_9 ** (-2.0 / 3.0)))
        idx_max = int(np.argmax(E_m6[150:600])) + 150
        assert abs(float(xs[idx_max]) - 0.525) < 0.01
        assert abs(float(E_m6[idx_max]) - 2.69) < 0.02

        # 2. Fig. 10 regimes at LU = 4.5, n0 = 1.25e-5:
        mod_07 = bp.LandauBosePolaron.create(6.0 / 133.0, aB_over_LU=0.7, L_U=4.5, sigma_g=1.0)
        mod_11 = bp.LandauBosePolaron.create(6.0 / 133.0, aB_over_LU=1.1, L_U=4.5, sigma_g=1.0)
        assert mod_07.analyze_landscape(-9.5, n0_9)["is_double_well"]
        assert not mod_11.phase_boundaries(n0_9)["has_first_order"]

        # 3. Fig. 11 critical point at LU = 2.0, n0 = 2.5e-5 (target: aB/LU ~ 0.85, inv_a ~ -0.10):
        cp = bp.LandauBosePolaron.critical_point(6.0 / 133.0, n0=2.5e-5, L_U=2.0, sigma_g=1.0)
        assert 0.83 < cp["aB_over_LU_crit"] < 0.89
        assert -0.105 < cp["inv_a_crit"] < -0.095


def test_critical_cluster_coupling_tends_to_the_trimer_threshold():
    """As <N> -> 0 the squeezed cluster is one boson pair, so a_c tends to the exact three-body a_- linearly in <N>."""
    with jax.enable_x64():
        grid = bp.SphericalMomentumGrid.piecewise_gauss_legendre(
            cutoff=1.0, breakpoints=(0.0, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 1.0), n_per_segment=5
        )
        trimer = bp.efimov_trimer_threshold(6.0 / 133.0, grid, l_max=6)["a_minus_Lambda"]
        a1, xi = bp.vacuum_cluster_critical_a(6.0 / 133.0, 0.02, grid)
        a2, _ = bp.vacuum_cluster_critical_a(6.0 / 133.0, 0.01, grid, init_xi=xi)
        assert a1 > a2 > trimer
        np.testing.assert_allclose(2.0 * a2 - a1, trimer, rtol=0, atol=1e-3)


def test_unfinished_gaussian_polaron_raises():
    """An iteration cap below convergence must not return a state: Z and Delta N are linear in the gradient."""
    with jax.enable_x64():
        model = bp.BeyondBogoliubovBosePolaron.create(6.0 / 133.0, -0.2, 1e-5, 1.5, n_grid=12, l_max=1)
        with pytest.raises(RuntimeError, match="Not converged"):
            model.solve_gaussian(max_iter=5)


def test_unified_numerov_scattering_length_consistency():
    """Verify unified `_numerov.gaussian_scattering_length` matches Born limit and exact reciprocity."""
    # Weak-coupling Born limit for u'' = alpha exp(-x^2) u: a / L = (sqrt(pi) / 4) * alpha + O(alpha^2).
    mU_small = np.array([1e-5, 1e-4])
    a_born = bp._aB_over_LU_numerov(mU_small)
    np.testing.assert_allclose(a_born, (math.sqrt(math.pi) / 4.0) * (0.5 * mU_small), rtol=1e-4)

    # Exact reciprocity between repulsive `a / L` and inverse `L / a` at matching parameters:
    alphas = np.array([0.2, 1.5, 8.0])
    a_over_L = bp._aB_over_LU_numerov(2.0 * alphas, xmax=7.0, nsteps=500)
    L_over_a = bp._inv_a_over_Lg_numerov(alphas, xmax=7.0, nsteps=500)
    np.testing.assert_allclose(a_over_L * L_over_a, 1.0, rtol=1e-14, atol=1e-14)

    # Round-trip calibration for attractive `gaussian_attraction_mug` & repulsive `gaussian_repulsion_mU`:
    for inv_a in (-1.5, 0.0, 0.8):
        mug = bp.gaussian_attraction_mug(inv_a)
        np.testing.assert_allclose(bp._inv_a_over_Lg_numerov(np.array([mug]))[0], inv_a, atol=1e-4)
    for aB in (0.1, 0.5, 1.0):
        mU = bp.gaussian_repulsion_mU(aB)
        np.testing.assert_allclose(bp._aB_over_LU_numerov(np.array([mU]))[0], aB, atol=1e-4)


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
