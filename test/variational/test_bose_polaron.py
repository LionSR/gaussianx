"""Bose polarons, clusters and trimers of `gaussianx.models.bose_polaron` (2108.03175 and 2306.09075)."""

from copy import replace
from functools import partial
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx import fock
from gaussianx.gaussian import bosons, overlap
from gaussianx.models import bose_polaron as bp
from gaussianx.models.bose_polaron import gaussian_scattering_length
from gaussianx.models.bose_polaron._gaussian_states import numbers
from gaussianx.operator import BosePolaronRecoil
from gaussianx.quadrature import QuadratureGrid
from gaussianx.results import NotConverged
from gaussianx.vqs import BosonGaussian


def test_spherical_polaron_at_finite_density():
    """The contact energy is g times the density at the impurity, and mean field solves the coherent state."""
    with jax.enable_x64():
        grid = bp.SphericalMomentumGrid.piecewise_gauss_legendre(
            breakpoints=(0.0, 1e-3, 1e-2, 0.1, 0.5, 1.0), n_per_segment=4
        )
        n0 = 1e-3
        model = bp.SphericalBosePolaron(6.0 / 133.0, -2.3, n0, 0.05, grid, l_max=1)
        rng = np.random.default_rng(7)
        phi = rng.normal(scale=0.2, size=grid.size)
        G, F = (0.5 * (A + np.swapaxes(A, -1, -2)) for A in rng.normal(scale=0.05, size=(2, 2, grid.size, grid.size)))

        # The field at the impurity is sqrt(n0) + sum_i c_i a_i, with a_i = [(W + 1/W) b_i + (W - 1/W) b_i^dag] / 2.
        k = np.asarray(grid.k)
        c = np.sqrt(grid.w) * k / (math.sqrt(2.0) * math.pi)
        W = np.sqrt(k**2 / (2.0 * model.m * model.omega_k))
        up, down = np.outer(c * W, c * W), np.outer(c / W, c / W)
        density = (math.sqrt(n0) + (c * W) @ phi) ** 2 + np.sum((up + down) / 2 * G[0] + (up - down) / 2 * F[0])
        parts = model.energy_components(jnp.asarray(phi), jnp.asarray(G), jnp.asarray(F))
        np.testing.assert_allclose(parts["E_int"], model.g * density, rtol=1e-13)

        mean_field, none = model.mean_field(), jnp.zeros((2, grid.size, grid.size))
        energy, force = jax.value_and_grad(model.energy)(mean_field["phi"], none, none)
        np.testing.assert_allclose(energy, mean_field["E"], rtol=1e-13)
        attraction = jax.grad(model.energy)(0.0 * mean_field["phi"], none, none)
        np.testing.assert_allclose(force, 0.0, atol=1e-13 * np.max(np.abs(attraction)))


def test_cross_check_against_3d_bose_polaron_recoil_and_012_sector():
    """Check with 12 modes on an octahedral 3-design against `BosePolaronRecoil` and `fock.BosonFock`."""
    with jax.enable_x64():
        # 2 radial shells x 6 octahedral unit vectors = 12 3D momentum modes (exact spherical 3-design for l = 0, 1)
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
        # flips the sign of F^{(1)} relative to F^{(0)} in real-space Cartesian basis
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
        model = bp.SphericalBosePolaron(M_over_m, a, grid=grid, l_max=1, m=m)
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

        # A pure Gaussian state (phi, eta^{(0)}, eta^{(1)}) in spherical waves, mapped to a `BosonGaussian` of 12 modes
        rng = np.random.default_rng(123)
        phi_s = rng.normal(scale=0.3, size=2)
        A = rng.normal(scale=0.15, size=(2, 2, 2))
        eta = jnp.asarray(0.5 * (A + np.swapaxes(A, 1, 2)))
        G_s, F_s = bosons.pure_squeezing_gf(eta)

        # Embed into 12-mode plane-wave (rho = <b^dag b>, kap = <b b>, alpha = <b>) via U_full = kron(I_2, U_ang):
        # For real (phi_s, G_s, F_s):
        #   alpha_pw = kron(phi_s, U_ang[:, 0])
        #   rho_pw = <b_j^dag b_i> = sum_{l,a} U_{ia} G^{(l)} U_{ja}^* + alpha_i alpha_j^*
        #   kap_pw = <b_i b_j>     = sum_{l,a} U_{ia} F^{(l)} U_{ja}   + alpha_i alpha_j
        # (Notice U_{ia} * U_{ja} automatically supplies (-i)^2 = -1 on l=1, matching the (-1)^l sign in F)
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

        # Note: all G_pw, F_pw, alpha_pw are real (since (-i)*(-i) = -1 is real and (-i)*(+i) = +1 is real)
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

        # Cross-check quasiparticle residue Z against gaussianx `gaussian.overlap.amplitude`
        vac_3d = BosonGaussian.vacuum(12)
        Z_overlap = float(jnp.abs(overlap.amplitude(vac_3d.Delta_R, vac_3d.Gamma_b, st_3d.Delta_R, st_3d.Gamma_b)) ** 2)
        N, Z = numbers(jnp.asarray(phi_s), eta)
        np.testing.assert_allclose(Z, Z_overlap, rtol=1e-13)
        np.testing.assert_allclose(N, alpha_pw @ alpha_pw + np.trace(G_pw), rtol=1e-13)

        # Exact bound state of two bosons in `BosonFock(12, 2, total_cutoff=True)` against `efimov_trimer_energy`
        # Project H_012 onto the exact l <= 1 spherical-wave L=0 2-boson subspace (6-vertex octahedron also contains
        # two l=2 e_g modes, so restricting to l=0,1 isolates the exact l_max=1 truncation):
        a_strong = -12.0
        model_s = replace(model, a=a_strong)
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
    """Thresholds of the trimer against `2108.03175` Table I."""
    table = {168: -5.20, 133: -5.69, 87: -6.91, 41: -11.1, 23: -19.0, 7: -135.0}  # Li-6 in Er, Cs, Rb, K, Na and Li-7
    with jax.enable_x64():
        found = [bp.efimov_trimer_threshold(6.0 / mass) for mass in table]
    np.testing.assert_allclose(found, list(table.values()), rtol=0.01)


def test_vacuum_clusters_bind_cooperatively():
    """More bosons bind each other more strongly and closer to the impurity, and E changes with the coupling as g B."""
    with jax.enable_x64():
        grid = bp.SphericalMomentumGrid.piecewise_gauss_legendre(
            breakpoints=(0.0, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 1.0), n_per_segment=5
        )
        energies, radii = [], []
        for N in (1.0, 4.0, 16.0):
            found = bp.solve_vacuum_cluster(6.0 / 133.0, -6.0, N, grid)
            np.testing.assert_allclose(numbers(jnp.zeros(grid.size), found.value)[0], N, rtol=1e-10)
            parts = [found.aux[f"E_{part}"] for part in ("kin_bos", "kin_imp", "int")]
            np.testing.assert_allclose(sum(parts), found.objective)
            energies.append(found.objective / N)
            radii.append(found.aux["R"])
        assert energies[0] > energies[1] > energies[2]
        assert radii[0] > radii[1] > radii[2]

        lengths = (-6.03, -5.97)
        stronger, weaker = (bp.solve_vacuum_cluster(6.0 / 133.0, a, 16.0, grid).objective for a in lengths)
        couplings = [bp.SphericalBosePolaron(6.0 / 133.0, a, grid=grid).g for a in lengths]
        density = found.aux["E_int"] / bp.SphericalBosePolaron(6.0 / 133.0, -6.0, grid=grid).g
        np.testing.assert_allclose((stronger - weaker) / (couplings[0] - couplings[1]), density, rtol=1e-4)
        with pytest.raises(ValueError, match="binds"):
            bp.solve_vacuum_cluster(6.0 / 133.0, -1.0, 1.0, grid)


def test_critical_cluster_coupling_tends_to_the_trimer_threshold():
    """As <N> -> 0 the squeezed cluster is one boson pair, so a_c tends to the exact three-body a_- linearly in <N>."""
    with jax.enable_x64():
        grid = bp.SphericalMomentumGrid.piecewise_gauss_legendre(
            breakpoints=(0.0, 1e-4, 1e-3, 1e-2, 0.05, 0.2, 0.5, 1.0), n_per_segment=5
        )
        trimer = bp.efimov_trimer_threshold(6.0 / 133.0, grid, l_max=6)
        a1, a2 = (bp.vacuum_cluster_critical_a(6.0 / 133.0, N, grid)[0] for N in (0.02, 0.01))
        assert a1 > a2 > trimer
        np.testing.assert_allclose(2.0 * a2 - a1, trimer, rtol=0, atol=1e-3)


def test_contact_polaron_from_weak_coupling_to_its_breakdown():
    """Close to mean field at a weak attraction, and stable up to about the threshold of the trimer in a dilute gas."""
    with jax.enable_x64():
        grid = bp.SphericalMomentumGrid.piecewise_gauss_legendre(n_per_segment=3)
        weak = bp.solve_bose_polaron(6.0 / 133.0, -0.5, 50.0**-3, 0.1, grid, l_max=4)
        mean_field = bp.SphericalBosePolaron(6.0 / 133.0, -0.5, 50.0**-3, 0.1, grid).mean_field()
        assert weak.converged and 0.9 < weak.aux["Z"] < 1.0
        assert 1.0 < weak.objective / mean_field["E"] < 1.01

        dilute = 300.0**-3
        curve = bp.SphericalBosePolaron(6.0 / 133.0, -1.0, dilute, 0.1, grid, l_max=4).stationary_states().checked()
        polaron = bp.stable_branches(**curve.aux)[0]
        breakdown = 1.0 / polaron.end["inv_a"]
        assert 0.97 < breakdown / bp.efimov_trimer_threshold(6.0 / 133.0, grid, l_max=4) < 1.0
        solve = partial(bp.solve_bose_polaron, 6.0 / 133.0, n0=dilute, a_B=0.1, grid=grid, l_max=4)
        before, after = solve(0.99 * breakdown), solve(1.01 * breakdown)
        np.testing.assert_allclose(before.objective, polaron(1.0 / (0.99 * breakdown))["E"], rtol=1e-5)
        assert before.converged and not after.converged and math.isnan(after.objective)


def test_branches_of_a_cubic_curve():
    """x^3 - x turns at x = -+1/sqrt(3), and x^3 + x/10 rises everywhere, with the smallest slope at x = 0."""
    x = np.linspace(-1.9, 2.0, 61)
    turning = 1.0 / math.sqrt(3.0)
    polaron, cluster = bp.stable_branches(np.exp(x), x**3 - x, position=x, E=-x)
    np.testing.assert_allclose([polaron.end["position"], cluster.start["position"]], [-turning, turning], atol=1e-3)
    extrema = [polaron.end["inv_a"], cluster.start["inv_a"]]
    np.testing.assert_allclose(extrema, [2 * turning / 3, -2 * turning / 3], atol=1e-6)
    root = polaron(np.array([-1.0, 0.0, 0.5]))
    np.testing.assert_allclose(root["position"][:2], [np.roots([1, 0, -1, 1])[0].real, -1.0], atol=1e-6)
    assert math.isnan(root["position"][2]) and math.isnan(root["E"][2])
    np.testing.assert_allclose(bp.smallest_slope(np.exp(x), x**3 - x), (-1.0, 0.0), atol=1e-6)
    # With the energies +-x of both branches, they cross where the polaron is as far from zero as the cluster.
    polaron, cluster = bp.stable_branches(np.exp(x), x**3 - x, E=x**2)
    np.testing.assert_allclose(bp.first_order_point(polaron, cluster), 0.0, atol=1e-6)

    (smooth,) = bp.stable_branches(np.exp(x), x**3 + 0.1 * x)
    np.testing.assert_allclose([smooth.start["inv_a"], smooth.end["inv_a"]], x[[0, -1]] ** 3 + 0.1 * x[[0, -1]])
    np.testing.assert_allclose(bp.smallest_slope(np.exp(x), x**3 + 0.1 * x), (0.1, 0.0), atol=1e-6)


def test_finite_range_polaron_and_cluster_are_minima_on_the_curve():
    """Along the curve dE = B dg. A search at a fixed 1/a finds the polaron up to its end, and the cluster behind it."""
    from scipy.interpolate import CubicSpline

    with jax.enable_x64():
        model = bp.BeyondBogoliubovBosePolaron.create(6.0 / 133.0, 0.0, 1e-5, 1.5, n_grid=14, l_max=1)
        curve = model.stationary_states(0.1).checked()
        density, E = curve.aux["density"], curve.aux["E"]
        polaron, cluster = bp.stable_branches(**curve.aux)
        g = bp.gaussian_attraction_mug(curve.aux["inv_a"] * model.L_g) / model.mu_r
        x = np.log(density)
        slope_E, slope_g = (CubicSpline(x, y).derivative()(x) for y in (E, g))
        smooth = slice(5, np.searchsorted(density, polaron.end["density"]))
        np.testing.assert_allclose(slope_E[smooth], (density * slope_g)[smooth], rtol=1e-3, atol=1e-3 * E.std())

        last = np.searchsorted(density, polaron.end["density"]) - 3
        start = jax.tree.map(lambda states: states[last], curve.value)
        for shift, branch in ((-1e-3, polaron), (1e-3, cluster)):
            inv_a = polaron.end["inv_a"] + shift
            found = model.with_params(inv_a_IB=inv_a).solve_gaussian(init=start)
            on_curve = branch(inv_a)
            np.testing.assert_allclose(found.objective, on_curve["E"], rtol=1e-2)
            np.testing.assert_allclose(found.aux["N_ex"], on_curve["N_ex"], rtol=1e-2)

        transition = bp.first_order_point(polaron, cluster)
        assert cluster.start["inv_a"] < transition < polaron.end["inv_a"]
        with pytest.raises(ValueError, match="condensate"):
            model.with_params(n0=0.0).stationary_states(0.1)


def _minima(model, a_eff, n0):
    """Local minima of the Landau energy on a fine grid, without the curve of stationary states."""
    phi = jnp.linspace(0.0, 8.0, 80_001)
    E = np.asarray(model.energy(phi, a_eff, n0))
    return E[1:-1][(E[1:-1] < E[:-2]) & (E[1:-1] < E[2:])]


def test_landau_bose_polaron_2306_09075():
    """Barrier of Fig. 9, and polaron and cluster of Figs. 10 and 11 against the minima of the energy itself."""
    with jax.enable_x64():
        free = bp.LandauBosePolaron(6.0 / 133.0)
        np.testing.assert_allclose(free.a_eff_minus, -12.586023, rtol=1e-6)
        phi, n0 = jnp.linspace(0.15, 0.7, 5501), 1.25e-5
        E = np.asarray(free.energy_zero_repulsion(phi, -6.0, n0)) * free.mu_r * n0 ** (-2.0 / 3.0)
        np.testing.assert_allclose([phi[E.argmax()], E.max()], [0.525, 2.69], atol=0.01)
        assert math.isnan(bp.LandauBosePolaron(6.0 / 133.0, 1.1, 4.5).phase_boundaries(n0)["inv_a_instability"])

        n0 = 2.5e-5
        critical, inv_a = free.critical_point(n0)
        np.testing.assert_allclose([critical, inv_a], [0.8687, -0.0990], atol=1e-4)
        model = replace(free, aB_over_LU=0.95 * critical)
        found = model.phase_boundaries(n0)
        polaron, cluster = _minima(model, 1.0 / found["inv_a_first_order"], n0)
        np.testing.assert_allclose(polaron, cluster, rtol=1e-6)
        assert len(_minima(model, 1.0 / (found["inv_a_instability"] - 1e-5), n0)) == 2
        assert len(_minima(model, 1.0 / (found["inv_a_instability"] + 1e-5), n0)) == 1
        beyond = replace(free, aB_over_LU=1.02 * critical)
        assert all(len(_minima(beyond, 1.0 / inv_a, n0)) == 1 for inv_a in np.linspace(-0.11, -0.09, 21))

        # An immobile impurity mediates no attraction between the bosons, so there is no transition.
        assert replace(free, M_over_m=math.inf).critical_point(n0)[0] == 0.0
        with pytest.raises(ValueError, match="does not hold"):
            replace(free, aB_over_LU=0.9).phase_boundaries(1e-7)


def test_unfinished_beyond_bogoliubov_runs_raise():
    """A cap below convergence must not return a state: Z and Delta N are linear in the gradient."""
    with jax.enable_x64():
        model = bp.BeyondBogoliubovBosePolaron.create(6.0 / 133.0, -0.2, 1e-5, 1.5, n_grid=12, l_max=1)
        finished = model.solve_gaussian()
        with pytest.raises(NotConverged) as error:
            model.solve_gaussian(max_steps=5)
        assert error.value.result.objective > finished.objective
        with pytest.raises(NotConverged):
            model.solve_double_excitation(max_steps=20)


def test_unified_numerov_scattering_length_consistency():
    """Verify unified `_numerov.gaussian_scattering_length` matches Born limit and exact reciprocity."""
    # Weak-coupling Born limit for u'' = alpha exp(-x^2) u: a / L = (sqrt(pi) / 4) * alpha + O(alpha^2).
    mU_small = np.array([1e-5, 1e-4])
    a_born = gaussian_scattering_length(0.5 * mU_small)
    np.testing.assert_allclose(a_born, (math.sqrt(math.pi) / 4.0) * (0.5 * mU_small), rtol=1e-4)

    # Exact reciprocity between repulsive `a / L` and inverse `L / a` at matching parameters:
    alphas = np.array([0.2, 1.5, 8.0])
    a_over_L = gaussian_scattering_length(alphas, xmax=7.0, nsteps=500)
    L_over_a = gaussian_scattering_length(alphas, xmax=7.0, nsteps=500, inverse=True)
    np.testing.assert_allclose(a_over_L * L_over_a, 1.0, rtol=1e-14, atol=1e-14)

    # Round-trip calibration for attractive `gaussian_attraction_mug` & repulsive `gaussian_repulsion_mU`:
    for inv_a in (-1.5, 0.0, 0.8):
        mug = bp.gaussian_attraction_mug(inv_a)
        found = gaussian_scattering_length(np.array([mug]), xmax=7.0, nsteps=500, inverse=True)
        np.testing.assert_allclose(found, inv_a, atol=1e-4)
    for aB in (0.1, 0.5, 1.0):
        mU = bp.gaussian_repulsion_mU(aB)
        found = gaussian_scattering_length(np.array([0.5 * mU]), xmax=6.5, nsteps=400)
        np.testing.assert_allclose(found, aB, atol=1e-4)
    # Outside of the tables there is no coupling.
    for coupling, lengths in ((bp.gaussian_attraction_mug, 10.0), (bp.gaussian_repulsion_mU, np.array([0.1, -0.1]))):
        with pytest.raises(ValueError, match="must lie between"):
            coupling(lengths)


def test_with_params_keeps_the_matrix_elements():
    """A model with changed couplings equals a new one on the same grids, and other changes are refused."""
    with jax.enable_x64():
        grids = {"l_max": 1, "n_grid": 12, "r_grid": QuadratureGrid.gauss_legendre(60, 0.0, 40.0)}
        model = bp.BeyondBogoliubovBosePolaron.create(1.0, -1.0 / 3.0, 1e-4, 0.3, **grids)
        changed = model.with_params(M_over_m=0.5, inv_a_IB=-0.2, a_B=0.4, n0=2e-4)
        new = bp.BeyondBogoliubovBosePolaron.create(0.5, -0.2, 2e-4, 0.4, **grids)
        assert changed.grid is model.grid and changed.kernels is model.kernels
        np.testing.assert_allclose(changed.solve_coherent().objective, new.solve_coherent().objective, rtol=1e-13)
        with pytest.raises(TypeError):
            model.with_params(l_max=2)


def test_beyond_bogoliubov_ideal_gas_with_an_immobile_impurity():
    """Free bosons in a fixed potential: E = 2 pi a n0 / mu_r, and a bound state is filled freely."""
    with jax.enable_x64():
        n0, inv_a = 1e-5, -1.5
        model = bp.BeyondBogoliubovBosePolaron.create(math.inf, inv_a, n0, 0.0, l_max=1)
        coherent = model.solve_coherent()
        np.testing.assert_allclose(coherent.objective, 2.0 * math.pi * n0 / inv_a, rtol=1e-4)
        np.testing.assert_allclose(model.solve_gaussian().objective, coherent.objective, rtol=1e-9)
        # At most two excited bosons miss a little of the product state.
        ratio = model.solve_double_excitation().objective / coherent.objective
        assert 1.0 - 1e-3 < ratio < 1.0

        # Two bosons have twice the energy of one, bound or not, and also if the search starts from one boson.
        for inv_a, grid in ((0.3, {"l_max": 1}), (-1.0, {"l_max": 0, "n_grid": 5})):
            model = bp.BeyondBogoliubovBosePolaron.create(math.inf, inv_a, 0.0, 0.0, **grid)
            single = model.solve_double_excitation(sector="single")
            pair = model.solve_double_excitation(sector="pair", init=single.value)
            np.testing.assert_allclose(pair.objective, 2.0 * single.objective, rtol=1e-9)


def test_beyond_bogoliubov_dimer_against_finite_differences():
    """Binding energy of the impurity and one boson from the radial Schroedinger equation on a fine grid."""
    from scipy.linalg import eigh_tridiagonal

    with jax.enable_x64():
        model = bp.BeyondBogoliubovBosePolaron.create(6.0 / 133.0, 0.3, 0.0, 1.5, l_max=0)
        r, step = np.linspace(0.0, 60.0, 12_001, retstep=True)
        kinetic = 0.5 / (model.mu_r * step**2)
        diagonal = 2.0 * kinetic + 0.5 * model.g * np.exp(-(r[1:-1] ** 2))
        levels, _ = eigh_tridiagonal(diagonal, np.full(r.size - 3, -kinetic), select="i", select_range=(0, 0))
        np.testing.assert_allclose(model.solve_double_excitation(sector="single").objective, levels[0], rtol=1e-4)


def test_beyond_bogoliubov_extra_bosons_follow_from_the_energy():
    """Delta N = -dE / dmu at fixed impurity, for the coherent states whose condensate obeys the same coupling."""
    with jax.enable_x64():
        n0 = 1e-5
        model = bp.BeyondBogoliubovBosePolaron.create(6.0 / 133.0, -0.3, n0, 1.5, n_grid=36, l_max=1)
        for mode, coupling in (("CS1", model.U_B), ("CS3", model.U)):
            shifted = [model.with_params(n0=n0 * (1.0 + s)).solve_coherent(mode=mode).objective for s in (0.01, -0.01)]
            dmu = 0.02 * n0 * 0.5 * math.pi**1.5 * model.L_U * coupling
            extra = model.solve_coherent(mode=mode).aux["Delta_N"]
            np.testing.assert_allclose(extra, -(shifted[0] - shifted[1]) / dmu, rtol=5e-3)


def test_beyond_bogoliubov_gaussian_states_are_variational():
    """Squeezing lowers the energy of a coherent state, and a displacement that of a squeezed cluster in vacuum."""
    with jax.enable_x64():
        model = bp.BeyondBogoliubovBosePolaron.create(6.0 / 133.0, -0.2, 1e-5, 1.5, n_grid=14, l_max=1)
        for mode, coherent in (("GS", "CS2"), ("GSU", "CS3")):
            assert model.solve_gaussian(mode=mode).objective < model.solve_coherent(mode=coherent).objective
        with pytest.raises(ValueError):
            model.solve_gaussian(mode="CS1")

        vacuum = bp.BeyondBogoliubovBosePolaron.create(6.0 / 133.0, 0.0, 0.0, 1.5, n_grid=16, l_max=1)
        cluster = vacuum.solve_gaussian()
        phi, eta = cluster.value
        np.testing.assert_allclose(vacuum.solve_gaussian(init=(-phi, eta)).objective, cluster.objective, rtol=1e-9)
        squeezed = vacuum.solve_gaussian(init=(0.0 * phi, eta))
        assert not np.any(squeezed.value[0]) and squeezed.aux["Z"] < 1.0
        assert cluster.objective < squeezed.objective < 0.0


def test_beyond_bogoliubov_density_converges_exponentially():
    """exp(-s k^2 / 2) is the transform of s^(-3/2) exp(-r^2 / 2s), also beyond the inverse spacing of the grid."""
    with jax.enable_x64():
        s, n0 = 0.75, 0.01
        r = np.array([0.0, 0.3, 1.0, 2.5, 5.0, 9.0, 20.0, 40.0])
        errors = []
        for n_grid in (12, 24, 36):
            model = bp.BeyondBogoliubovBosePolaron.create(1.0, -0.4, n0, 0.02, l_max=1, n_grid=n_grid)
            k, w = model.grid.k, model.grid.w
            mean = jnp.sqrt(w) * k * jnp.exp(-0.5 * s * k**2)
            empty = jnp.zeros((2, n_grid, n_grid))
            density, dN_dR = model.radial_density(r, mean, empty)
            field = np.sqrt(density) - math.sqrt(n0)
            errors.append(np.abs(math.sqrt(4.0 * math.pi) * field - s**-1.5 * np.exp(-0.5 * r**2 / s)).max())
        assert errors[0] < 0.05 and errors[1] < errors[0] / 100.0 and errors[2] < 1e-5
        np.testing.assert_allclose(dN_dR, 4.0 * math.pi * r**2 * (density - n0))
        # The same orbital without a fixed phase does not interfere with the condensate.
        incoherent, _ = model.radial_density(r, 0.0 * mean, empty.at[0].set(jnp.outer(mean, mean)))
        np.testing.assert_allclose(incoherent, n0 + field**2, rtol=1e-12)
