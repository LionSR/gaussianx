"""Unit tests for reusable 1D and 2D LLP Fermi polaron library (2008.02416 & 2209.10998)."""

import math

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose
from scipy.optimize import linear_sum_assignment

from gaussianx import driver
from gaussianx.gaussian import wick
from gaussianx.models import fermi_polaron as fp
from gaussianx.observable import tangent
from gaussianx.vqs import FermionGaussian


def _random_complex_orbitals(rng: np.random.Generator, n_modes: int, n_occ: int) -> jax.Array:
    A = rng.normal(size=(n_modes, n_occ)) + 1j * rng.normal(size=(n_modes, n_occ))
    Q, _ = np.linalg.qr(A)
    return jnp.asarray(Q, dtype=jnp.complex128)


def test_1d_energy_gradient_and_equations_of_motion():
    """The 1D energy equals its Wick contractions, and its gradient and flows the closed forms."""
    rng = np.random.default_rng(2008)
    H = fp.FermiPolaron1D.ring(N=3, gamma=5.0, M=1.2, lam_mult=2.0, Q=0.8 * math.pi / 2.0)
    Nsp, N = H.n_modes, H.N

    # 1. Exact Wick verification on a random complex Slater state
    X = _random_complex_orbitals(rng, Nsp, N)
    Gamma = X.conj() @ X.T
    state = FermionGaussian.from_density(Gamma)

    E_fg = float(H.energy(state))
    E_gm = float(H.energy(Gamma))
    E_orb = float(H.energy_orbitals(X))
    assert_allclose(E_fg, E_gm, rtol=1e-13, atol=1e-13)
    assert_allclose(E_fg, E_orb, rtol=1e-13, atol=1e-13)

    # Direct Wick contraction of H_Q = sum (k^2/2m delta + g/L) c_k^dag c_k' + (Q - P_f)^2 / (2M)
    k_np = np.asarray(H.k)
    E_wick = 0.5 * float(H.inv_M) * float(H.Q) ** 2
    for i in range(Nsp):
        row_cd_i = np.zeros(2 * Nsp, dtype=np.complex128)
        row_c_i = np.zeros(2 * Nsp, dtype=np.complex128)
        row_cd_i[Nsp + i] = 1.0
        row_c_i[i] = 1.0
        n_i = complex(wick.fermion_moment(state.Gamma_f, jnp.asarray(np.vstack([row_cd_i, row_c_i]))))
        E_wick += (k_np[i] ** 2 / (2.0 * float(H.m)) - float(H.inv_M) * float(H.Q) * k_np[i]) * n_i
        for j in range(Nsp):
            row_cd_j = np.zeros(2 * Nsp, dtype=np.complex128)
            row_c_j = np.zeros(2 * Nsp, dtype=np.complex128)
            row_cd_j[Nsp + j] = 1.0
            row_c_j[j] = 1.0
            c_ij = complex(wick.fermion_moment(state.Gamma_f, jnp.asarray(np.vstack([row_cd_i, row_c_j]))))
            E_wick += (float(H.g) / float(H.L)) * c_ij
            q_ij = complex(
                wick.fermion_moment(
                    state.Gamma_f, jnp.asarray(np.vstack([row_cd_i, row_c_i, row_cd_j, row_c_j]))
                )
            )
            E_wick += 0.5 * float(H.inv_M) * k_np[i] * k_np[j] * q_ij
    assert_allclose(E_fg, E_wick.real, rtol=1e-13, atol=1e-13)
    assert abs(E_wick.imag) < 1e-13

    # 2. Verify h_{kk'} = dE/dGamma_{k'k} via jax.grad on Hermitian density matrices to < 1e-13
    # Parameterize Hermitian Gamma = 0.5*(Z + Z^H) so jax.grad computes exact Hermitian derivative.
    def E_herm(Z):
        Gh = 0.5 * (Z + Z.conj().T)
        return H.energy(Gh)

    # Note: for real f(Z) = Re(sum h_{k'k} Z_{kk'}), jax.grad(f)(Z) = (h^T)^* = h on Hermitian h!
    # Check both via directional JVP against Tr(h dGamma) AND directly on real/complex Gamma!
    h_an = H.hartree_fock(Gamma)
    A_dir = rng.normal(size=(Nsp, Nsp)) + 1j * rng.normal(size=(Nsp, Nsp))
    dG = jnp.asarray(0.5 * (A_dir + A_dir.conj().T), dtype=jnp.complex128)
    _, dE_jvp = jax.jvp(H.energy, (Gamma,), (dG,))
    dE_hf = jnp.sum(h_an * dG.T).real
    assert_allclose(dE_jvp, dE_hf, rtol=1e-13, atol=1e-13)

    grad_Z = jax.grad(E_herm)(Gamma)
    # JAX complex grad satisfies dE = Re sum(grad_Z * dZ); for E = Re sum(h^T dG),
    # grad_Z == h^T == h.conj() on Hermitian h!
    assert_allclose(grad_Z.conj(), h_an, rtol=1e-13, atol=1e-13)

    # 3. Verify FermionGaussian real_time_rhs and imaginary_time_rhs match closed-form EOMs
    rt_fg = state.real_time_rhs(H).density_matrix
    rt_an = H.real_time_rhs(Gamma)
    it_fg = state.imaginary_time_rhs(H).density_matrix
    it_an = H.imaginary_time_rhs(Gamma)
    assert_allclose(rt_fg, rt_an, rtol=1e-13, atol=1e-13)
    assert_allclose(it_fg, it_an, rtol=1e-13, atol=1e-13)


def test_1d_rpa_modes_match_the_linearized_flow():
    """Every RPA frequency of the ground state is one of the dense linearized equations of motion."""
    H = fp.FermiPolaron1D.ring(N=3, gamma=5.0, M=1.2, lam_mult=2.0, Q=0.8 * math.pi / 2.0)
    Nsp, N = H.n_modes, H.N
    sol = fp.solve_1d_polaron(H, tol=1e-13, max_iter=2000)
    assert sol.residual < 1e-12
    assert_allclose(sol.X.T @ sol.X, jnp.eye(N), atol=1e-13)
    lin = tangent.linearize(H, sol.state)
    w_tan = np.sort(np.asarray(lin.modes().frequencies.real))
    w_rpa = fp.rpa_collective_modes_1d(H, sol.Gamma)
    assert len(w_rpa) == (Nsp - N) * N

    def matched_error(omega):
        # The full tangent space also contains particle-number-changing modes.
        cost = np.abs(np.asarray(omega)[:, None] - w_tan[None, :])
        i, j = linear_sum_assignment(cost)
        assert len(i) == len(omega)
        return cost[i, j].max()

    assert matched_error(w_rpa) < 1e-11
    duplicate = np.array(w_rpa, copy=True)
    duplicate[1] = duplicate[0]
    assert matched_error(duplicate) > 1e-3


def test_1d_ramsey_unitarity_energy_and_observables():
    """Verify 1D Ramsey evolution (vs driver.RealTime), unitarity/energy, n_k sum rules, & McGuire BA."""
    H = fp.FermiPolaron1D.ring(N=7, gamma=5.0, M=1.0, lam_mult=3.0, Q=math.pi / 2.0)
    X_fs = H.fermi_sea_orbitals()
    dt = 0.002 * H.t_F
    n_steps = 200
    res = fp.evolve_1d_ramsey(H, X_fs, dt, n_steps, order=4, n_fp=7)
    assert res.unitarity_error < 1e-12
    assert res.energy_drift < 1e-10
    assert abs(res.S[0] - 1.0) < 1e-14

    # Cross-check evolved density matrix against gaussianx.driver.RealTime(H, FermionGaussian)
    st_fs = H.fermi_sea_state()
    st_rt = driver.RealTime(H, st_fs, dt / 2.0).run(2 * n_steps)
    G_orb = res.X_final.conj() @ res.X_final.T
    assert_allclose(G_orb, st_rt.density_matrix, rtol=1e-7, atol=1e-7)

    # Lab-frame momentum distribution sum rules: sum n_k == 1, sum k n_k == Q - P_f
    sol = fp.solve_1d_polaron(H, tol=1e-13)
    k_lab, n_k = fp.momentum_distribution_1d(sol.X, H.k, float(H.Q), float(H.L))
    assert_allclose(np.sum(n_k), 1.0, atol=1e-11)
    assert_allclose(np.sum(k_lab * n_k), float(H.Q) - sol.P_f, atol=1e-10)
    # A missing peak violates normalization even for a symmetric distribution.
    incomplete = np.array(n_k, copy=True)
    incomplete[np.argmax(incomplete)] = 0.0
    assert abs(incomplete.sum() - 1.0) > 1e-3
    # Translating the grid preserves the mass but spoils the first moment.
    spacing = 2.0 * np.pi / float(H.L)
    shifted = np.sum((k_lab + spacing) * n_k) - (float(H.Q) - sol.P_f)
    assert abs(shifted) > 0.9 * spacing
    assert np.min(n_k) > -1e-11

    # Pair correlator normalization: (1/L) int_0^L G2(x) dx == 1
    xs = np.linspace(0.0, float(H.L), 256, endpoint=False)
    g2 = np.asarray(fp.pair_correlator_1d(sol.X, H.k, float(H.L), H.N, jnp.asarray(xs)))
    assert_allclose(np.mean(g2), 1.0, rtol=0, atol=1e-11)
    assert abs(np.mean(g2 * (H.N - 1) / H.N) - 1.0) > 0.1

    # Residue consistency: orbital formula vs dense det formula
    assert_allclose(
        fp.residue(sol.X, X_fs),
        fp.residue(sol.Gamma, H.fermi_sea_density()),
        rtol=1e-13,
        atol=1e-13,
    )

    # Exact McGuire Bethe Ansatz anchors (2008.02416 Figs. 1 & 4)
    assert_allclose(fp.mcguire_1d_dispersion(1.0, +5.0), 0.427765, atol=1e-5)
    assert_allclose(fp.mcguire_1d_dispersion(1.0, -5.0), 0.833862, atol=1e-5)
    assert_allclose(fp.mcguire_1d_dispersion(0.0, +5.0), 0.0, atol=1e-14)
    assert_allclose(fp.mcguire_1d_dispersion(2.0, +5.0), 0.0, atol=1e-14)
    assert_allclose(fp.mcguire_1d_dispersion(0.5, 1e-10), 0.25, atol=1e-6)
    assert_allclose(fp.mcguire_1d_dispersion(1.0, 1e4), 0.0, atol=1e-3)


def test_2d_radial_energy_gradient_bound_state_and_ramsey():
    """Check the radial energy gradient, exact bound state and unitary Ramsey dynamics."""
    rng = np.random.default_rng(2209)
    H = fp.FermiPolaron2DRadial.from_scattering(
        inv_kFa=2.5,
        m_imp=1.0,
        m_b=1.0,
        dp_over_kF=1.0 / 4.0,
        k_lam_over_kF=8.0,
        n_lam=3,
    )

    # 1. Exact 2-body s-wave bound eigenvalue == -E_B
    p_np = np.asarray(H.p)
    c_g = float(H.g) * H.dp / (2.0 * math.pi)
    H0_stat = np.diag(p_np**2 / (2.0 * H.m_r)) + c_g * np.outer(
        np.sqrt(p_np), np.sqrt(p_np)
    )
    e0 = float(np.linalg.eigvalsh(H0_stat)[0])
    assert_allclose(e0, -float(H.E_B), rtol=1e-13, atol=1e-13)
    # The same binding energy cannot solve the secular equation at a different coupling.
    perturbed = H0_stat + 0.01 * c_g * np.outer(np.sqrt(p_np), np.sqrt(p_np))
    assert abs(np.linalg.eigvalsh(perturbed)[0] + float(H.E_B)) > 1e-5

    # 2. Differentiate Eq. (24) of arXiv:2209.10998v1 on Hermitian matrices.
    # This checks the negative inter-channel exchange term in Eq. (21).
    X0 = _random_complex_orbitals(rng, H.n_p, H.N_F + 1)
    Xr = jnp.stack(
        [_random_complex_orbitals(rng, H.n_p, H.N_F) for _ in range(H.n_lam)], axis=0
    )
    G0 = X0.conj() @ X0.T
    Gr = jnp.einsum("nia,nja->nij", Xr.conj(), Xr)
    Gs = jnp.concatenate([Gr[::-1], G0[None], Gr], axis=0)

    # Check the orbital and density-matrix forms of Eq. (24).
    assert_allclose(H.energy_orbitals(X0, Xr), H.energy(Gs), rtol=1e-13, atol=1e-13)

    # Check directional JVP dE_0 == sum_n Tr(H^n (dGamma^n)^T) AND jax.grad on Hermitian parameterization!
    def E_herm_radial(Zs):
        Ghs = 0.5 * (Zs + jnp.swapaxes(Zs.conj(), -1, -2))
        return H.energy(Ghs)

    Hn_an = H.hartree_fock(Gs)
    # JAX complex grad satisfies dE = Re sum(grad * dZ); since E_0 = Re sum(H^n * Gamma^n),
    # jax.grad(E_herm_radial)(Gs) == H^n directly!
    grad_Zs = jax.grad(E_herm_radial)(Gs)
    assert_allclose(grad_Zs, Hn_an, rtol=1e-13, atol=1e-13)

    # Reversing the recoil exchange sign adds twice its magnitude.
    # An interior channel needs no boundary prescription for the Fermi sea.
    k = H.n_lam
    adjacent = Gs[k - 1] + Gs[k + 1]
    opposite = Hn_an[k] + jnp.outer(H.p, H.p) * adjacent.T / H.m_imp
    assert jnp.max(jnp.abs(grad_Zs[k] - opposite)) > 1e-2

    # 3. Verify 2D radial unitary evolution preserves unitarity & energy to < 1e-10 even at x = 4
    H_stiff = H.with_scattering(4.0)
    X0_B, Xr_B = fp.molecular_wavefunction_radial(H_stiff, kind="B", inv_kFa_X=4.0)
    res = fp.evolve_2d_radial_ramsey(
        H_stiff, X0_B, Xr_B, dt=0.005 / H_stiff.E_F, n_steps=80, extra_n0=1, order=4, n_fp=7
    )
    assert res.unitarity_error < 1e-12
    assert res.energy_drift < 1e-10


def test_2d_cartesian_energy_grad_and_rotational_symmetry():
    """Verify 2D Cartesian energy (FermionGaussian vs orbitals), jax.grad == HF, & rotational invariance."""
    rng = np.random.default_rng(10998)
    H = fp.FermiPolaron2DCartesian.box(
        inv_kFa=1.37, m_imp=5.0, dp_over_kF=1.0 / 2.0, k_lam_over_kF=2.5, K0=(0.5, -0.3)
    )
    X = _random_complex_orbitals(rng, H.n_modes, H.N_F)
    Gamma = X.conj() @ X.T
    state = FermionGaussian.from_density(Gamma)

    assert_allclose(H.energy(state), H.energy(Gamma), rtol=1e-13, atol=1e-13)
    assert_allclose(H.energy(state), H.energy_orbitals(X), rtol=1e-13, atol=1e-13)

    def E_herm(Z):
        return H.energy(0.5 * (Z + Z.conj().T))

    assert_allclose(jax.grad(E_herm)(Gamma).conj(), H.hartree_fock(Gamma), rtol=1e-13, atol=1e-13)

    # Check rotational invariance E(K0, 0) == E(0, K0)
    Hx = H.with_params(K0=(0.75, 0.0))
    Hy = H.with_params(K0=(0.0, 0.75))
    sx = fp.solve_2d_cartesian(Hx, tol=1e-11, max_iter=400)
    sy = fp.solve_2d_cartesian(Hy, tol=1e-11, max_iter=400)
    assert_allclose(sx.energy, sy.energy, rtol=1e-11, atol=1e-11)
    assert_allclose(sx.residue, sy.residue, rtol=1e-9, atol=1e-9)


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
