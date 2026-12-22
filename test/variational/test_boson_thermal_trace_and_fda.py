"""Tests for Layer-0 `metaplectic_thermal_trace` and Layer-3 `observable.boson_fda`."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.special import zeta

from gaussianx.gaussian import boson_twist, bosons, metaplectic
from gaussianx.observable import boson_fda, fermion_fda


def _fock_annihilation(dim: int) -> np.ndarray:
    a = np.zeros((dim, dim), dtype=np.complex128)
    for n in range(1, dim):
        a[n - 1, n] = math.sqrt(n)
    return a


def _fock_quadratures(dims: tuple[int, ...]) -> list[np.ndarray]:
    """Return blocked (x_0, ..., x_{N-1}, p_0, ..., p_{N-1}) matrices in Fock space."""
    xs, ps = [], []
    for k, d in enumerate(dims):
        a = _fock_annihilation(d)
        xk = a + a.conj().T
        pk = 1j * (a.conj().T - a)
        mat_x = np.array([[1.0]], dtype=np.complex128)
        mat_p = np.array([[1.0]], dtype=np.complex128)
        for j, dj in enumerate(dims):
            mat_x = np.kron(mat_x, xk if j == k else np.eye(dj))
            mat_p = np.kron(mat_p, pk if j == k else np.eye(dj))
        xs.append(mat_x)
        ps.append(mat_p)
    return xs + ps


def _fock_expm(mat: np.ndarray) -> np.ndarray:
    if np.allclose(mat, -mat.conj().T):
        evals, evecs = np.linalg.eigh(-1j * mat)
        return (evecs * np.exp(1j * evals)) @ evecs.conj().T
    from scipy.linalg import expm

    return expm(mat)


def _fock_quadratic_hamiltonian(
    R: list[np.ndarray],
    h_quad: np.ndarray,
    d_lin: np.ndarray,
    c: float = 0.0,
) -> np.ndarray:
    dim = R[0].shape[0]
    H = c * np.eye(dim, dtype=np.complex128)
    n2 = len(R)
    for a in range(n2):
        if abs(d_lin[a]) > 0:
            H = H + d_lin[a] * R[a]
        for b in range(n2):
            if abs(h_quad[a, b]) > 0:
                H = H + 0.25 * h_quad[a, b] * (R[a] @ R[b])
    return 0.5 * (H + H.conj().T)


def _fock_thermal_gaussian_rho(
    R: list[np.ndarray],
    Delta_R: np.ndarray,
    Omega_b: np.ndarray,
) -> np.ndarray:
    """Build exact normalized rho_G = exp(-K) / Z with K = 1/4 (R - Delta)^T Omega_b (R - Delta)."""
    dim = R[0].shape[0]
    eye = np.eye(dim, dtype=np.complex128)
    dR = [R[a] - Delta_R[a] * eye for a in range(len(R))]
    K = np.zeros((dim, dim), dtype=np.complex128)
    for a in range(len(R)):
        for b in range(len(R)):
            if abs(Omega_b[a, b]) > 0:
                K = K + 0.25 * Omega_b[a, b] * (dR[a] @ dR[b])
    K = 0.5 * (K + K.conj().T)
    evals, evecs = np.linalg.eigh(K)
    weights = np.exp(-(evals - evals[0]))
    weights /= np.sum(weights)
    return (evecs * weights) @ evecs.conj().T


def _h_quad_from_hermitian_number_hamiltonian(h_mat: np.ndarray) -> tuple[np.ndarray, float]:
    r"""Map Hermitian $\hat{H} = \sum_{jk} (A_{jk} + i B_{jk}) b_j^\dagger b_k$ to $(h_{\mathrm{quad}}, c)$.

    Since $b_j^\dagger b_k = \tfrac{1}{4}(x_j x_k + p_j p_k + i(x_j p_k - p_j x_k))$ and
    $A = A^{\mathsf{T}}$, $B = -B^{\mathsf{T}}$, we have
    $\hat{H} = \tfrac{1}{4} R^{\mathsf{T}} \begin{pmatrix} A & -B \\ B & A \end{pmatrix} R - \tfrac{1}{2}\mathrm{tr}(A)$.
    """
    h = 0.5 * (h_mat + h_mat.conj().T)
    a = h.real
    b = h.imag
    h_quad = np.block([[a, -b], [b, a]])
    c = -0.5 * float(np.trace(a))
    return h_quad, c


def _exact_number_conserving_fock_trace(
    e_i: np.ndarray,
    e_f: np.ndarray,
    u: np.ndarray,
    z_th: np.ndarray,
    n_cond: int,
    t: float,
    *,
    ensemble: str = "fock",
    n_tot_max: int = 20,
) -> complex:
    """Exact sector-by-sector 3-mode Fock trace Tr[(rho_0 (x) rho_th) exp(i H_i t) exp(-i H_f t)]."""
    assert len(e_i) == 3
    h_f_in_i = (u * e_f[None, :]) @ u.conj().T
    total = 0.0 + 0.0j
    for n_tot in range(n_tot_max + 1):
        basis = [
            (n0, n1, n_tot - n0 - n1)
            for n0 in range(n_tot + 1)
            for n1 in range(n_tot + 1 - n0)
        ]
        idx_map = {st: idx for idx, st in enumerate(basis)}
        dim = len(basis)
        hi_diag = np.array(
            [st[0] * e_i[0] + st[1] * e_i[1] + st[2] * e_i[2] for st in basis],
            dtype=np.float64,
        )
        hf_sec = np.zeros((dim, dim), dtype=np.complex128)
        for col, st in enumerate(basis):
            for a in range(3):
                for b in range(3):
                    if st[b] == 0:
                        continue
                    val = h_f_in_i[a, b]
                    if abs(val) == 0.0:
                        continue
                    st_mid = list(st)
                    amp = math.sqrt(st_mid[b])
                    st_mid[b] -= 1
                    st_mid[a] += 1
                    amp *= math.sqrt(st_mid[a])
                    hf_sec[idx_map[tuple(st_mid)], col] += val * amp
        evals_f, evecs_f = np.linalg.eigh(hf_sec)
        uf = (evecs_f * np.exp(-1j * evals_f * t)[None, :]) @ evecs_f.conj().T
        u_diag = np.exp(1j * hi_diag * t) * np.diag(uf)
        weights = np.zeros(dim, dtype=np.float64)
        for idx, (n0, n1, n2) in enumerate(basis):
            if ensemble == "fock":
                p0 = 1.0 if n0 == n_cond else 0.0
            else:
                p0 = math.exp(-n_cond) * (n_cond**n0) / math.factorial(n0)
            pth = (1.0 - z_th[1]) * (z_th[1] ** n1) * (1.0 - z_th[2]) * (z_th[2] ** n2)
            weights[idx] = p0 * pth
        total += complex(np.sum(weights * u_diag))
    return total


def test_metaplectic_thermal_trace_matches_vacuum_twist_batched_and_smooth_ad():
    """Verify vacuum limit, number-twist match, 2*pi sign at high T, batching, and pure-boundary AD."""
    with jax.enable_x64():
        n = 3
        h_q = jnp.array(
            [
                [1.4, 0.25, -0.1, 0.15, 0.0, 0.05],
                [0.25, 1.1, 0.2, 0.0, -0.12, 0.0],
                [-0.1, 0.2, 0.9, 0.05, 0.0, 0.1],
                [0.15, 0.0, 0.05, 1.2, -0.18, 0.04],
                [0.0, -0.12, 0.0, -0.18, 1.5, 0.12],
                [0.05, 0.0, 0.1, 0.04, 0.12, 1.0],
            ],
            dtype=jnp.float64,
        )
        d_l = jnp.array([0.2, -0.3, 0.15, -0.1, 0.25, -0.2], dtype=jnp.float64)
        g = metaplectic.metaplectic_from_generator(h_q, d_l, t=0.85, constant=0.3)

        # 1. Pure vacuum limit matches metaplectic_vacuum_amplitude to roundoff.
        vac_delta = jnp.zeros(2 * n, dtype=jnp.float64)
        vac_gamma = jnp.eye(2 * n, dtype=jnp.float64)
        tr_vac = metaplectic.metaplectic_thermal_trace(vac_delta, vac_gamma, g)
        ref_vac = metaplectic.metaplectic_vacuum_amplitude(g)
        np.testing.assert_allclose(np.asarray(tr_vac), np.asarray(ref_vac), atol=1e-12, rtol=1e-12)

        # 2. Thermal squeezed + displaced state with diagonal number-twist unitary
        #    U = exp(i sum beta_j (n_j + 1/2)) matches boson_twisted_expect(metaplectic_zpe=True).
        rng = np.random.default_rng(7)
        A = rng.normal(scale=0.25, size=(2 * n, 2 * n))
        Omega_b = jnp.asarray(0.9 * np.eye(2 * n) + A @ A.T, dtype=jnp.float64)
        Gamma_b = bosons.thermal_covariance(Omega_b)
        Delta_R = jnp.array([0.35, -0.4, 0.2, -0.15, 0.3, 0.1], dtype=jnp.float64)

        beta = jnp.array([0.7, 2.9, 5.1], dtype=jnp.float64)
        h_rot = jnp.diag(jnp.concatenate([-beta, -beta]))
        g_rot = metaplectic.metaplectic_from_generator(h_rot, t=1.0)

        tr_rot = metaplectic.metaplectic_thermal_trace(Delta_R, Gamma_b, g_rot)
        ref_rot = boson_twist.boson_twisted_expect(Delta_R, Gamma_b, beta, metaplectic_zpe=True)
        np.testing.assert_allclose(np.asarray(tr_rot), np.asarray(ref_rot), atol=1e-11, rtol=1e-11)

        # 3. 2*pi rotation flips exact metaplectic sign to (-1)^N, including extreme nu = 1e8.
        beta_2pi = jnp.full((n,), 2.0 * math.pi, dtype=jnp.float64)
        g_2pi = metaplectic.metaplectic_from_generator(
            jnp.diag(jnp.concatenate([-beta_2pi, -beta_2pi])), t=1.0
        )
        tr_2pi = metaplectic.metaplectic_thermal_trace(Delta_R, Gamma_b, g_2pi)
        np.testing.assert_allclose(np.asarray(tr_2pi), (-1.0) ** n + 0.0j, atol=1e-12, rtol=0)

        g_2pi_exact = metaplectic.MetaplecticElement(
            M=jnp.eye(2 * n, dtype=jnp.float64),
            d=jnp.zeros(2 * n, dtype=jnp.float64),
            phase=jnp.asarray((-1.0) ** n + 0.0j, dtype=jnp.complex128),
        )
        tr_high_t = metaplectic.metaplectic_thermal_trace(
            Delta_R, 1e8 * jnp.eye(2 * n, dtype=jnp.float64), g_2pi_exact
        )
        np.testing.assert_allclose(np.asarray(tr_high_t), (-1.0) ** n + 0.0j, atol=1e-12, rtol=0)

        # 4. Zero-mode edge case and integer-dtype promotion.
        g0 = metaplectic.MetaplecticElement(
            M=jnp.zeros((0, 0), dtype=jnp.float64),
            d=jnp.zeros((0,), dtype=jnp.float64),
            phase=jnp.asarray(0.6 + 0.8j, dtype=jnp.complex128),
        )
        tr0 = metaplectic.metaplectic_thermal_trace(
            jnp.zeros((0,), dtype=jnp.float64), jnp.zeros((0, 0), dtype=jnp.float64), g0
        )
        np.testing.assert_allclose(np.asarray(tr0), 0.6 + 0.8j, atol=1e-14, rtol=0)

        g_int = metaplectic.MetaplecticElement.identity(n, dtype=jnp.int32)
        tr_int = metaplectic.metaplectic_thermal_trace(
            jnp.zeros(2 * n, dtype=jnp.int32), jnp.eye(2 * n, dtype=jnp.int32), g_int
        )
        np.testing.assert_allclose(np.asarray(tr_int), 1.0 + 0.0j, atol=1e-12, rtol=0)

        # 5. Leading batch axes broadcast seamlessly across g and state moments.
        ts = [0.2, 0.75, 1.4]
        gs = [metaplectic.metaplectic_from_generator(h_q, d_l, t=t, constant=0.3) for t in ts]
        g_batch = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *gs)
        tr_batch = metaplectic.metaplectic_thermal_trace(Delta_R, Gamma_b, g_batch)
        tr_single = jnp.stack(
            [metaplectic.metaplectic_thermal_trace(Delta_R, Gamma_b, gi) for gi in gs]
        )
        assert tr_batch.shape == (len(ts),)
        np.testing.assert_allclose(np.asarray(tr_batch), np.asarray(tr_single), atol=1e-12, rtol=1e-12)

        # 6. Smooth reverse-mode AD right on the pure-state boundary (Gamma_b = I and squeezed pure).
        def real_trace(delta, gamma):
            return jnp.real(metaplectic.metaplectic_thermal_trace(delta, gamma, g))

        g_s = metaplectic.metaplectic_from_generator(h_q, d_l, t=0.4)
        Delta_pure, Gamma_pure = g_s.ket_moments()
        for delta_pt, gamma_pt in ((vac_delta, vac_gamma), (Delta_pure, Gamma_pure)):
            grad_d, grad_G = jax.grad(real_trace, argnums=(0, 1))(delta_pt, gamma_pt)
            assert bool(jnp.all(jnp.isfinite(grad_d)) and jnp.all(jnp.isfinite(grad_G)))
            dd = jnp.asarray(rng.normal(scale=0.1, size=(2 * n,)), dtype=jnp.float64)
            dG_raw = rng.normal(scale=0.1, size=(2 * n, 2 * n))
            dG = jnp.asarray(0.5 * (dG_raw + dG_raw.T), dtype=jnp.float64)
            eps = 1e-6
            fd_val = (
                real_trace(delta_pt + eps * dd, gamma_pt + eps * dG)
                - real_trace(delta_pt - eps * dd, gamma_pt - eps * dG)
            ) / (2.0 * eps)
            ad_val = jnp.sum(grad_d * dd) + jnp.sum(grad_G * dG)
            np.testing.assert_allclose(float(ad_val), float(fd_val), atol=1e-9, rtol=1e-8)


def test_metaplectic_thermal_trace_matches_exact_fock_space():
    """Verify general squeezed + displaced thermal trace against exact 2-mode Fock matrix trace."""
    with jax.enable_x64():
        dims = (18, 18)
        R = _fock_quadratures(dims)

        Omega_b = np.array(
            [
                [2.2, 0.35, 0.15, -0.1],
                [0.35, 2.5, -0.1, 0.2],
                [0.15, -0.1, 2.4, -0.25],
                [-0.1, 0.2, -0.25, 2.1],
            ],
            dtype=np.float64,
        )
        Delta_R = np.array([0.45, -0.3, -0.25, 0.35], dtype=np.float64)
        rho_fock = _fock_thermal_gaussian_rho(R, Delta_R, Omega_b)
        Gamma_b = bosons.thermal_covariance(jnp.asarray(Omega_b))

        h0 = np.array(
            [
                [1.3, 0.2, 0.1, 0.0],
                [0.2, 1.0, 0.0, -0.15],
                [0.1, 0.0, 1.1, 0.12],
                [0.0, -0.15, 0.12, 1.4],
            ],
            dtype=np.float64,
        )
        d0 = np.array([0.2, -0.15, 0.1, 0.05], dtype=np.float64)
        h1 = np.array(
            [
                [0.9, -0.25, 0.05, 0.18],
                [-0.25, 1.6, 0.18, -0.1],
                [0.05, 0.18, 1.5, -0.2],
                [0.18, -0.1, -0.2, 0.8],
            ],
            dtype=np.float64,
        )
        d1 = np.array([-0.18, 0.22, -0.12, 0.16], dtype=np.float64)

        H0_fock = _fock_quadratic_hamiltonian(R, h0, d0, c=0.25)
        H1_fock = _fock_quadratic_hamiltonian(R, h1, d1, c=-0.4)

        for t in (0.4, 1.15):
            U_fock = _fock_expm(1j * t * H0_fock) @ _fock_expm(-1j * t * H1_fock)
            ref = np.trace(rho_fock @ U_fock)

            g0_inv = metaplectic.metaplectic_from_generator(
                jnp.asarray(h0), jnp.asarray(d0), t=-t, constant=0.25
            )
            g1 = metaplectic.metaplectic_from_generator(
                jnp.asarray(h1), jnp.asarray(d1), t=t, constant=-0.4
            )
            g_tot = metaplectic.metaplectic_compose(g0_inv, g1)
            val = complex(metaplectic.metaplectic_thermal_trace(jnp.asarray(Delta_R), Gamma_b, g_tot))

            np.testing.assert_allclose(val, ref, atol=1e-7, rtol=1e-7)


def test_boson_fda_three_factor_matches_exact_fock_and_metaplectic():
    """Verify exact S_0 * S_t * S_c against exact Fock trace and `metaplectic_thermal_trace`, plus must-fail S_c check."""
    with jax.enable_x64():
        rng = np.random.default_rng(123)
        n_modes = 3
        a1 = rng.normal(size=(n_modes, n_modes)) + 1j * rng.normal(size=(n_modes, n_modes))
        a2 = rng.normal(size=(n_modes, n_modes)) + 1j * rng.normal(size=(n_modes, n_modes))
        h_i = 0.5 * (a1 + a1.conj().T) + 2.5 * np.eye(n_modes)
        h_f = 0.5 * (a2 + a2.conj().T) + 2.5 * np.eye(n_modes)
        e_i, v_i = np.linalg.eigh(h_i)
        e_f, v_f = np.linalg.eigh(h_f)
        u = v_i.conj().T @ v_f  # Complex unitary overlap (K_0t != K_t0)

        # Modest thermal fugacities so N_tot <= 16 Fock truncation error is < 1e-12.
        z_th = np.array([0.0, 0.18, 0.11], dtype=np.float64)
        occ = z_th / (1.0 - z_th)
        times = jnp.array([0.0, 0.4, 1.35], dtype=jnp.float64)

        # 1. Canonical Fock condensate |N_0=3><N_0=3| (x) rho_th matches exact Fock trace.
        n0_fock = 3
        res_fock = boson_fda.boson_fda_ramsey_overlap(
            jnp.asarray(e_i),
            jnp.asarray(e_f),
            jnp.asarray(u),
            jnp.asarray(occ),
            times,
            condensate_index=0,
            n_condensate=n0_fock,
            condensate_ensemble="fock",
            return_factors=True,
        )
        np.testing.assert_allclose(
            np.asarray(res_fock.condensate * res_fock.thermal * res_fock.correlation),
            np.asarray(res_fock.total),
            atol=1e-12,
            rtol=1e-12,
        )
        exact_fock = np.array(
            [
                _exact_number_conserving_fock_trace(e_i, e_f, u, z_th, n0_fock, float(t), ensemble="fock")
                for t in np.asarray(times)
            ]
        )
        np.testing.assert_allclose(np.asarray(res_fock.total), exact_fock, atol=1e-11, rtol=1e-11)

        # Must-fail negative control: dropping S_c(t) (using S_0 * S_t alone) fails by O(10^-2)
        dropped_sc_fock = np.asarray(res_fock.condensate * res_fock.thermal)
        assert float(np.max(np.abs(dropped_sc_fock - exact_fock))) > 0.05

        # 2. Coherent-state condensate |alpha_0><alpha_0| (x) rho_th (including non-integer N_0 = 3.5)
        #    is an exact Gaussian state and matches Layer-0 metaplectic_thermal_trace to ~1e-12
        n0_coh = 3.5
        res_coh = boson_fda.boson_fda_ramsey_overlap(
            jnp.asarray(e_i),
            jnp.asarray(e_f),
            jnp.asarray(u),
            jnp.asarray(occ),
            times,
            condensate_index=0,
            n_condensate=n0_coh,
            condensate_ensemble="coherent",
            return_factors=True,
        )
        np.testing.assert_allclose(
            np.asarray(res_coh.condensate * res_coh.thermal * res_coh.correlation),
            np.asarray(res_coh.total),
            atol=1e-12,
            rtol=1e-12,
        )

        # Work in the h_i eigenbasis where mode 0 is coherent |sqrt(N_0)> (Delta_x = 2*sqrt(N_0), nu_0 = 1)
        # and modes 1, 2 are thermal with nu_m = 2*n_m + 1.
        h_i_eig = np.diag(e_i).astype(np.complex128)
        h_f_eig = (u * e_f[None, :]) @ u.conj().T
        h0_q, c0 = _h_quad_from_hermitian_number_hamiltonian(h_i_eig)
        h1_q, c1 = _h_quad_from_hermitian_number_hamiltonian(h_f_eig)
        nu_modes = np.array([1.0, 2.0 * occ[1] + 1.0, 2.0 * occ[2] + 1.0], dtype=np.float64)
        Gamma_coh = jnp.diag(jnp.asarray(np.concatenate([nu_modes, nu_modes])))
        Delta_coh = jnp.zeros(2 * n_modes, dtype=jnp.float64).at[0].set(2.0 * math.sqrt(n0_coh))

        gs = [
            metaplectic.metaplectic_compose(
                metaplectic.metaplectic_from_generator(jnp.asarray(h0_q), t=-float(t), constant=c0),
                metaplectic.metaplectic_from_generator(jnp.asarray(h1_q), t=float(t), constant=c1),
            )
            for t in np.asarray(times)
        ]
        g_batch = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *gs)
        s_mp_coh = metaplectic.metaplectic_thermal_trace(Delta_coh, Gamma_coh, g_batch)
        np.testing.assert_allclose(np.asarray(res_coh.total), np.asarray(s_mp_coh), atol=1e-11, rtol=1e-11)

        # Must-fail negative control for coherent ensemble: dropping S_c fails by O(10^-2)
        dropped_sc_coh = np.asarray(res_coh.condensate * res_coh.thermal)
        assert float(np.max(np.abs(dropped_sc_coh - np.asarray(s_mp_coh)))) > 0.01

        # 3. Limiting cases: T = 0 gives S_t = S_c = 1; N_0 = 0 gives S_0 = S_c = 1.
        res_t0 = boson_fda.boson_fda_ramsey_overlap(
            jnp.asarray(e_i),
            jnp.asarray(e_f),
            jnp.asarray(u),
            jnp.zeros(n_modes, dtype=jnp.float64),
            times,
            condensate_index=0,
            n_condensate=n0_fock,
            return_factors=True,
        )
        np.testing.assert_allclose(np.asarray(res_t0.thermal), 1.0 + 0.0j, atol=1e-14)
        np.testing.assert_allclose(np.asarray(res_t0.correlation), 1.0 + 0.0j, atol=1e-14)
        np.testing.assert_allclose(np.asarray(res_t0.total), np.asarray(res_t0.condensate), atol=1e-14)

        res_n0 = boson_fda.boson_fda_ramsey_overlap(
            jnp.asarray(e_i),
            jnp.asarray(e_f),
            jnp.asarray(u),
            jnp.asarray(occ),
            times,
            condensate_index=0,
            n_condensate=0.0,
            return_factors=True,
        )
        np.testing.assert_allclose(np.asarray(res_n0.condensate), 1.0 + 0.0j, atol=1e-14)
        np.testing.assert_allclose(np.asarray(res_n0.correlation), 1.0 + 0.0j, atol=1e-14)
        np.testing.assert_allclose(np.asarray(res_n0.total), np.asarray(res_n0.thermal), atol=1e-14)

        # 4. Division-free K_00(t) == 0 edge case: 2-mode swap h_i = 0, h_f = (pi/2) sigma_x at t = 1.
        e_i2 = jnp.array([0.0, 0.0], dtype=jnp.float64)
        e_f2 = jnp.array([-0.5 * math.pi, 0.5 * math.pi], dtype=jnp.float64)
        u2 = jnp.array([[1.0, 1.0], [-1.0, 1.0]], dtype=jnp.complex128) / math.sqrt(2.0)
        occ2 = jnp.array([0.0, 0.6], dtype=jnp.float64)
        t_swap = jnp.asarray(1.0, dtype=jnp.float64)  # scalar times supported too

        # Analytical swap at t=1: K = [[0, -i], [-i, 0]], M = 1 + n_1, Delta K_00 = -n_1 / (1 + n_1).
        # Fock N_0 = 2: S = (1 / (1 + n_1)) * (-n_1 / (1 + n_1))^2 = n_1^2 / (1 + n_1)^3.
        # Coherent N_0 = 2: S = (1 / (1 + n_1)) * exp(2 * (-n_1 / (1 + n_1) - 1)).
        n1 = 0.6
        s_swap_fock = boson_fda.boson_fda_ramsey_overlap(
            e_i2, e_f2, u2, occ2, t_swap, condensate_index=0, n_condensate=2, condensate_ensemble="fock"
        )
        s_swap_coh = boson_fda.boson_fda_ramsey_overlap(
            e_i2, e_f2, u2, occ2, t_swap, condensate_index=0, n_condensate=2.0, condensate_ensemble="coherent"
        )
        assert s_swap_fock.shape == ()
        np.testing.assert_allclose(complex(s_swap_fock), (n1**2) / ((1.0 + n1) ** 3), atol=1e-13)
        np.testing.assert_allclose(
            complex(s_swap_coh),
            math.exp(2.0 * (-n1 / (1.0 + n1) - 1.0)) / (1.0 + n1),
            atol=1e-13,
        )

        # 5. jax.jit + jax.vmap over traced thermal occupations (no host sync).
        occ_batch = jnp.stack([jnp.asarray(occ), 0.5 * jnp.asarray(occ)], axis=0)
        vmapped = jax.jit(
            jax.vmap(
                lambda oc: boson_fda.boson_fda_ramsey_overlap(
                    jnp.asarray(e_i),
                    jnp.asarray(e_f),
                    jnp.asarray(u),
                    oc,
                    times,
                    condensate_index=0,
                    n_condensate=n0_coh,
                    condensate_ensemble="coherent",
                )
            )
        )(occ_batch)
        np.testing.assert_allclose(np.asarray(vmapped[0]), np.asarray(res_coh.total), atol=1e-12, rtol=1e-12)


def test_boson_fda_grand_canonical_metaplectic_and_detailed_balance():
    """Cross-check grand-canonical Bosonic FDA against `metaplectic_thermal_trace`, Wick S(-i beta), and detailed balance."""
    with jax.enable_x64():
        n_modes = 4
        h_init = np.array(
            [
                [0.6, 0.1, 0.0, 0.0],
                [0.1, 1.2, -0.15, 0.0],
                [0.0, -0.15, 1.9, 0.2],
                [0.0, 0.0, 0.2, 2.7],
            ],
            dtype=np.float64,
        )
        h_final = np.array(
            [
                [0.9, -0.25, 0.08, -0.05],
                [-0.25, 1.5, 0.12, 0.04],
                [0.08, 0.12, 2.1, -0.18],
                [-0.05, 0.04, -0.18, 2.4],
            ],
            dtype=np.float64,
        )
        e_i, v_i = np.linalg.eigh(h_init)
        e_f, v_f = np.linalg.eigh(h_final)
        u = v_i.conj().T @ v_f

        temp = 1.2
        mu = -0.35
        occ = boson_fda.bose_einstein(jnp.asarray(e_i), mu, temp)
        times = jnp.array([0.0, 0.3, 0.9, 1.7, 3.2], dtype=jnp.float64)

        # 1. Exact agreement with batched Layer-0 metaplectic_thermal_trace.
        s_fda = boson_fda.boson_fda_ramsey_overlap(
            jnp.asarray(e_i), jnp.asarray(e_f), jnp.asarray(u), occ, times
        )
        h0_q, c0 = _h_quad_from_hermitian_number_hamiltonian(h_init)
        h1_q, c1 = _h_quad_from_hermitian_number_hamiltonian(h_final)
        h_mu = h_init - mu * np.eye(n_modes)
        Omega_b = (1.0 / temp) * np.block([[h_mu, np.zeros_like(h_mu)], [np.zeros_like(h_mu), h_mu]])
        Gamma_b = bosons.thermal_covariance(jnp.asarray(Omega_b))
        Delta_R = jnp.zeros(2 * n_modes, dtype=jnp.float64)

        gs = [
            metaplectic.metaplectic_compose(
                metaplectic.metaplectic_from_generator(jnp.asarray(h0_q), t=-float(t), constant=c0),
                metaplectic.metaplectic_from_generator(jnp.asarray(h1_q), t=float(t), constant=c1),
            )
            for t in np.asarray(times)
        ]
        g_batch = jax.tree.map(lambda *xs: jnp.stack(xs, axis=0), *gs)
        s_mp = metaplectic.metaplectic_thermal_trace(Delta_R, Gamma_b, g_batch)
        np.testing.assert_allclose(np.asarray(s_fda), np.asarray(s_mp), atol=1e-11, rtol=1e-11)

        # 2. Exact Wick-rotation identity: det(I + n - n exp(beta h_i) exp(-beta h_f))^{-1} == exp(-beta Delta Omega).
        df_exact = boson_fda.boson_fda_free_energy_shift(
            jnp.asarray(e_i), jnp.asarray(e_f), mu, temp
        )
        beta = 1.0 / temp
        k_wick = np.exp(beta * e_i)[:, None] * ((u * np.exp(-beta * e_f)[None, :]) @ u.conj().T)
        occ_np = np.asarray(occ)
        s_wick = 1.0 / np.linalg.det(np.diag(1.0 + occ_np) - occ_np[:, None] * k_wick)
        np.testing.assert_allclose(s_wick.real, math.exp(-beta * df_exact), atol=1e-12, rtol=1e-12)
        np.testing.assert_allclose(s_wick.imag, 0.0, atol=1e-12)

        # 3. RF spectrum sum rules and exact injection-ejection detailed balance.
        t_grid = jnp.linspace(0.0, 240.0, 6001, dtype=jnp.float64)
        s_grid = boson_fda.boson_fda_ramsey_overlap(
            jnp.asarray(e_i), jnp.asarray(e_f), jnp.asarray(u), occ, t_grid
        )
        sigma = 0.08
        om_grid = jnp.linspace(-8.0, 8.0, 4001, dtype=jnp.float64)
        a_inj = fermion_fda.fda_rf_spectrum(t_grid, s_grid, om_grid, gaussian_sigma=sigma)

        norm = float(jnp.trapezoid(a_inj, om_grid) / (2.0 * math.pi))
        np.testing.assert_allclose(norm, 1.0, atol=2e-3, rtol=0)

        first_mom = float(jnp.trapezoid(om_grid * a_inj, om_grid) / (2.0 * math.pi))
        expected_first = float(
            np.sum(occ_np * (np.diag(v_i.conj().T @ h_final @ v_i).real - e_i))
        )
        np.testing.assert_allclose(first_mom, expected_first, atol=5e-3, rtol=0)

        df_from_spec = float(boson_fda.detailed_balance_free_energy(om_grid, a_inj, temp))
        df_corrected = df_from_spec + 0.5 * (sigma**2) / temp
        np.testing.assert_allclose(df_corrected, df_exact, atol=5e-3, rtol=0)

        a_ej = boson_fda.ejection_from_injection_detailed_balance(om_grid, a_inj, df_corrected, temp)
        norm_ej = float(jnp.trapezoid(a_ej, om_grid) / (2.0 * math.pi))
        np.testing.assert_allclose(norm_ej, 1.0, atol=5e-3, rtol=0)

        # 4. Low-T overflow safety in detailed_balance_free_energy (beta * max(|omega|) = 1200).
        om_cold = jnp.linspace(-6.0, 6.0, 4001, dtype=jnp.float64)
        t_cold = 0.005  # beta = 200 -> -beta * omega in [-1200, +1200]
        w0 = -1.25
        sig_cold = 0.05
        a_gauss = (2.0 * math.pi / (math.sqrt(2.0 * math.pi) * sig_cold)) * jnp.exp(
            -0.5 * ((om_cold - w0) / sig_cold) ** 2
        )
        df_cold = float(boson_fda.detailed_balance_free_energy(om_cold, a_gauss, t_cold))
        # Exact integral: int (dw/2pi) e^{-beta w} A(w) = exp(-beta w0 + 0.5 beta^2 sig^2)
        # => DF = w0 - 0.5 * sig^2 / T.
        expected_df_cold = w0 - 0.5 * (sig_cold**2) / t_cold
        assert math.isfinite(df_cold)
        np.testing.assert_allclose(df_cold, expected_df_cold, atol=1e-4, rtol=1e-4)

        # 4b. High-occupation identity preservation in float32 (no 1 + occ - occ cancellation at t = 0).
        s_hi_occ = boson_fda.boson_fda_ramsey_overlap(
            jnp.array([0.0], dtype=jnp.float32),
            jnp.array([1.0], dtype=jnp.float32),
            jnp.ones((1, 1), dtype=jnp.complex64),
            jnp.array([1.0e8], dtype=jnp.float32),
            jnp.array([0.0], dtype=jnp.float32),
        )
        assert bool(jnp.isfinite(s_hi_occ[0]))
        np.testing.assert_allclose(complex(s_hi_occ[0]), 1.0 + 0.0j, atol=1e-6, rtol=0)

        # 4c. Low-T detailed balance combines log(|A_inj(-omega)|) with beta*(DF + omega) before exp().
        om_ext = jnp.array([-1.0, 0.0, 1.0], dtype=jnp.float64)
        t_ext = 1.0 / 720.0
        a_ext = jnp.array([math.exp(-700.0), 0.0, -math.exp(-700.0)], dtype=jnp.float64)
        ej_ext = boson_fda.ejection_from_injection_detailed_balance(om_ext, a_ext, 0.0, t_ext)
        np.testing.assert_allclose(float(ej_ext[2]), math.exp(20.0), rtol=1e-12, atol=0)
        assert float(ej_ext[1]) == 0.0
        assert float(ej_ext[0]) == 0.0

        a_ext_neg = jnp.array([-math.exp(-700.0), 0.0, 0.0], dtype=jnp.float64)
        ej_ext_neg = boson_fda.ejection_from_injection_detailed_balance(om_ext, a_ext_neg, 0.0, t_ext)
        np.testing.assert_allclose(float(ej_ext_neg[2]), -math.exp(20.0), rtol=1e-12, atol=0)

        # Zero entries must remain finite under reverse-mode AD even when beta * omega > 710.
        om_ad = jnp.array([-2.0, 0.0, 2.0], dtype=jnp.float64)
        a_ad = jnp.array([0.0, 1.0, 0.0], dtype=jnp.float64)
        grad_ej = jax.grad(
            lambda spec: jnp.sum(
                boson_fda.ejection_from_injection_detailed_balance(om_ad, spec, 0.0, t_ext)
            )
        )(a_ad)
        assert bool(jnp.all(jnp.isfinite(grad_ej)))

        # 5. Explicit validation errors on invalid inputs.
        with pytest.raises(ValueError, match="symmetric"):
            boson_fda.ejection_from_injection_detailed_balance(
                jnp.linspace(-2.0, 6.0, 101), jnp.ones(101), 0.0, 1.0
            )
        with pytest.raises(ValueError, match="integer"):
            boson_fda.boson_fda_ramsey_overlap(
                jnp.asarray(e_i),
                jnp.asarray(e_f),
                jnp.asarray(u),
                occ,
                times,
                condensate_index=0,
                n_condensate=2.5,
                condensate_ensemble="fock",
            )
        with pytest.raises(ValueError, match="condensate_index"):
            boson_fda.boson_fda_ramsey_overlap(
                jnp.asarray(e_i),
                jnp.asarray(e_f),
                jnp.asarray(u),
                occ,
                times,
                n_condensate=2.0,
            )
        with pytest.raises(ValueError, match="finite and nonnegative"):
            occ_bad = boson_fda.bose_einstein(jnp.array([0.0, 1.0, 2.0, 3.0]), 0.0, 1.0)
            boson_fda.boson_fda_ramsey_overlap(
                jnp.asarray(e_i), jnp.asarray(e_f), jnp.asarray(u), occ_bad, times
            )
        with pytest.raises(ValueError, match="diverges"):
            boson_fda.boson_fda_free_energy_shift(
                jnp.asarray(e_i), jnp.array([-0.5, 1.0, 2.0, 3.0]), mu=-0.35, temperature=1.0
            )


def test_free_bose_chemical_potential_bose_einstein_and_condensate_fraction():
    """Verify ideal 3D Bose gas mu(T) across T_c (including T -> T_c^+), bose_einstein, and condensate fraction."""
    assert boson_fda.chemical_potential_free_bose(0.5, tc=1.0) == 0.0
    assert boson_fda.chemical_potential_free_bose(1.0, tc=1.0) == 0.0
    np.testing.assert_allclose(float(boson_fda.condensate_fraction_free_bose(0.0, tc=1.0)), 1.0)
    np.testing.assert_allclose(float(boson_fda.condensate_fraction_free_bose(0.25, tc=1.0)), 1.0 - 0.125)
    np.testing.assert_allclose(float(boson_fda.condensate_fraction_free_bose(1.5, tc=1.0)), 0.0)

    # Verify exact Li_{3/2}(exp(mu / T)) == zeta(3/2) * (T_c / T)^{3/2} from T = 1.000001 to T = 20.
    zeta_3_2 = float(zeta(1.5))
    for temp in (1.000001, 1.0001, 1.001, 1.01, 1.1, 2.0, 20.0):
        mu = boson_fda.chemical_potential_free_bose(temp, tc=1.0)
        assert mu < 0.0
        target = zeta_3_2 * (1.0 / temp) ** 1.5
        val = boson_fda._polylog_3_2_exp_neg(-mu / temp)
        np.testing.assert_allclose(val, target, rtol=1e-13, atol=1e-15)

    # High-T classical Boltzmann limit directly against power series.
    t_high = 20.0
    mu_high = boson_fda.chemical_potential_free_bose(t_high, tc=1.0)
    z_num = math.exp(mu_high / t_high)
    li_series = sum((z_num**k) / (k**1.5) for k in range(1, 25))
    np.testing.assert_allclose(li_series, zeta_3_2 * (1.0 / t_high) ** 1.5, rtol=1e-13, atol=1e-15)

    # bose_einstein edge cases and float32 overflow safety.
    e_f32 = jnp.array([-0.1, 0.0, 0.5, 500.0], dtype=jnp.float32)
    occ_f32 = boson_fda.bose_einstein(e_f32, jnp.float32(0.0), jnp.float32(1.0))
    assert occ_f32.dtype == jnp.float32
    assert bool(jnp.isnan(occ_f32[0]))
    assert bool(jnp.isposinf(occ_f32[1]))
    np.testing.assert_allclose(float(occ_f32[2]), 1.0 / math.expm1(0.5), rtol=1e-6)
    assert float(occ_f32[3]) == 0.0

    occ_t0 = boson_fda.bose_einstein(jnp.array([-0.1, 0.0, 1.0]), 0.0, 0.0)
    assert bool(jnp.isnan(occ_t0[0]))
    assert float(occ_t0[1]) == 0.0
    assert float(occ_t0[2]) == 0.0
