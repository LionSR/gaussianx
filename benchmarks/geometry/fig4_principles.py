"""Reproduction and quantitative diagnostics of Hackl et al. (2004.01015) Fig. 4.

Compares Exact, Lagrangian, McLachlan, and energy-constrained McLachlan real-time
evolution on the 2-mode non-Kähler bosonic coherent submanifold of Example 20
(Eqs. 267–277), using `gaussianx.geometry` (`TangentGeometry`, `project_flow`,
`kahler_defect`, `conserve_projector`, `PhasedState`, `berry_phase_rhs`) and
`gaussianx.driver.RealTime`.

Conventions bridge:
  - 2004.01015 uses [q_j, p_k] = i δ_jk with ξ = (q_1, q_2, p_1, p_2), Γ = I_4.
  - gaussianx `BosonGaussian` uses [x_j, p_k] = 2i δ_jk with R = √2 ξ, so
    Δ_R = √2 z and Γ_b = I_4. Exact evolution is cross-checked against both
    expm(t K) and `BosonGaussian` + `Harmonic` as well as an independent
    256-dimensional two-mode Fock-space calculation.

Published erratum verified from first principles:
  In 2004.01015 Example 20 Eqs. (274)–(275) and figure4.pdf, the labels of
  Lagrangian and McLachlan are swapped:
    - True Lagrangian TDVP (ω z̃̇ = −∂E) yields K_2 (ellipse in panel (a),
      strictly conserves energy E = 0.592895, does not conserve ⟨N̂⟩).
    - True McLachlan TDVP (g z̃̇ = f_Im = 2 Im⟨V|H|ψ⟩) yields K_1 (unit circle
      in panel (a), strictly minimizes ‖(∂_t + iH)|ψ⟩‖, conserves ⟨N̂⟩ =
      ½ cosh(2r) by Prop. 7 since Q_ψ N̂|ψ⟩ ∈ T_ψ M, and oscillates in E).
"""

from dataclasses import dataclass, field
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import tyro
from jax import Array
from scipy.linalg import expm as scipy_expm

from gaussianx import driver, operator, plotting, vqs
from gaussianx.geometry import (
    PhasedState,
    TangentGeometry,
    berry_phase_rhs,
    conserve_projector,
    kahler_defect,
    project_flow,
)

HERE = Path(__file__).parent

EPS1 = 1.0
EPS2 = 2.0
T_END = 4.5
ARROW_TIMES = (1.5, 3.0, 4.5)

PANELS = (
    ("a", "Non-Kähler, coupled", 0.3, 0.3),
    ("b", "Non-Kähler, uncoupled", 0.3, 0.0),
    ("c", "Kähler, coupled", 0.0, 0.3),
    ("d", "Kähler, uncoupled", 0.0, 0.0),
)


def _sigma4(dtype=jnp.float64) -> Array:
    z2 = jnp.zeros((2, 2), dtype=dtype)
    i2 = jnp.eye(2, dtype=dtype)
    return jnp.block([[z2, i2], [-i2, z2]])


def embedding_matrix(r: float) -> Array:
    """4×2 coherent embedding T of 2004.01015 Eq. (268) in blocked (q1, q2, p1, p2) order."""
    cr, sr = np.cosh(r), np.sinh(r)
    return jnp.array(
        [[cr, 0.0], [sr, 0.0], [0.0, cr], [0.0, -sr]],
        dtype=jnp.float64,
    )


def readout_matrix(r: float) -> Array:
    """2×4 canonical observable readout P_obs (P_obs T = I_2) of 2004.01015 Eq. (271).

    P_obs also equals the symplectic (Lagrangian) projector ω_ind⁻¹ Tᵀ Ω,
    not the g-orthogonal (McLachlan) projector P_orth = (Tᵀ T)⁻¹ Tᵀ = sech(2r) Tᵀ.
    """
    cr, sr = np.cosh(r), np.sinh(r)
    return jnp.array(
        [[cr, -sr, 0.0, 0.0], [0.0, 0.0, cr, sr]],
        dtype=jnp.float64,
    )


def hamiltonian_matrix(eps1: float, eps2: float, phi: float) -> Array:
    """4×4 quadratic Hamiltonian matrix h of 2004.01015 Eq. (272) (2φ convention)."""
    c1 = eps1 * np.cos(phi) ** 2 + eps2 * np.sin(phi) ** 2
    c2 = eps1 * np.sin(phi) ** 2 + eps2 * np.cos(phi) ** 2
    c3 = 0.5 * (eps1 - eps2) * np.sin(2.0 * phi)
    h0 = jnp.array([[c1, c3], [c3, c2]], dtype=jnp.float64)
    z2 = jnp.zeros((2, 2), dtype=jnp.float64)
    return jnp.block([[h0, z2], [z2, h0]])


def analytic_generators(
    eps1: float, eps2: float, r: float, phi: float
) -> tuple[Array, Array, Array]:
    """Return exact (K_exact, K1_mclachlan, K2_lagrangian) from corrected Eqs. (273)–(277).

    Corrects both the swapped labels in Eqs. (274)–(275) and the Eq. (277) typo
    sinh(2φ) -> sinh(2r).
    """
    h = hamiltonian_matrix(eps1, eps2, phi)
    K_exact = _sigma4() @ h
    a1p = 0.5 * ((eps1 - eps2) * np.cos(2.0 * phi) + (eps1 + eps2) / np.cosh(2.0 * r))
    a1m = -a1p
    a2p = 0.5 * (
        (eps1 + eps2) * np.cosh(2.0 * r)
        + (eps1 - eps2) * (np.cos(2.0 * phi) - np.sin(2.0 * phi) * np.sinh(2.0 * r))
    )
    a2m = -0.5 * (
        (eps1 + eps2) * np.cosh(2.0 * r)
        + (eps1 - eps2) * (np.cos(2.0 * phi) + np.sin(2.0 * phi) * np.sinh(2.0 * r))
    )
    K1 = jnp.array([[0.0, a1p], [a1m, 0.0]], dtype=jnp.float64)
    K2 = jnp.array([[0.0, a2p], [a2m, 0.0]], dtype=jnp.float64)
    return K_exact, K1, K2


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class Ex20State:
    """Non-Kähler coherent submanifold z = T(r) z̃ with Γ = I; this one is the two-parameter Example 20.

    A subclass sets `embedding` (r -> T with 2N rows in blocked (q, p) order) and `sector`;
    the paired Hamiltonian stores its quadratic form as `h`.
    """

    zt: Array
    r: float = field(default=0.3, metadata={"static": True})
    sector = "ex20_coherent"
    embedding = staticmethod(embedding_matrix)

    def _frame(self) -> tuple[Array, Array]:
        """Embedding T and symplectic form Ω of its ambient phase space."""
        T = self.embedding(self.r)
        n = T.shape[0] // 2
        zero, eye = jnp.zeros((n, n), dtype=T.dtype), jnp.eye(n, dtype=T.dtype)
        return T, jnp.block([[zero, eye], [-eye, zero]])

    def displacement(self) -> Array:
        return self.embedding(self.r) @ self.zt

    def to_boson_gaussian(self) -> vqs.BosonGaussian:
        """Convert to gaussianx BosonGaussian (R = √2 ξ, so Δ_R = √2 z, Γ_b = I)."""
        z = self.displacement()
        return vqs.BosonGaussian(jnp.sqrt(2.0) * z, jnp.eye(z.shape[0]))

    def particle_number(self) -> Array:
        """Total boson number ½ ‖z‖² (= ½ cosh(2r) ‖z̃‖² for Example 20)."""
        z = self.displacement()
        return 0.5 * jnp.dot(z, z)

    def tangent_geometry(self) -> TangentGeometry:
        T, sigma = self._frame()
        return TangentGeometry(T.T @ T, T.T @ sigma @ T)

    def imaginary_force(self, H) -> Array:
        """Tier-2 McLachlan imaginary force f_Im = 2 Im⟨V_μ|Ĥ|ψ⟩ = Tᵀ Ω h z."""
        T, sigma = self._frame()
        return T.T @ sigma @ (H.h @ (T @ self.zt))

    def berry_connection(self) -> Array:
        """Weyl-gauge Berry connection A_μ = Im⟨ψ|∂_μ ψ⟩ = ½ (Tᵀ Ωᵀ T z̃)_μ."""
        T, sigma = self._frame()
        return 0.5 * (T.T @ sigma.T @ T) @ self.zt


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class Ex20Hamiltonian:
    """Normal-ordered quadratic Hamiltonian Ĥ = ½ h_ab ξ̂^a ξ̂^b − (ε_1 + ε_2)/2."""

    h: Array
    eps1: float = field(default=EPS1, metadata={"static": True})
    eps2: float = field(default=EPS2, metadata={"static": True})
    sector = "ex20_coherent"

    @classmethod
    def from_params(cls, eps1: float, eps2: float, phi: float) -> "Ex20Hamiltonian":
        return cls(hamiltonian_matrix(eps1, eps2, phi), eps1=eps1, eps2=eps2)

    def energy(self, state: Ex20State) -> Array:
        z = state.displacement()
        return 0.5 * (z @ self.h @ z)

    def to_harmonic(self) -> operator.Harmonic:
        """Equivalent gaussianx Harmonic operator on R = √2 ξ (H = ¼ Rᵀ h R − (ε₁+ε₂)/2)."""
        return operator.Harmonic(self.h, constant=-0.5 * (self.eps1 + self.eps2))


def verify_fock_first_principles(
    eps1: float = EPS1, eps2: float = EPS2, r: float = 0.3, phi: float = 0.3, cutoff: int = 16
) -> dict[str, float]:
    """Independent 256-dim two-mode Fock-space verification of every sign & factor."""
    a1d = np.diag(np.sqrt(np.arange(1, cutoff, dtype=np.float64)), 1)
    eye_c = np.eye(cutoff, dtype=np.float64)
    a1 = np.kron(a1d, eye_c)
    a2 = np.kron(eye_c, a1d)
    q1, p1 = (a1 + a1.T) / np.sqrt(2.0), 1j * (a1.T - a1) / np.sqrt(2.0)
    q2, p2 = (a2 + a2.T) / np.sqrt(2.0), 1j * (a2.T - a2) / np.sqrt(2.0)

    c1 = eps1 * np.cos(phi) ** 2 + eps2 * np.sin(phi) ** 2
    c2 = eps1 * np.sin(phi) ** 2 + eps2 * np.cos(phi) ** 2
    c3 = 0.5 * (eps1 - eps2) * np.sin(2.0 * phi)
    H_fock = c1 * (a1.T @ a1) + c2 * (a2.T @ a2) + c3 * (a1.T @ a2 + a2.T @ a1)
    N_fock = a1.T @ a1 + a2.T @ a2
    vac = np.zeros(cutoff * cutoff, dtype=np.complex128)
    vac[0] = 1.0

    T = np.asarray(embedding_matrix(r))
    H_op = Ex20Hamiltonian.from_params(eps1, eps2, phi)

    def fock_ket(zt_np: np.ndarray) -> np.ndarray:
        z = T @ zt_np
        gen = 1j * (z[2] * q1 + z[3] * q2 - z[0] * p1 - z[1] * p2)
        return scipy_expm(gen) @ vac

    zt_test = np.array([0.8, -0.5], dtype=np.float64)
    st = Ex20State(jnp.asarray(zt_test), r=r)
    psi = fock_ket(zt_test)
    eps = 1e-6
    dpsi_q = (fock_ket(zt_test + np.array([eps, 0.0])) - fock_ket(zt_test - np.array([eps, 0.0]))) / (2 * eps)
    dpsi_p = (fock_ket(zt_test + np.array([0.0, eps])) - fock_ket(zt_test - np.array([0.0, eps]))) / (2 * eps)

    A_fock = np.array([np.imag(np.vdot(psi, dpsi_q)), np.imag(np.vdot(psi, dpsi_p))])
    Vq = dpsi_q - np.vdot(psi, dpsi_q) * psi
    Vp = dpsi_p - np.vdot(psi, dpsi_p) * psi
    V = np.column_stack([Vq, Vp])

    gram_fock = 2.0 * (V.conj().T @ V)
    geom = st.tangent_geometry()
    gram_err = float(np.max(np.abs(gram_fock - (np.asarray(geom.metric) + 1j * np.asarray(geom.symplectic)))))
    berry_err = float(np.max(np.abs(A_fock - np.asarray(st.berry_connection()))))

    E_fock = float(np.vdot(psi, H_fock @ psi).real)
    E_model = float(H_op.energy(st))
    E_gauss = float(H_op.to_harmonic().energy(st.to_boson_gaussian()))
    N_fock_val = float(np.vdot(psi, N_fock @ psi).real)
    N_model = float(st.particle_number())

    dE_fock = 2.0 * np.real(V.conj().T @ (H_fock @ psi))
    fim_fock = 2.0 * np.imag(V.conj().T @ (H_fock @ psi))
    dE_model = np.asarray(jax.grad(lambda zt: H_op.energy(Ex20State(zt, r=r)))(st.zt))
    fim_model = np.asarray(st.imaginary_force(H_op))

    # Instantaneous Hilbert-space Schrödinger residuals ‖V v + i Q_ψ Ĥ|ψ⟩‖
    Hpsi_perp = H_fock @ psi - E_fock * psi
    v_lag = np.asarray(project_flow(geom, jnp.asarray(dE_model), principle="lagrangian"))
    v_mcl = np.asarray(project_flow(geom, jnp.asarray(dE_model), principle="mclachlan", f_im=jnp.asarray(fim_model)))
    v_mcl_E = np.asarray(
        project_flow(
            geom,
            jnp.asarray(dE_model),
            principle="mclachlan",
            f_im=jnp.asarray(fim_model),
            constraints=jnp.asarray(dE_model),
        )
    )
    # The same three projections, solved from the Fock vectors alone, so project_flow can disagree with them:
    # Re⟨V_μ|(i d/dt − Ĥ)ψ⟩ = 0 (Lagrangian), and min ‖V v + i Q_ψ Ĥψ‖ (McLachlan), also with dE·v = 0.
    metric_fock, drive_fock = np.real(V.conj().T @ V), np.real(V.conj().T @ (-1j * Hpsi_perp))
    along = np.array([-dE_fock[1], dE_fock[0]])
    v_fock = {
        "lagrangian": np.linalg.solve(np.real(1j * V.conj().T @ V), np.real(V.conj().T @ Hpsi_perp)),
        "mclachlan": np.linalg.solve(metric_fock, drive_fock),
        "mcl_conserve_E": along * (along @ drive_fock) / (along @ metric_fock @ along),
    }
    projection_errs = [
        float(np.max(np.abs(v - v_fock[name])))
        for name, v in (("lagrangian", v_lag), ("mclachlan", v_mcl), ("mcl_conserve_E", v_mcl_E))
    ]
    # Exchanging the two labels, as the published legend does, must fail this comparison.
    exchanged_err = float(np.max(np.abs(v_lag - v_fock["mclachlan"])))
    zdot_ex = np.asarray(_sigma4() @ H_op.h @ (T @ zt_test))
    res_diffs = []
    res_vals = {}
    for name, v in (("lagrangian", v_lag), ("mclachlan", v_mcl), ("mcl_conserve_E", v_mcl_E)):
        r_fock = float(np.linalg.norm(V @ v + 1j * Hpsi_perp))
        r_ana = float(np.sqrt(0.5) * np.linalg.norm(T @ v - zdot_ex))
        res_diffs.append(abs(r_fock - r_ana))
        res_vals[name] = r_fock

    # Verify strict error ordering: McLachlan < McLachlan(conserve E) < Lagrangian
    assert res_vals["mclachlan"] < res_vals["mcl_conserve_E"] < res_vals["lagrangian"]
    # Verify exact unitary evolution in Fock space at t = 1.5 matches expm(t K_exact)
    psi_t = scipy_expm(-1j * 1.5 * H_fock) @ fock_ket(np.array([1.0, 0.0]))
    K_ex, _, _ = analytic_generators(eps1, eps2, r, phi)
    z_t = scipy_expm(1.5 * np.asarray(K_ex)) @ (T @ np.array([1.0, 0.0]))
    P_obs = np.asarray(readout_matrix(r))
    qt_op = np.cosh(r) * q1 - np.sinh(r) * q2
    pt_op = np.cosh(r) * p1 + np.sinh(r) * p2
    zt_fock = np.array([np.vdot(psi_t, qt_op @ psi_t).real, np.vdot(psi_t, pt_op @ psi_t).real])
    fock_evol_err = float(np.max(np.abs(zt_fock - P_obs @ z_t)))

    metrics = {
        "gram_error": gram_err,
        "berry_connection_error": berry_err,
        "energy_fock_error": abs(E_fock - E_model),
        "energy_boson_gaussian_error": abs(E_gauss - E_model),
        "number_fock_error": abs(N_fock_val - N_model),
        "dE_fock_error": float(np.max(np.abs(dE_fock - dE_model))),
        "f_im_fock_error": float(np.max(np.abs(fim_fock - fim_model))),
        "projection_fock_error": max(projection_errs),
        "exchanged_labels_error": exchanged_err,
        "residual_fock_error": max(res_diffs),
        "fock_evolution_error": fock_evol_err,
    }
    assert metrics["gram_error"] < 1e-8
    assert metrics["berry_connection_error"] < 1e-9
    assert metrics["energy_fock_error"] < 1e-13
    assert metrics["energy_boson_gaussian_error"] < 1e-14
    assert metrics["number_fock_error"] < 1e-13
    assert metrics["dE_fock_error"] < 1e-8
    assert metrics["f_im_fock_error"] < 1e-8
    assert metrics["projection_fock_error"] < 1e-8
    assert metrics["exchanged_labels_error"] > 0.1
    assert metrics["residual_fock_error"] < 1e-9
    assert metrics["fock_evolution_error"] < 1e-12
    return metrics


def schrodinger_residual(zt: Array, v: Array, H: Ex20Hamiltonian, r: float) -> Array:
    """Exact Hilbert-space instantaneous residual ‖V v + i Q_ψ Ĥ|ψ⟩‖ = √(½) ‖T v − Ω h T z̃‖."""
    T = embedding_matrix(r)
    zdot_exact = _sigma4() @ (H.h @ (T @ zt))
    return jnp.sqrt(0.5) * jnp.linalg.norm(T @ v - zdot_exact)


def simulate_panel(
    panel_id: str,
    title: str,
    r: float,
    phi: float,
    *,
    dt: float = 0.001,
    stride: int = 10,
) -> tuple[dict, pd.DataFrame]:
    """Run Exact, Lagrangian, McLachlan (and Panel a constrained McLachlan) via gaussianx."""
    n_iter = round(T_END / dt)
    assert abs(n_iter * dt - T_END) < 1e-12 and n_iter % stride == 0
    times = np.arange(0, n_iter + 1, stride, dtype=np.float64) * dt

    H = Ex20Hamiltonian.from_params(EPS1, EPS2, phi)
    st0 = Ex20State(jnp.array([1.0, 0.0], dtype=jnp.float64), r=r)
    geom = st0.tangent_geometry()
    T = embedding_matrix(r)
    P_obs = readout_matrix(r)
    P_orth = jnp.linalg.solve(T.T @ T, T.T)

    # 1. Verify project_flow generators against analytic K1 (McLachlan) & K2 (Lagrangian) to < 1e-13
    K_exact, K1, K2 = analytic_generators(EPS1, EPS2, r, phi)

    def vel_lag(zt: Array) -> Array:
        dE = jax.grad(lambda x: H.energy(Ex20State(x, r=r)))(zt)
        return project_flow(geom, dE, principle="lagrangian")

    def vel_mcl(zt: Array) -> Array:
        dE = jax.grad(lambda x: H.energy(Ex20State(x, r=r)))(zt)
        f_im = Ex20State(zt, r=r).imaginary_force(H)
        return project_flow(geom, dE, principle="mclachlan", f_im=f_im)

    K_lag = jax.jacfwd(vel_lag)(jnp.zeros(2, dtype=jnp.float64))
    K_mcl = jax.jacfwd(vel_mcl)(jnp.zeros(2, dtype=jnp.float64))
    np.testing.assert_allclose(K_lag, K2, atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(K_mcl, K1, atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(P_obs @ K_exact @ T, K2, atol=1e-14, rtol=1e-14)
    np.testing.assert_allclose(P_orth @ K_exact @ T, K1, atol=1e-14, rtol=1e-14)

    # Verify Kähler defect = tanh^2(2r)
    defect = float(kahler_defect(geom.metric, geom.symplectic))
    np.testing.assert_allclose(defect, np.tanh(2.0 * r) ** 2, atol=1e-14)

    # 2. Exact evolution via exact skew-symmetric eigendecomposition of K_exact
    #    (cross-checked against gaussianx BosonGaussian + Harmonic)
    z0 = st0.displacement()
    e_k, U_k = jnp.linalg.eigh(-1j * K_exact)
    z_exact = jax.vmap(
        lambda t: jnp.real(U_k @ (jnp.exp(1j * t * e_k) * (U_k.conj().T @ z0)))
    )(jnp.asarray(times))
    zt_exact = z_exact @ P_obs.T
    E_exact = 0.5 * jnp.einsum("ti,ij,tj->t", z_exact, H.h, z_exact)
    N_exact = 0.5 * jnp.sum(z_exact * z_exact, axis=-1)

    _, gauss_traj = driver.RealTime(H.to_harmonic(), st0.to_boson_gaussian(), dt=dt).trajectory(
        n_iter, lambda s, _H, _s0: P_obs @ (s.Delta_R / jnp.sqrt(2.0)), stride=stride
    )
    boson_gaussian_err = float(jnp.max(jnp.abs(gauss_traj - zt_exact)))
    assert boson_gaussian_err < 1e-12

    # 3. Variational evolutions directly through `driver.RealTime` + `PhasedState` (`track_phase=True`)
    def observe_phased(ph: PhasedState[Ex20State], H_op: Ex20Hamiltonian, _init):
        raw = ph.state
        return (
            raw.zt,
            H_op.energy(raw),
            raw.particle_number(),
            ph.phase,
        )

    _, (zt_lag, E_lag, N_lag, phi_lag) = driver.RealTime(
        H, st0, dt=dt, principle="lagrangian", track_phase=True
    ).trajectory(n_iter, observe_phased, stride=stride)

    _, (zt_mcl, E_mcl, N_mcl, phi_mcl) = driver.RealTime(
        H, st0, dt=dt, principle="mclachlan", track_phase=True
    ).trajectory(n_iter, observe_phased, stride=stride)

    # Cross-check driver trajectories against exact closed-form exp(t K2) and exp(t K1) to < 1e-13
    def _exp_2x2_offdiag(K: Array, t_arr: Array, zt_init: Array) -> Array:
        ap, am = K[0, 1], K[1, 0]
        w = jnp.sqrt(-ap * am)
        c, s = jnp.cos(w * t_arr), jnp.sin(w * t_arr)
        q_t = c * zt_init[0] + (ap / w) * s * zt_init[1]
        p_t = (am / w) * s * zt_init[0] + c * zt_init[1]
        return jnp.stack([q_t, p_t], axis=-1)

    zt_lag_ana = _exp_2x2_offdiag(K2, jnp.asarray(times), st0.zt)
    zt_mcl_ana = _exp_2x2_offdiag(K1, jnp.asarray(times), st0.zt)
    lag_traj_err = float(jnp.max(jnp.abs(zt_lag - zt_lag_ana)))
    mcl_traj_err = float(jnp.max(jnp.abs(zt_mcl - zt_mcl_ana)))
    assert lag_traj_err < 1e-12
    assert mcl_traj_err < 1e-12

    # Check conservation laws to machine/RK4 precision
    E0 = float(H.energy(st0))
    N0 = float(st0.particle_number())
    assert float(jnp.max(jnp.abs(E_exact - E0))) < 1e-13
    assert float(jnp.max(jnp.abs(N_exact - N0))) < 1e-13
    assert float(jnp.max(jnp.abs(E_lag - E0))) < 1e-12
    assert float(jnp.max(jnp.abs(N_mcl - N0))) < 1e-12

    # Compute instantaneous Schrödinger projection residuals and geometric Berry phase φ_geom = φ + ∫ E dt
    v_lag_t = zt_lag @ K2.T
    v_mcl_t = zt_mcl @ K1.T
    err_lag = jax.vmap(lambda zt, v: schrodinger_residual(zt, v, H, r))(zt_lag, v_lag_t)
    err_mcl = jax.vmap(lambda zt, v: schrodinger_residual(zt, v, H, r))(zt_mcl, v_mcl_t)

    # Integrate geometric Berry phase φ_geom(t) = -∫ A(z̃)·z̃̇ dt directly along trajectory
    # Verify identity φ_total(t) == φ_geom(t) - ∫ E(t) dt (from berry_phase_rhs)
    def berry_rate(zt: Array, v: Array) -> Array:
        return -jnp.dot(Ex20State(zt, r=r).berry_connection(), v)

    dt_sample = dt * stride
    br_lag = jax.vmap(berry_rate)(zt_lag, v_lag_t)
    br_mcl = jax.vmap(berry_rate)(zt_mcl, v_mcl_t)
    # Cumulative trapezoidal integral for φ_geom(t) and dynamic phase -∫ E dt
    geom_lag = jnp.concatenate([jnp.zeros(1), jnp.cumsum(0.5 * (br_lag[:-1] + br_lag[1:]) * dt_sample)])
    geom_mcl = jnp.concatenate([jnp.zeros(1), jnp.cumsum(0.5 * (br_mcl[:-1] + br_mcl[1:]) * dt_sample)])
    dyn_mcl = -jnp.concatenate([jnp.zeros(1), jnp.cumsum(0.5 * (E_mcl[:-1] + E_mcl[1:]) * dt_sample)])
    assert float(jnp.max(jnp.abs(phi_lag))) < 1e-12  # Exact Berry + dynamic cancellation
    assert float(jnp.max(jnp.abs((geom_mcl + dyn_mcl) - phi_mcl))) < 1e-5
    # Exact instantaneous berry_phase_rhs check at t = 0:
    np.testing.assert_allclose(
        berry_phase_rhs(st0.berry_connection(), v_lag_t[0], H.energy(st0)),
        0.0,
        atol=1e-14,
    )

    # 4. Energy-constrained McLachlan via `conserve_projector` / `driver.RealTime(..., conserve=(H,))`
    zt_mcl_E = E_mcl_E = N_mcl_E = phi_mcl_E = err_mcl_E = geom_mcl_E = None
    err_at_lag_mcl = err_at_lag_mcl_E = None
    if panel_id == "a":
        _, (zt_mcl_E, E_mcl_E, N_mcl_E, phi_mcl_E) = driver.RealTime(
            H, st0, dt=dt, principle="mclachlan", conserve=(H,), track_phase=True
        ).trajectory(n_iter, observe_phased, stride=stride)
        assert float(jnp.max(jnp.abs(E_mcl_E - E0))) < 1e-12

        def vel_mcl_E(zt: Array) -> Array:
            dE = jax.grad(lambda x: H.energy(Ex20State(x, r=r)))(zt)
            f_im = Ex20State(zt, r=r).imaginary_force(H)
            P_tilde = conserve_projector(geom.metric, dE)
            v_unc = project_flow(geom, dE, principle="mclachlan", f_im=f_im)
            return P_tilde @ v_unc

        v_mcl_E_t = jax.vmap(vel_mcl_E)(zt_mcl_E)
        err_mcl_E = jax.vmap(lambda zt, v: schrodinger_residual(zt, v, H, r))(zt_mcl_E, v_mcl_E_t)
        br_mcl_E = jax.vmap(berry_rate)(zt_mcl_E, v_mcl_E_t)
        geom_mcl_E = jnp.concatenate(
            [jnp.zeros(1), jnp.cumsum(0.5 * (br_mcl_E[:-1] + br_mcl_E[1:]) * dt_sample)]
        )
        # Same-state comparison along zt_lag(t): McLachlan <= McL(conserve E) < Lagrangian at every t
        v_mcl_at_lag = zt_lag @ K1.T
        v_mcl_E_at_lag = jax.vmap(vel_mcl_E)(zt_lag)
        err_at_lag_mcl = jax.vmap(lambda zt, v: schrodinger_residual(zt, v, H, r))(zt_lag, v_mcl_at_lag)
        err_at_lag_mcl_E = jax.vmap(lambda zt, v: schrodinger_residual(zt, v, H, r))(zt_lag, v_mcl_E_at_lag)
        assert bool(jnp.all(err_at_lag_mcl <= err_at_lag_mcl_E + 1e-12))
        assert bool(jnp.all(err_at_lag_mcl_E < err_lag - 0.05))

    # Build tidy dataframe for this panel
    data = {
        "panel": panel_id,
        "r": r,
        "phi": phi,
        "t": times,
        "q_exact": np.asarray(zt_exact[:, 0]),
        "p_exact": np.asarray(zt_exact[:, 1]),
        "q_lagrangian": np.asarray(zt_lag[:, 0]),
        "p_lagrangian": np.asarray(zt_lag[:, 1]),
        "q_mclachlan": np.asarray(zt_mcl[:, 0]),
        "p_mclachlan": np.asarray(zt_mcl[:, 1]),
        "E_exact": np.asarray(E_exact),
        "E_lagrangian": np.asarray(E_lag),
        "E_mclachlan": np.asarray(E_mcl),
        "N_exact": np.asarray(N_exact),
        "N_lagrangian": np.asarray(N_lag),
        "N_mclachlan": np.asarray(N_mcl),
        "err_lagrangian": np.asarray(err_lag),
        "err_mclachlan": np.asarray(err_mcl),
        "phi_total_lagrangian": np.asarray(phi_lag),
        "phi_total_mclachlan": np.asarray(phi_mcl),
        "phi_geom_lagrangian": np.asarray(geom_lag),
        "phi_geom_mclachlan": np.asarray(geom_mcl),
    }
    if panel_id == "a":
        data |= {
            "q_mcl_conserve_E": np.asarray(zt_mcl_E[:, 0]),
            "p_mcl_conserve_E": np.asarray(zt_mcl_E[:, 1]),
            "E_mcl_conserve_E": np.asarray(E_mcl_E),
            "N_mcl_conserve_E": np.asarray(N_mcl_E),
            "err_mcl_conserve_E": np.asarray(err_mcl_E),
            "err_at_lag_mclachlan": np.asarray(err_at_lag_mcl),
            "err_at_lag_mcl_conserve_E": np.asarray(err_at_lag_mcl_E),
            "phi_total_mcl_conserve_E": np.asarray(phi_mcl_E),
            "phi_geom_mcl_conserve_E": np.asarray(geom_mcl_E),
        }
    else:
        nan = np.full_like(times, np.nan)
        for key in (
            "q_mcl_conserve_E",
            "p_mcl_conserve_E",
            "E_mcl_conserve_E",
            "N_mcl_conserve_E",
            "err_mcl_conserve_E",
            "err_at_lag_mclachlan",
            "err_at_lag_mcl_conserve_E",
            "phi_total_mcl_conserve_E",
            "phi_geom_mcl_conserve_E",
        ):
            data[key] = nan

    a1p = float(K1[0, 1])
    a2p = float(K2[0, 1])
    a2m = float(K2[1, 0])
    summary = {
        "panel": panel_id,
        "title": title,
        "r": r,
        "phi": phi,
        "kahler_defect": defect,
        "a1_plus": a1p,
        "omega1": a1p,
        "a2_plus": a2p,
        "a2_minus": a2m,
        "omega2": float(np.sqrt(-a2p * a2m)),
        "ellipse_ratio": float(np.sqrt(-a2m / a2p)),
        "E_10": E0,
        "E_01": 0.5 * a2p,
        "N_0": N0,
        "zt_end_exact": (float(zt_exact[-1, 0]), float(zt_exact[-1, 1])),
        "zt_end_lag": (float(zt_lag[-1, 0]), float(zt_lag[-1, 1])),
        "zt_end_mcl": (float(zt_mcl[-1, 0]), float(zt_mcl[-1, 1])),
        "lag_traj_err": lag_traj_err,
        "mcl_traj_err": mcl_traj_err,
        "boson_gaussian_err": boson_gaussian_err,
    }
    return summary, pd.DataFrame(data)


def _add_arrowheads(ax, t: np.ndarray, q: np.ndarray, p: np.ndarray, color: str, zorder: int):
    """Place crisp vector arrowheads at t in {1.5, 3.0, 4.5} oriented along local velocity."""
    for t_mark in ARROW_TIMES:
        idx = int(np.argmin(np.abs(t - t_mark)))
        if idx == 0:
            dq, dp = q[1] - q[0], p[1] - p[0]
        elif idx == len(t) - 1:
            dq, dp = q[-1] - q[-2], p[-1] - p[-2]
        else:
            dq, dp = q[idx + 1] - q[idx - 1], p[idx + 1] - p[idx - 1]
        norm = float(np.hypot(dq, dp))
        if norm == 0.0:
            continue
        # Step slightly back from exact marker point so the arrow tip sits cleanly at t_mark
        step = 0.045
        tip = (float(q[idx]), float(p[idx]))
        tail = (float(q[idx] - step * dq / norm), float(p[idx] - step * dp / norm))
        ax.annotate(
            "",
            xy=tip,
            xytext=tail,
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.45,head_width=0.26",
                lw=0.0,
                facecolor=color,
                edgecolor=color,
                shrinkA=0,
                shrinkB=0,
            ),
            zorder=zorder,
        )


@plotting.style()
def plot_fig4_principles(df: pd.DataFrame, path: Path):
    """Plot 1×4 phase-space comparison reproducing 2004.01015 Fig. 4 with corrected labels."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(10.2, 3.05))
    axes = fig.subplots(1, 4, sharex=True, sharey=True)

    handles, labels = None, None
    for ax, (pid, title, r, phi) in zip(axes, PANELS):
        sub = df[df["panel"] == pid]
        t = sub["t"].to_numpy()
        ax.axhline(0.0, color=plotting.GRAY, lw=0.45, alpha=0.5, zorder=0)
        ax.axvline(0.0, color=plotting.GRAY, lw=0.45, alpha=0.5, zorder=0)

        # Slightly widen Exact in (d) where all three trajectories overlap identically
        lw_exact = 2.2 if pid == "d" else 1.35
        (h_ex,) = ax.plot(
            sub["q_exact"],
            sub["p_exact"],
            color=plotting.INK,
            lw=lw_exact,
            label="Exact",
            zorder=2,
        )
        (h_lag,) = ax.plot(
            sub["q_lagrangian"],
            sub["p_lagrangian"],
            color=plotting.RUST,
            lw=1.35,
            label="Lagrangian (conserves $E$)",
            zorder=3,
        )
        (h_mcl,) = ax.plot(
            sub["q_mclachlan"],
            sub["p_mclachlan"],
            color=plotting.BLUE,
            lw=1.35,
            ls=(0, (4.2, 2.2)),
            label=r"McLachlan (conserves $\langle\hat{N}\rangle$)",
            zorder=4,
        )
        _add_arrowheads(ax, t, sub["q_exact"].to_numpy(), sub["p_exact"].to_numpy(), plotting.INK, zorder=5)
        _add_arrowheads(ax, t, sub["q_lagrangian"].to_numpy(), sub["p_lagrangian"].to_numpy(), plotting.RUST, zorder=6)
        _add_arrowheads(ax, t, sub["q_mclachlan"].to_numpy(), sub["p_mclachlan"].to_numpy(), plotting.BLUE, zorder=7)

        if handles is None:
            handles = [h_ex, h_lag, h_mcl]
            labels = [h.get_label() for h in handles]

        ax.set_title(f"({pid}) {title}", loc="left", fontsize=9.2, pad=5)
        ax.text(
            0.96,
            0.95,
            rf"$r={r:g},\ \phi={phi:g}$",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=7.8,
            color=plotting.GRAY,
        )
        ax.set(
            xlim=(-1.3, 1.3),
            ylim=(-1.3, 1.3),
            xticks=[-1.0, -0.5, 0.0, 0.5, 1.0],
            yticks=[-1.0, -0.5, 0.0, 0.5, 1.0],
            xlabel=r"$\tilde{q}$",
        )
        ax.set_aspect("equal", adjustable="box")
        ax.spines["top"].set_visible(True)
        ax.spines["right"].set_visible(True)

    axes[0].set_ylabel(r"$\tilde{p}$")
    fig.legend(
        handles,
        labels,
        loc="outside upper center",
        ncol=3,
        frameon=False,
        fontsize=8.5,
        columnspacing=1.8,
        handlelength=2.2,
    )
    plotting.savefig(fig, path)


@plotting.style()
def plot_fig4_diagnostics(df: pd.DataFrame, path: Path):
    """Plot 3-column quantitative diagnostics for Panel (a) (r = 0.3, phi = 0.3)."""
    from matplotlib.figure import Figure

    sub = df[df["panel"] == "a"]
    t = sub["t"].to_numpy()

    fig = Figure(figsize=(10.2, 3.35))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.0, 1.0, 1.08], height_ratios=[1.0, 1.0])
    ax_E = fig.add_subplot(gs[:, 0])
    ax_N = fig.add_subplot(gs[:, 1])
    ax_err = fig.add_subplot(gs[0, 2])
    ax_phi = fig.add_subplot(gs[1, 2], sharex=ax_err)

    # Left: Energy E(t)
    ax_E.plot(t, sub["E_exact"], color=plotting.INK, lw=2.2, label="Exact", zorder=2)
    ax_E.plot(t, sub["E_lagrangian"], color=plotting.RUST, lw=1.35, label="Lagrangian", zorder=3)
    ax_E.plot(
        t,
        sub["E_mcl_conserve_E"],
        color=plotting.TEAL,
        lw=1.35,
        ls=(0, (1.6, 1.4)),
        label="McLachlan (conserve $E$)",
        zorder=4,
    )
    ax_E.plot(
        t,
        sub["E_mclachlan"],
        color=plotting.BLUE,
        lw=1.35,
        ls=(0, (4.2, 2.2)),
        label="McLachlan",
        zorder=5,
    )
    ax_E.set_title("(a) Energy $E(t)$", loc="left", fontsize=9.2)
    ax_E.set(xlabel="$t$", ylabel=r"$E(t)$", xlim=(0.0, T_END), ylim=(0.56, 0.80))
    ax_E.annotate(
        r"$E_0 = 0.5929$",
        xy=(2.2, 0.5929),
        xytext=(2.2, 0.568),
        ha="center",
        fontsize=7.6,
        color=plotting.RUST,
    )
    ax_E.annotate(
        r"$E_{\max} = 0.7726$",
        xy=(1.84, 0.7726),
        xytext=(2.75, 0.778),
        ha="left",
        fontsize=7.6,
        color=plotting.BLUE,
    )

    # Middle: Particle number <N(t)>
    ax_N.plot(t, sub["N_exact"], color=plotting.INK, lw=2.2, zorder=2)
    ax_N.plot(
        t,
        sub["N_mclachlan"],
        color=plotting.BLUE,
        lw=1.35,
        ls=(0, (4.2, 2.2)),
        zorder=4,
    )
    ax_N.plot(t, sub["N_lagrangian"], color=plotting.RUST, lw=1.35, zorder=3)
    ax_N.plot(
        t,
        sub["N_mcl_conserve_E"],
        color=plotting.TEAL,
        lw=1.35,
        ls=(0, (1.6, 1.4)),
        zorder=5,
    )
    ax_N.set_title(r"(b) Particle number $\langle\hat{N}(t)\rangle$", loc="left", fontsize=9.2)
    ax_N.set(xlabel="$t$", ylabel=r"$\langle\hat{N}(t)\rangle$", xlim=(0.0, T_END), ylim=(0.43, 0.625))
    ax_N.annotate(
        r"$N_0 = \frac{1}{2}\cosh 2r = 0.5927$",
        xy=(2.25, 0.5927),
        xytext=(2.25, 0.604),
        ha="center",
        fontsize=7.6,
        color=plotting.BLUE,
    )

    # Right top: Instantaneous Schrödinger projection error ‖(∂_t + i H)|ψ⟩‖ at the same state z̃_Lag(t)
    ax_err.plot(t, sub["err_lagrangian"], color=plotting.RUST, lw=1.35)
    ax_err.plot(t, sub["err_at_lag_mcl_conserve_E"], color=plotting.TEAL, lw=1.35, ls=(0, (1.6, 1.4)))
    ax_err.plot(t, sub["err_at_lag_mclachlan"], color=plotting.BLUE, lw=1.35, ls=(0, (4.2, 2.2)))
    ax_err.set_title(r"(c) Local error at $\tilde{z}_{\mathrm{Lag}}(t)$ & phase", loc="left", fontsize=9.2)
    ax_err.set(ylabel=r"$\|(\partial_t+i\hat{H})|\psi\rangle\|$", xlim=(0.0, T_END), ylim=(0.34, 0.94))
    ax_err.set_yticks([0.4, 0.6, 0.8])
    ax_err.tick_params(labelbottom=False)

    # Right bottom: Geometric Berry phase φ_geom(t) and total phase φ(t) via PhasedState
    ax_phi.axhline(0.0, color=plotting.GRAY, lw=0.45, alpha=0.5, zorder=0)
    ax_phi.plot(t, sub["phi_geom_lagrangian"], color=plotting.RUST, lw=1.25)
    ax_phi.plot(t, sub["phi_geom_mclachlan"], color=plotting.BLUE, lw=1.25, ls=(0, (4.2, 2.2)))
    ax_phi.plot(t, sub["phi_total_lagrangian"], color=plotting.RUST, lw=1.0, alpha=0.75, ls=":")
    ax_phi.plot(t, sub["phi_total_mclachlan"], color=plotting.BLUE, lw=1.15, alpha=0.9, ls="-.")
    ax_phi.text(2.55, 2.15, r"$\varphi_{\mathrm{geom}}$ (Lag)", fontsize=7.2, color=plotting.RUST, ha="center")
    ax_phi.text(3.75, 1.05, r"$\varphi_{\mathrm{geom}}$ (McL)", fontsize=7.2, color=plotting.BLUE, ha="center")
    ax_phi.text(3.65, 0.16, r"$\varphi_{\mathrm{tot}}=0$ (Lag)", fontsize=7.1, color=plotting.RUST, ha="center")
    ax_phi.text(3.25, -1.48, r"$\varphi_{\mathrm{tot}}$ (McL)", fontsize=7.2, color=plotting.BLUE, ha="center")
    ax_phi.set(xlabel="$t$", ylabel="Phase (rad)", xlim=(0.0, T_END), ylim=(-1.75, 3.1))
    ax_phi.set_yticks([-1.0, 0.0, 1.0, 2.0, 3.0])

    handles, labels = ax_E.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="outside upper center",
        ncol=4,
        frameon=False,
        fontsize=8.3,
        columnspacing=1.5,
        handlelength=2.1,
    )
    plotting.savefig(fig, path)


def main(
    dt: float = 0.001,
    stride: int = 10,
    output: Path = HERE,
    plot_only: bool = False,
):
    """Run all 4 panels of 2004.01015 Fig. 4, verify against Fock space, and save PDFs + CSV."""
    with jax.enable_x64():
        output.mkdir(parents=True, exist_ok=True)
        csv_path = output / "fig4_trajectories.csv"
        if not plot_only:
            fock_metrics = verify_fock_first_principles()
            print("Independent 256-dim Fock-space verification (Panel a, z̃=(0.8, -0.5)):")
            for k, v in fock_metrics.items():
                print(f"  {k:28s} = {v:.3e}")

            summaries = []
            frames = []
            for pid, title, r, phi in PANELS:
                summary, frame = simulate_panel(pid, title, r, phi, dt=dt, stride=stride)
                summaries.append(summary)
                frames.append(frame)

            full_df = pd.concat(frames, ignore_index=True)
            full_df.to_csv(csv_path, index=False, lineterminator="\n", float_format="%.12g")

            print("\nVerified 12-digit summary table (2004.01015 Fig. 4, ε₁=1, ε₂=2, t∈[0, 4.5]):")
            for s in summaries:
                print(
                    f"  ({s['panel']}) r={s['r']:.1f}, phi={s['phi']:.1f} | "
                    f"defect={s['kahler_defect']:.12f} | "
                    f"w1(McL)={s['omega1']:.12f} | "
                    f"w2(Lag)={s['omega2']:.12f} (a2+={s['a2_plus']:.12f}, a2-={s['a2_minus']:.12f}, b/a={s['ellipse_ratio']:.12f}) | "
                    f"E(1,0)={s['E_10']:.12f}, E(0,1)={s['E_01']:.12f}, N0={s['N_0']:.12f}"
                )
                print(
                    f"      zt(4.5): exact=({s['zt_end_exact'][0]:+.12f}, {s['zt_end_exact'][1]:+.12f}) | "
                    f"Lag=({s['zt_end_lag'][0]:+.12f}, {s['zt_end_lag'][1]:+.12f}) | "
                    f"McL=({s['zt_end_mcl'][0]:+.12f}, {s['zt_end_mcl'][1]:+.12f})"
                )
                print(
                    f"      max errs: lag={s['lag_traj_err']:.2e}, mcl={s['mcl_traj_err']:.2e}, "
                    f"boson_gaussian={s['boson_gaussian_err']:.2e}"
                )
            # Also print Panel (a) constrained McLachlan summary
            sub_a = full_df[full_df["panel"] == "a"]
            print(
                f"\nPanel (a) diagnostics: E_McL in [{sub_a['E_mclachlan'].min():.12f}, {sub_a['E_mclachlan'].max():.12f}], "
                f"N_Lag in [{sub_a['N_lagrangian'].min():.12f}, {sub_a['N_lagrangian'].max():.12f}], "
                f"E_McL_conserve_E drift={np.max(np.abs(sub_a['E_mcl_conserve_E'] - sub_a['E_exact'].iloc[0])):.2e}"
            )
            print(
                f"  mean Schrodinger error (same state z̃_Lag): McL={sub_a['err_at_lag_mclachlan'].mean():.12f}, "
                f"McL(conserve E)={sub_a['err_at_lag_mcl_conserve_E'].mean():.12f}, "
                f"Lag={sub_a['err_lagrangian'].mean():.12f}"
            )
            print(
                f"  mean Schrodinger error (own trajectory):   McL={sub_a['err_mclachlan'].mean():.12f}, "
                f"McL(conserve E)={sub_a['err_mcl_conserve_E'].mean():.12f}, "
                f"Lag={sub_a['err_lagrangian'].mean():.12f}"
            )
            print(
                f"  t=4.5 phases (rad): phi_geom(Lag)={sub_a['phi_geom_lagrangian'].iloc[-1]:.12f}, "
                f"phi_tot(Lag)={sub_a['phi_total_lagrangian'].iloc[-1]:.3e}, "
                f"phi_geom(McL)={sub_a['phi_geom_mclachlan'].iloc[-1]:.12f}, "
                f"phi_tot(McL)={sub_a['phi_total_mclachlan'].iloc[-1]:.12f}"
            )

        df = pd.read_csv(csv_path)
        plot_fig4_principles(df, output / "fig4_principles.pdf")
        plot_fig4_diagnostics(df, output / "fig4_diagnostics.pdf")
        print(f"\nSaved {csv_path}, {output / 'fig4_principles.pdf'}, {output / 'fig4_diagnostics.pdf'}")


if __name__ == "__main__":
    tyro.cli(main)
