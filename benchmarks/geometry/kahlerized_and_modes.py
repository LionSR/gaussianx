"""4D partially Kähler 3-way divergence & 2004.01015 Sec. IV.B–C spectra and linear response.

Part A (4D partially Kähler 3-mode coherent manifold):
  Embeds 4 real parameters z̃ = (q̃_K, p̃_K, q̃_NK, p̃_NK) into 3 bosonic modes:
  mode 1 spans a 2D Kähler subplane (c = 1), while modes 2–3 span the Example 20
  non-Kähler plane (c = sech 2r < 1). Under a coupled 3-mode Hamiltonian, all three
  variational principles (`lagrangian`, `mclachlan`, `kahlerized`) diverge cleanly:
    - `lagrangian`: evolves all 4 coordinates, conserves E, violates ⟨N̂⟩.
    - `mclachlan`: evolves all 4 coordinates with minimal local Hilbert error,
      conserves ⟨N̂⟩, violates E.
    - `kahlerized`: projects intrinsically onto the c = 1 Kähler subspace (freezing
      the non-Kähler sector while oscillating nontrivially in the Kähler plane),
      conserving E, with Lagrangian and McLachlan agreeing on that subplane.
  Coordinate invariance of all three principles under GL(4) mixing is verified.

Part B (2004.01015 Sec. IV.B–C: spectra & linear response):
  Z_2-symmetric Holstein dimer H = −t(c₀†c₁ + c₁†c₀) + ω b†b + g x (n₀ − n₁)
  (t = 0.6, ω = 1.0, exact mean-field critical point g_c = √(ω t / 2) ≈ 0.5477)
  on pure `ProductGaussian`. Compares:
    1. Linearized TDVP collective modes `lin.modes()` (softening to ω_1 → 0 at g_c)
    2. Projected tangent-space Ritz modes `lin.projected_modes()` (gapped at g_c;
       verified Courant–Fischer–Weyl upper bounds against exact Fock diagonalization)
    3. Frozen mean-field quasiparticles `tangent.quasiparticle_energies(H, state)`
    4. Retarded linear response χ_xx(ω + iη) at g = 0.45 via `lin.susceptibility`,
       spectral sum from `lin.response_weights` (exact f-sum rule ∑ ω_n W_n = ω),
       `linear_response.flow_susceptibility`, and direct real-time weak-kick
       simulation through `driver.RealTime`.
"""

from dataclasses import dataclass, field
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
import tyro
from jax import Array

from gaussianx import driver, operator, plotting, vqs
from gaussianx.geometry import TangentGeometry, kahler_defect, project_flow
from gaussianx.observable import linear_response, tangent

HERE = Path(__file__).parent

# Part A parameters (4D partially Kähler 3-mode manifold)
R_NK = 0.45
T_END_4D = 6.0
H0_3MODE = np.array(
    [[1.0, 0.45, 0.15], [0.45, 1.5, -0.40], [0.15, -0.40, 2.2]],
    dtype=np.float64,
)
ZT0_4D = np.array([0.7, 0.0, 0.9, 0.0], dtype=np.float64)

# Part B parameters (Z_2-symmetric Holstein dimer)
HOP = 0.6
OMEGA_B = 1.0
G_CRIT = float(np.sqrt(0.5 * OMEGA_B * HOP))  # sqrt(0.3) = 0.5477225575051661
G_RESPONSE = 0.45
ETA_RESPONSE = 0.08

TEAL = "#1F7A6E"


def _sigma6(dtype=jnp.float64) -> Array:
    z3 = jnp.zeros((3, 3), dtype=dtype)
    i3 = jnp.eye(3, dtype=dtype)
    return jnp.block([[z3, i3], [-i3, z3]])


def embedding_4d(r: float) -> Array:
    """6×4 coherent embedding T_4: (q_K, p_K) in mode 1 (c=1) + (q_NK, p_NK) in modes 2–3."""
    cr, sr = np.cosh(r), np.sinh(r)
    return jnp.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, cr, 0.0],
            [0.0, 0.0, sr, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, cr],
            [0.0, 0.0, 0.0, -sr],
        ],
        dtype=jnp.float64,
    )


def readout_4d(r: float) -> Array:
    """4×6 canonical observable readout P_4 with P_4 T_4 = I_4."""
    cr, sr = np.cosh(r), np.sinh(r)
    return jnp.array(
        [
            [1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
            [0.0, cr, -sr, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 0.0, cr, sr],
        ],
        dtype=jnp.float64,
    )


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class PartialKahlerState:
    """4D partially Kähler coherent submanifold z = T_4(r) z̃ in 3 bosonic modes."""

    zt: Array
    r: float = field(default=R_NK, metadata={"static": True})
    sector = "partial_kahler_4d"

    def displacement(self) -> Array:
        return embedding_4d(self.r) @ self.zt

    def particle_number(self) -> Array:
        z = self.displacement()
        return 0.5 * jnp.dot(z, z)

    def tangent_geometry(self) -> TangentGeometry:
        T = embedding_4d(self.r)
        return TangentGeometry(T.T @ T, T.T @ _sigma6() @ T)

    def imaginary_force(self, H: "ThreeModeHamiltonian") -> Array:
        T = embedding_4d(self.r)
        return T.T @ _sigma6() @ (H.h6 @ (T @ self.zt))


@jax.tree_util.register_dataclass
@dataclass(frozen=True, slots=True, eq=False)
class ThreeModeHamiltonian:
    """Normal-ordered coupled 3-mode quadratic Hamiltonian Ĥ = ½ h_ab ξ̂^a ξ̂^b − ½ tr h_0."""

    h6: Array
    sector = "partial_kahler_4d"

    @classmethod
    def default(cls) -> "ThreeModeHamiltonian":
        h0 = jnp.asarray(H0_3MODE, dtype=jnp.float64)
        z3 = jnp.zeros((3, 3), dtype=jnp.float64)
        return cls(jnp.block([[h0, z3], [z3, h0]]))

    def energy(self, state: PartialKahlerState) -> Array:
        z = state.displacement()
        return 0.5 * (z @ self.h6 @ z)


def run_part_a_4d(*, dt: float = 0.002, stride: int = 10) -> dict:
    """Simulate 4D partially Kähler 3-way divergence and verify GL(4) invariance."""
    n_iter = round(T_END_4D / dt)
    assert abs(n_iter * dt - T_END_4D) < 1e-12 and n_iter % stride == 0
    times = np.arange(0, n_iter + 1, stride, dtype=np.float64) * dt

    H = ThreeModeHamiltonian.default()
    st0 = PartialKahlerState(jnp.asarray(ZT0_4D), r=R_NK)
    geom = st0.tangent_geometry()
    T = embedding_4d(R_NK)
    P = readout_4d(R_NK)
    np.testing.assert_allclose(P @ T, np.eye(4), atol=1e-14)

    # Verify exact Kähler spectrum [1, 1, sech(2r), sech(2r)] and defect tanh^2(2r)
    c_spec = np.asarray(geom.kahler_spectrum())
    c_expected = np.array([1.0, 1.0, 1.0 / np.cosh(2.0 * R_NK), 1.0 / np.cosh(2.0 * R_NK)])
    np.testing.assert_allclose(c_spec, c_expected, atol=1e-14)
    defect = float(kahler_defect(geom.metric, geom.symplectic))
    np.testing.assert_allclose(defect, np.tanh(2.0 * R_NK) ** 2, atol=1e-14)

    # Verify GL(4) coordinate invariance for ALL THREE principles (lagrangian, mclachlan, kahlerized)
    dE0 = jax.grad(lambda zt: H.energy(PartialKahlerState(zt, r=R_NK)))(st0.zt)
    fim0 = st0.imaginary_force(H)
    rng = np.random.default_rng(7)
    A_gl = jnp.asarray(rng.normal(size=(4, 4)) + 2.5 * np.eye(4))
    geom_gl = TangentGeometry(A_gl.T @ geom.metric @ A_gl, A_gl.T @ geom.symplectic @ A_gl)
    gl_errs = {}
    for princ in ("lagrangian", "mclachlan", "kahlerized"):
        v_raw = project_flow(
            geom, dE0, principle=princ, f_im=fim0 if princ == "mclachlan" else None
        )
        v_gl = project_flow(
            geom_gl,
            A_gl.T @ dE0,
            principle=princ,
            f_im=(A_gl.T @ fim0) if princ == "mclachlan" else None,
        )
        gl_errs[princ] = float(jnp.max(jnp.abs(A_gl @ v_gl - v_raw)))
        assert gl_errs[princ] < 1e-12

    # Exact 3-mode evolution via skew-symmetric eigendecomposition
    K_ex = _sigma6() @ H.h6
    e_k, U_k = jnp.linalg.eigh(-1j * K_ex)
    z0 = st0.displacement()
    z_ex = jax.vmap(
        lambda t: jnp.real(U_k @ (jnp.exp(1j * t * e_k) * (U_k.conj().T @ z0)))
    )(jnp.asarray(times))
    zt_ex = np.asarray(z_ex @ P.T)
    E_ex = np.asarray(0.5 * jnp.einsum("ti,ij,tj->t", z_ex, H.h6, z_ex))
    N_ex = np.asarray(0.5 * jnp.sum(z_ex * z_ex, axis=-1))

    def observe(s: PartialKahlerState, H_op: ThreeModeHamiltonian, _s0):
        return s.zt, H_op.energy(s), s.particle_number()

    trajs = {"exact": (zt_ex, E_ex, N_ex)}
    for princ in ("lagrangian", "mclachlan", "kahlerized"):
        _, (zt_p, E_p, N_p) = driver.RealTime(H, st0, dt=dt, principle=princ).trajectory(
            n_iter, observe, stride=stride
        )
        trajs[princ] = (np.asarray(zt_p), np.asarray(E_p), np.asarray(N_p))

    E0, N0 = float(E_ex[0]), float(N_ex[0])
    # Assertions:
    # 1. Energy conservation for exact, lagrangian, kahlerized; non-conservation for mclachlan
    assert np.max(np.abs(trajs["lagrangian"][1] - E0)) < 1e-11
    assert np.max(np.abs(trajs["kahlerized"][1] - E0)) < 1e-11
    assert np.ptp(trajs["mclachlan"][1]) > 0.25
    # 2. Particle number conservation for exact and mclachlan; violation for lagrangian and kahlerized
    assert np.max(np.abs(trajs["mclachlan"][2] - N0)) < 1e-11
    assert np.ptp(trajs["lagrangian"][2]) > 0.20
    # 3. Kählerized freezes the non-Kähler sector (c < 1) identically while evolving Kähler sector!
    assert np.max(np.abs(trajs["kahlerized"][0][:, 2:] - ZT0_4D[2:])) < 1e-14
    assert np.ptp(trajs["kahlerized"][0][:, 0]) > 1.0
    # 4. All three variational principles diverge cleanly from each other
    d_lm = float(np.max(np.linalg.norm(trajs["lagrangian"][0] - trajs["mclachlan"][0], axis=-1)))
    d_lk = float(np.max(np.linalg.norm(trajs["lagrangian"][0] - trajs["kahlerized"][0], axis=-1)))
    d_mk = float(np.max(np.linalg.norm(trajs["mclachlan"][0] - trajs["kahlerized"][0], axis=-1)))
    assert min(d_lm, d_lk, d_mk) > 0.8

    return {
        "times": times,
        "trajs": trajs,
        "c_spec": c_spec,
        "defect": defect,
        "gl_errs": gl_errs,
        "E0": E0,
        "N0": N0,
        "pair_divs": {"lag_mcl": d_lm, "lag_kah": d_lk, "mcl_kah": d_mk},
    }


def dimer_hamiltonian(g: float, hop: float = HOP, omega: float = OMEGA_B) -> operator.DensityPhonon:
    """Z_2-symmetric Holstein dimer H = −t(c₀†c₁ + c₁†c₀) + ω b†b + g x (n₀ − n₁)."""
    t = jnp.array([[0.0, -hop], [-hop, 0.0]], dtype=jnp.float64)
    i1 = jnp.eye(1, dtype=jnp.float64)
    return operator.DensityPhonon(
        t, omega * i1, omega * i1, jnp.array([[g, -g]], dtype=jnp.float64), constant=-0.5 * omega
    )


def dimer_fock_levels(g: float, hop: float = HOP, omega: float = OMEGA_B, cutoff: int = 40) -> np.ndarray:
    """Independent dense Fock-space eigenvalues of the Z_2-symmetric Holstein dimer."""
    b = np.diag(np.sqrt(np.arange(1, cutoff, dtype=np.float64)), 1)
    x = b + b.T
    num = np.diag(np.arange(cutoff, dtype=np.float64))
    sz = np.diag([1.0, -1.0])
    sx = np.array([[0.0, 1.0], [1.0, 0.0]])
    H_fock = -hop * np.kron(sx, np.eye(cutoff)) + omega * np.kron(np.eye(2), num) + g * np.kron(sz, x)
    return np.linalg.eigvalsh(H_fock)


def dimer_ground_state(g: float, *, hop: float = HOP, omega: float = OMEGA_B) -> vqs.ProductGaussian:
    """Relax pure ProductGaussian ground state (with tiny symmetry-breaking seed for g > g_c)."""
    H = dimer_hamiltonian(g, hop=hop, omega=omega)
    if g < G_CRIT:
        rho = jnp.full((2, 2), 0.5, dtype=jnp.float64)
        Delta_R = jnp.zeros(2, dtype=jnp.float64)
    else:
        # Exact broken-symmetry analytical initializer followed by ITE polishing to < 1e-12
        cos_th = (omega * hop) / (2.0 * g * g)
        sin_th = float(np.sqrt(max(1.0 - cos_th * cos_th, 1e-8)))
        x_eq = -(2.0 * g / omega) * sin_th
        v = jnp.array(
            [np.sqrt(0.5 * (1.0 + sin_th)), np.sqrt(0.5 * (1.0 - sin_th))],
            dtype=jnp.float64,
        )
        rho = jnp.outer(v, v)
        Delta_R = jnp.array([x_eq, 0.0], dtype=jnp.float64)
    Z = jnp.zeros_like(rho)
    Gamma_f = jnp.block([[jnp.eye(2, dtype=jnp.float64) - rho, Z], [Z, rho]])
    st0 = vqs.ProductGaussian(vqs.BosonGaussian(Delta_R, jnp.eye(2)), vqs.FermionGaussian(Gamma_f))
    sol = driver.GroundState(H, st0, dt=0.04).solve(tol=1e-12, max_steps=100_000)
    return sol.state


def scan_dimer_spectra(couplings: np.ndarray, *, cutoff: int = 40) -> pd.DataFrame:
    """Compute TDVP modes, projected Ritz modes, quasiparticles, and exact Fock gaps across g."""
    rows = []
    for g in couplings:
        g_f = float(g)
        H = dimer_hamiltonian(g_f)
        state = dimer_ground_state(g_f)
        lin = tangent.linearize(H, state)
        m_tdvp = lin.modes()
        m_proj = lin.projected_modes()
        assert m_tdvp.definite and m_proj.definite
        assert lin.kahler_defect < 1e-13
        assert lin.stationarity < 1e-10
        assert lin.leakage < 1e-12
        assert lin.hessian_asymmetry < 1e-12

        eb, ef = tangent.quasiparticle_energies(H, state)
        qp = np.sort(np.array([float(eb[0]), 2.0 * float(eb[0]), float(jnp.sum(ef))]))

        levels = dimer_fock_levels(g_f, cutoff=cutoff)
        levels_check = dimer_fock_levels(g_f, cutoff=cutoff + 20)
        cutoff_err = float(np.max(np.abs(levels[:6] - levels_check[:6])))
        assert cutoff_err < 1e-11

        E_var = float(H.energy(state))
        E_ex0 = float(levels[0])
        exact_gaps = levels[1:5] - E_ex0
        tdvp_w = np.asarray(m_tdvp.frequencies.real)
        proj_w = np.asarray(m_proj.frequencies.real)

        # Courant–Fischer–Weyl Ritz upper bound: E_var + proj_w[k] >= levels[k + 1]
        ritz_margins = (E_var + proj_w) - levels[1 : 1 + len(proj_w)]
        assert float(np.min(ritz_margins)) >= -1e-10

        row = {
            "g": g_f,
            "x_eq": float(state.bosons.Delta_R[0]),
            "E_var": E_var,
            "E_exact": E_ex0,
            "kahler_defect": float(lin.kahler_defect),
            "stationarity": float(lin.stationarity),
            "leakage": float(lin.leakage),
            "hessian_asymmetry": float(lin.hessian_asymmetry),
            "mode_residual": float(max(m_tdvp.residual, m_proj.residual)),
            "cutoff_error": cutoff_err,
            "ritz_margin_min": float(np.min(ritz_margins)),
        }
        for k in range(3):
            row[f"tdvp_{k + 1}"] = float(tdvp_w[k])
            row[f"proj_{k + 1}"] = float(proj_w[k])
            row[f"qp_{k + 1}"] = float(qp[k])
        for k in range(4):
            row[f"exact_{k + 1}"] = float(exact_gaps[k])
        rows.append(row)
    return pd.DataFrame(rows)


def compute_linear_response_crosscheck(
    g: float = G_RESPONSE,
    *,
    eta: float = ETA_RESPONSE,
    dt_kick: float = 0.01,
    t_kick: float = 160.0,
    eps_kick: float = 1e-6,
) -> dict:
    """Verify χ_xx(ω + iη) via lin.susceptibility, spectral weights, flow_susceptibility, & kick."""
    H = dimer_hamiltonian(g)
    state = dimer_ground_state(g)
    lin = tangent.linearize(H, state)
    m_tdvp = lin.modes()
    m_proj = lin.projected_modes()
    eb, ef = tangent.quasiparticle_energies(H, state)
    qp_w = np.sort(np.array([float(eb[0]), 2.0 * float(eb[0]), float(jnp.sum(ef))]))

    # Covector dV for V = x = Δ_R[0] (matching lin.state's complex Gamma_f dtype!)
    cov_x = vqs.ProductGaussian(
        vqs.BosonGaussian(jnp.array([1.0, 0.0], dtype=jnp.float64), jnp.zeros((2, 2), dtype=jnp.float64)),
        vqs.FermionGaussian(jnp.zeros_like(lin.state.fermions.Gamma_f)),
    )
    w_resp = lin.response_weights(m_tdvp, cov_x)

    # Exact quantum f-sum rule: ∑_n ω_n W_n = ω_b = 1.0 (for [x, p] = 2i, H = ω_b(x^2+p^2)/4 + ...)
    f_sum = float(jnp.sum(m_tdvp.frequencies.real * w_resp))
    np.testing.assert_allclose(f_sum, OMEGA_B, rtol=1e-11, atol=1e-12)

    w_grid = jnp.linspace(0.0, 2.2, 441)
    z_grid = w_grid + 1j * eta

    # 1. Direct tangent resolvent `lin.susceptibility`
    chi_lin = lin.susceptibility(cov_x, cov_x, z_grid)

    # 2. Exact spectral sum from `lin.modes()` + `lin.response_weights()` (2004.01015 Prop. 11)
    chi_spec = jnp.sum(
        (2.0 * m_tdvp.frequencies.real * w_resp)[:, None]
        / (z_grid[None, :] ** 2 - m_tdvp.frequencies.real[:, None] ** 2),
        axis=0,
    )
    err_spec = float(jnp.max(jnp.abs(chi_lin - chi_spec)))
    assert err_spec < 1e-12

    # 3. General `linear_response.flow_susceptibility`
    class _PerturbedDimer:
        sector = "mixed"

        def __init__(self, base, h_field):
            self.base = base
            self.h_field = h_field

        def energy(self, st):
            return self.base.energy(st) + self.h_field * st.bosons.Delta_R[0]

    chi_flow = linear_response.flow_susceptibility(
        lambda st, h_f: st.real_time_rhs(_PerturbedDimer(H, h_f)),
        lambda st, _h_f: st.bosons.Delta_R[0],
        lin.state,
        z_grid,
    )
    err_flow = float(jnp.max(jnp.abs(chi_lin - chi_flow)))
    assert err_flow < 1e-12

    # 4. Direct real-time weak-kick simulation via `driver.RealTime`
    kick_op = type("_KickX", (), {"sector": "mixed", "energy": lambda self, s: s.bosons.Delta_R[0]})()
    kick_dir = lin.state.real_time_rhs(kick_op)
    st_kicked = jax.tree.map(lambda y, dy: y + eps_kick * dy, lin.state, kick_dir)
    n_k = round(t_kick / dt_kick)
    _, r_t = driver.RealTime(H, st_kicked, dt=dt_kick).trajectory(
        n_k, lambda s, _H, _s0: (s.bosons.Delta_R[0] - lin.state.bosons.Delta_R[0]) / eps_kick
    )
    ts = jnp.arange(n_k + 1, dtype=jnp.float64) * dt_kick
    trap_w = jnp.ones_like(ts).at[0].set(0.5).at[-1].set(0.5) * dt_kick
    chi_kick = jnp.exp(1j * jnp.outer(z_grid, ts)) @ (r_t * trap_w)

    err_kick_abs = float(jnp.max(jnp.abs(chi_lin - chi_kick)))
    err_kick_rel = err_kick_abs / float(jnp.max(jnp.abs(chi_lin)))
    assert err_kick_rel < 2e-4

    return {
        "g": g,
        "eta": eta,
        "w_grid": np.asarray(w_grid),
        "A_lin": np.asarray(-chi_lin.imag / np.pi),
        "A_kick": np.asarray(-chi_kick.imag / np.pi),
        "chi_lin": np.asarray(chi_lin),
        "chi_kick": np.asarray(chi_kick),
        "tdvp_w": np.asarray(m_tdvp.frequencies.real),
        "proj_w": np.asarray(m_proj.frequencies.real),
        "qp_w": qp_w,
        "w_resp": np.asarray(w_resp),
        "f_sum": f_sum,
        "err_spec": err_spec,
        "err_flow": err_flow,
        "err_kick_abs": err_kick_abs,
        "err_kick_rel": err_kick_rel,
    }


@plotting.style()
def plot_kahlerized_and_modes(
    part_a: dict, modes_df: pd.DataFrame, lr: dict, path: Path
):
    """Build 2×2 publication figure combining 4D Kählerized divergence & Sec. IV.B–C."""
    from matplotlib.figure import Figure

    fig = Figure(figsize=(9.8, 6.7))
    outer = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.05], hspace=0.22, wspace=0.14)

    # --- Panel (a): 4D partially Kähler manifold, Kähler subplane (q̃_K, p̃_K) ---
    ax_a = fig.add_subplot(outer[0, 0])
    ax_a.axhline(0.0, color=plotting.GRAY, lw=0.45, alpha=0.5, zorder=0)
    ax_a.axvline(0.0, color=plotting.GRAY, lw=0.45, alpha=0.5, zorder=0)
    tr = part_a["trajs"]
    (h_ex,) = ax_a.plot(
        tr["exact"][0][:, 0],
        tr["exact"][0][:, 1],
        color=plotting.INK,
        lw=1.25,
        alpha=0.85,
        label="Exact (3-mode)",
    )
    (h_lag,) = ax_a.plot(
        tr["lagrangian"][0][:, 0],
        tr["lagrangian"][0][:, 1],
        color=plotting.RUST,
        lw=1.35,
        label="Lagrangian",
    )
    (h_mcl,) = ax_a.plot(
        tr["mclachlan"][0][:, 0],
        tr["mclachlan"][0][:, 1],
        color=plotting.BLUE,
        lw=1.35,
        ls=(0, (4.2, 2.2)),
        label="McLachlan",
    )
    (h_kah,) = ax_a.plot(
        tr["kahlerized"][0][:, 0],
        tr["kahlerized"][0][:, 1],
        color=TEAL,
        lw=1.55,
        ls=(0, (1.8, 1.3)),
        label=r"Kählerized ($c=1$)",
    )
    ax_a.plot(ZT0_4D[0], ZT0_4D[1], "o", color=plotting.INK, ms=3.5, zorder=6)
    ax_a.set_title(r"(a) 4D partially Kähler manifold: $c=1$ plane", loc="left", fontsize=9.3, pad=6)
    ax_a.set(xlabel=r"$\tilde{q}_K$", ylabel=r"$\tilde{p}_K$", xlim=(-1.95, 1.35), ylim=(-1.55, 1.55))
    ax_a.set_aspect("equal", adjustable="box")

    # Shared row-1 legend cleanly above panels (a) and (b)
    fig.legend(
        [h_ex, h_lag, h_mcl, h_kah],
        [h.get_label() for h in (h_ex, h_lag, h_mcl, h_kah)],
        loc="outside upper center",
        ncol=4,
        frameon=False,
        fontsize=8.3,
        columnspacing=1.6,
        handlelength=2.1,
    )

    # --- Panel (b): Stacked non-Kähler coordinate q̃_NK(t) and energy E(t) ---
    gs_b = outer[0, 1].subgridspec(2, 1, hspace=0.14)
    ax_b1 = fig.add_subplot(gs_b[0])
    ax_b2 = fig.add_subplot(gs_b[1], sharex=ax_b1)
    t4 = part_a["times"]

    ax_b1.plot(t4, tr["exact"][0][:, 2], color=plotting.INK, lw=1.2, alpha=0.85)
    ax_b1.plot(t4, tr["lagrangian"][0][:, 2], color=plotting.RUST, lw=1.35)
    ax_b1.plot(t4, tr["mclachlan"][0][:, 2], color=plotting.BLUE, lw=1.35, ls=(0, (4.2, 2.2)))
    ax_b1.plot(t4, tr["kahlerized"][0][:, 2], color=TEAL, lw=1.55, ls=(0, (1.8, 1.3)))
    ax_b1.text(3.85, 1.08, r"Kählerized freezes $c<1$", fontsize=7.5, color=TEAL, ha="center")
    ax_b1.set_title(r"(b) Non-Kähler sector ($c=\mathrm{sech}\,2r=0.698$) & energy", loc="left", fontsize=9.3, pad=6)
    ax_b1.set(ylabel=r"$\tilde{q}_{NK}(t)$", xlim=(0.0, T_END_4D), ylim=(-1.28, 1.42))
    ax_b1.set_yticks([-1.0, 0.0, 1.0])
    ax_b1.tick_params(labelbottom=False)

    ax_b2.plot(t4, tr["exact"][1], color=plotting.INK, lw=2.1, alpha=0.8)
    ax_b2.plot(t4, tr["lagrangian"][1], color=plotting.RUST, lw=1.35)
    ax_b2.plot(t4, tr["kahlerized"][1], color=TEAL, lw=1.45, ls=(0, (1.8, 1.3)))
    ax_b2.plot(t4, tr["mclachlan"][1], color=plotting.BLUE, lw=1.35, ls=(0, (4.2, 2.2)))
    ax_b2.text(
        4.35,
        1.535,
        rf"$E_{{\mathrm{{Lag}}}}=E_{{\mathrm{{Kah}}}}=E_0={part_a['E0']:.3f}$",
        ha="center",
        fontsize=7.4,
        color=plotting.RUST,
    )
    ax_b2.set(xlabel="$t$", ylabel=r"$E(t)$", xlim=(0.0, T_END_4D), ylim=(1.18, 1.63))
    ax_b2.set_yticks([1.2, 1.35, 1.5])

    # --- Panel (c): Excitation spectra across Z_2 Holstein dimer critical point ---
    ax_c = fig.add_subplot(outer[1, 0])
    g_arr = modes_df["g"].to_numpy()
    ax_c.axvline(G_CRIT, color=plotting.GRAY, lw=0.75, ls=":", zorder=0)
    ax_c.text(G_CRIT + 0.025, 2.74, r"$g_c=\sqrt{\omega t/2}$", fontsize=7.6, color=plotting.GRAY)

    # Exact Fock low-lying excitations (thin gray)
    for k in (1, 2, 3):
        ax_c.plot(
            g_arr,
            modes_df[f"exact_{k}"],
            color=plotting.GRAY,
            lw=0.85,
            alpha=0.75,
            label="Exact Fock gaps" if k == 1 else None,
            zorder=1,
        )
    # Frozen mean-field quasiparticles (dotted teal)
    for k in (1, 2, 3):
        ax_c.plot(
            g_arr,
            modes_df[f"qp_{k}"],
            color=TEAL,
            lw=1.1,
            ls=":",
            label="Frozen quasiparticles" if k == 1 else None,
            zorder=2,
        )
    # Projected tangent-space Ritz modes (rust dashed, all 3 branches)
    for k in (1, 2, 3):
        ax_c.plot(
            g_arr,
            modes_df[f"proj_{k}"],
            color=plotting.RUST,
            lw=1.3,
            ls="--",
            label="Projected Ritz" if k == 1 else None,
            zorder=3,
        )
    # Linearized TDVP collective modes (blue solid, all 3 branches)
    for k in (1, 2, 3):
        ax_c.plot(
            g_arr,
            modes_df[f"tdvp_{k}"],
            color=plotting.BLUE,
            lw=1.45,
            label="Linearized TDVP" if k == 1 else None,
            zorder=4,
        )
    ax_c.set_title(r"(c) Holstein dimer spectra: TDVP vs Ritz vs quasiparticles", loc="left", fontsize=9.3, pad=6)
    ax_c.set(xlabel=r"Coupling $g/\omega_b$", ylabel=r"Excitation energy $/\,\omega_b$", xlim=(0.0, 1.3), ylim=(0.0, 3.0))
    ax_c.legend(
        loc="upper left",
        fontsize=7.3,
        frameon=True,
        facecolor="white",
        framealpha=0.9,
        edgecolor="none",
        handlelength=1.8,
    )

    # --- Panel (d): Retarded linear response A_xx(ω) at g = 0.45: resolvent vs real-time kick ---
    ax_d = fig.add_subplot(outer[1, 1])
    w_g = lr["w_grid"]
    ax_d.plot(w_g, lr["A_lin"], color=plotting.BLUE, lw=1.55, label=r"Tangent resolvent $\chi_{xx}(\omega+i\eta)$", zorder=3)
    idx_sub = np.arange(0, len(w_g), 9)
    ax_d.plot(
        w_g[idx_sub],
        lr["A_kick"][idx_sub],
        "o",
        color=plotting.INK,
        mfc="none",
        ms=3.5,
        mew=0.85,
        label=r"Real-time weak kick ($\epsilon=10^{-6}$)",
        zorder=4,
    )
    for w_m in lr["tdvp_w"][:2]:
        ax_d.axvline(w_m, color=plotting.BLUE, lw=0.7, ls="-", alpha=0.45, zorder=1)
    for idx_m, w_p in enumerate(lr["proj_w"][:2]):
        ax_d.axvline(
            w_p,
            color=plotting.RUST,
            lw=0.85,
            ls="--",
            alpha=0.75,
            label="Projected Ritz poles" if idx_m == 0 else None,
            zorder=1,
        )
    for idx_m, w_q in enumerate(lr["qp_w"][:2]):
        ax_d.axvline(
            w_q,
            color=TEAL,
            lw=0.85,
            ls=":",
            alpha=0.85,
            label="Frozen QP energies" if idx_m == 0 else None,
            zorder=1,
        )
    ax_d.annotate(
        rf"$\omega_1^{{\mathrm{{TDVP}}}}={lr['tdvp_w'][0]:.3f}$",
        xy=(lr["tdvp_w"][0], 5.25),
        xytext=(0.73, 4.75),
        fontsize=7.5,
        color=plotting.BLUE,
        arrowprops=dict(arrowstyle="-|>", lw=0.65, color=plotting.BLUE),
    )
    ax_d.annotate(
        rf"$\omega_2^{{\mathrm{{TDVP}}}}={lr['tdvp_w'][1]:.3f}$",
        xy=(lr["tdvp_w"][1], 1.07),
        xytext=(1.63, 1.95),
        fontsize=7.5,
        color=plotting.BLUE,
        arrowprops=dict(arrowstyle="-|>", lw=0.65, color=plotting.BLUE),
    )
    ax_d.set_title(rf"(d) Linear response at $g={lr['g']:g}$ ($\eta={lr['eta']:g}$)", loc="left", fontsize=9.3, pad=6)
    ax_d.set(
        xlabel=r"Frequency $\omega/\omega_b$",
        ylabel=r"$-\frac{1}{\pi}\mathrm{Im}\,\chi_{xx}(\omega+i\eta)$",
        xlim=(0.0, 2.2),
        ylim=(0.0, 6.0),
    )
    ax_d.legend(
        loc="upper right",
        fontsize=7.2,
        frameon=True,
        facecolor="white",
        framealpha=0.92,
        edgecolor="none",
        handlelength=1.8,
    )

    plotting.savepdf(fig, path)


def main(output: Path = HERE, plot_only: bool = False):
    """Run 4D Kählerized divergence & Holstein dimer spectra/response; save CSV + PDF."""
    with jax.enable_x64():
        output.mkdir(parents=True, exist_ok=True)
        csv_path = output / "modes_comparison.csv"

        part_a = run_part_a_4d()
        print("Part A — 4D partially Kähler 3-mode manifold (r = 0.45, T = 6.0):")
        print(f"  Kähler spectrum: {part_a['c_spec']}")
        print(f"  Kähler defect:   {part_a['defect']:.12f}")
        print(f"  GL(4) invariance errors: {part_a['gl_errs']}")
        print(f"  Max trajectory separations: {part_a['pair_divs']}")
        print(
            f"  Energy range: E0={part_a['E0']:.12f}, "
            f"Lag drift={np.max(np.abs(part_a['trajs']['lagrangian'][1] - part_a['E0'])):.2e}, "
            f"Kah drift={np.max(np.abs(part_a['trajs']['kahlerized'][1] - part_a['E0'])):.2e}, "
            f"McL range=[{part_a['trajs']['mclachlan'][1].min():.6f}, {part_a['trajs']['mclachlan'][1].max():.6f}]"
        )
        print(
            f"  Number range: N0={part_a['N0']:.12f}, "
            f"McL drift={np.max(np.abs(part_a['trajs']['mclachlan'][2] - part_a['N0'])):.2e}, "
            f"Lag range=[{part_a['trajs']['lagrangian'][2].min():.6f}, {part_a['trajs']['lagrangian'][2].max():.6f}]"
        )
        print(
            f"  Kählerized non-Kähler drift: "
            f"{np.max(np.abs(part_a['trajs']['kahlerized'][0][:, 2:] - ZT0_4D[2:])):.2e}"
        )

        if not plot_only:
            couplings = np.array(
                [
                    0.0,
                    0.1,
                    0.2,
                    0.3,
                    0.35,
                    0.4,
                    0.45,
                    0.48,
                    0.51,
                    0.53,
                    0.54,
                    0.545,
                    0.555,
                    0.565,
                    0.58,
                    0.60,
                    0.65,
                    0.70,
                    0.75,
                    0.80,
                    0.85,
                    0.90,
                    1.00,
                    1.10,
                    1.20,
                    1.30,
                ],
                dtype=np.float64,
            )
            modes_df = scan_dimer_spectra(couplings)
            modes_df.to_csv(csv_path, index=False, lineterminator="\n", float_format="%.10g")
        else:
            modes_df = pd.read_csv(csv_path)

        lr = compute_linear_response_crosscheck()
        print("\nPart B — Z_2 Holstein dimer spectra & linear response (t = 0.6, ω_b = 1.0):")
        print(f"  g_c = sqrt(ω_b t / 2) = {G_CRIT:.12f}")
        print(f"  Scanned {len(modes_df)} couplings in [0, 1.3]; min Ritz margin = {modes_df['ritz_margin_min'].min():.3e}")
        print(f"  g = {lr['g']}: TDVP = {lr['tdvp_w']}, Ritz = {lr['proj_w']}, QP = {lr['qp_w']}")
        print(f"  Response weights (x): {lr['w_resp']}, f-sum rule ∑ ω_n W_n = {lr['f_sum']:.14f}")
        print(
            f"  χ_xx(ω + iη) errors: vs spectral={lr['err_spec']:.2e}, "
            f"vs flow_susceptibility={lr['err_flow']:.2e}, "
            f"vs real-time kick abs={lr['err_kick_abs']:.2e} (rel={lr['err_kick_rel']:.2e})"
        )

        pdf_path = output / "kahlerized_and_modes.pdf"
        plot_kahlerized_and_modes(part_a, modes_df, lr, pdf_path)
        print(f"\nSaved {csv_path}, {pdf_path}")


if __name__ == "__main__":
    tyro.cli(main)
