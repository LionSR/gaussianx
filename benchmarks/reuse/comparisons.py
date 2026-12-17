"""PRD §4 Three Independent Comparisons & Cross-System Benchmarks.

Consolidates all four required verification comparisons in one reproducible script:
  1. Thermal 4-combo (M_i, w_j) cross-table (library_architecture.md §5):
     (a) Fixed-count 2-site bond (U = T log 2, δ = 0): F_{ij} table, exact
         equalities/inequalities F_{10} = F_{00}, F_{01} > F_{00}, F_{11} < F_{00},
         4-term basis-population interaction (entropy cancels), three zero-bias
         responses -∂_δ⟨D⟩ (p/T full Gibbs, p²/T restricted 2-bit via unified
         `branch_derivative`, 0 isolated unitary), AND phase-twisted hopping bond
         diamagnetic cancellation d⟨I⟩/dφ = -2j + 2j = 0!
     (b) Mapped quartic oscillator (H = (P² + X²)/2 + 0.1 X⁴, T = 1): optimize
         Gaussian (M_0, w_0) and squeezed `asinh`-mapped (M_1, w_1) via
         `transformations.pullback_log_kernel`, evaluate all four (M_i, w_j)
         without re-optimization (E, S, F, ⟨X⁶⟩) against 60-level Fock ED, and
         verify quadrature refinement convergence of kinetic energy AND ∂E_kin/∂a
         at a common nonstationary point!
  2. Matter representation & moving-phonon closed-orbit bond phase:
     (a) Dressed bond (j=1, U=2, ω=2, g=1): compare `SpinSlater` vs `ExactKet`
         on the bonding determinant (E = U_*/2 - 2j_*, pair transfer a/2),
         measure symmetric/antisymmetric doublons (±a) and mixture (0) sharing
         identical one-body data, and compare reduced (0) vs full coupled
         energy variance 2j²(1 - a).
     (b) Moving-phonon closed orbit (j=U=0, ω=2, g=1, α=1/2): evolve `ExactKet`
         with moving `WeylLangFirsov` over t ∈ [0, 2π/ω], tracking |z(t)| returning
         to 0 while one-spin RDM purity Tr((C C†)²) drops from 1 to 1/2
         (rank-1 -> rank-2, C = ½[[i,1],[1,i]]), matching coupled Fock ED!
  3. Forced harmonic oscillator integrators & linear response:
     Compare RK4 vs Heun across step sizes on step force and smooth pulse,
     verifying O(dt⁴) vs O(dt²) convergence, and verify `flow_susceptibility`
     matches analytic 2/(1 - z²) across complex frequencies z = ω + iη!
  4. Bose-polaron vacuum agreement (paper_coverage.md §5):
     4-mode recoil Hamiltonian comparing `tangent.linearize` on `BosonGaussian`
     vacuum against `truncated_boson_012_hamiltonian` on all 14 excitation
     frequencies AND 1-boson / 2-boson spectral weights!
"""

from pathlib import Path
import math
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from numpy.polynomial.hermite import hermgauss
from numpy.polynomial.legendre import leggauss

from gaussianx import fock, minimizers, operator, plotting, transformations, vqs
from gaussianx.gaussian import bosons
from gaussianx.observable import tangent
from gaussianx.observable.linear_response import branch_derivative, flow_susceptibility
from gaussianx.transformations.displacement import WeylLangFirsov
from gaussianx.vqs.exact_sector import (
    ExactKet,
    SpinSectorSpace,
    ngsed_effective_matvec,
)

HERE = Path(__file__).parent


def _expm_herm(H: np.ndarray, scale: complex) -> np.ndarray:
    w, V = np.linalg.eigh(0.5 * (H + H.conj().T))
    return (V * np.exp(scale * w)[None, :]) @ V.conj().T


def _bin_entropy(p):
    return -(p * jnp.log(p) + (1.0 - p) * jnp.log(1.0 - p))


# ---------------------------------------------------------------------------
# 1(a). Thermal 4-combo on fixed-count 2-site bond + 3 responses + diamagnetic
# ---------------------------------------------------------------------------
def run_part1a_thermal_bond():
    T = 1.0
    U = T * math.log(2.0)
    p_exact = 1.0 / (1.0 + math.exp(U / T))  # 1/3

    # Basis order: |LL⟩, |LR⟩, |RL⟩, |RR⟩
    D_diag = jnp.array([1.0, 0.0, 0.0, -1.0])
    D2_diag = D_diag**2
    H_diag = U * D2_diag  # δ = 0

    # Unitary basis maps M_0 (site-product) and M_1 (CNOT: bit 1 = double occupancy)
    M0 = jnp.eye(4)
    M1 = jnp.array(
        [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0, 0.0],
        ]
    )

    def weights_2bit(r, q):
        return jnp.array([r * q, r * (1.0 - q), (1.0 - r) * q, (1.0 - r) * (1.0 - q)])

    w0 = weights_2bit(0.5, 0.5)  # optimal for M_0
    w1 = weights_2bit(0.5, p_exact)  # optimal for M_1

    def eval_combo(M, w):
        rho = (M * w[None, :]) @ M.T
        E = float(jnp.sum(jnp.diag(rho) * H_diag))
        S = float(-jnp.sum(w * jnp.log(w)))
        F = E - T * S
        d2 = float(jnp.sum(jnp.diag(rho) * D2_diag))
        return E, S, F, d2

    bases = [("M0 (site-product)", M0), ("M1 (doublon CNOT)", M1)]
    pops = [("w0 (uniform)", w0), ("w1 (p=1/3)", w1)]
    table = {}
    bond_rows = []
    for i, (m_lbl, M) in enumerate(bases):
        for j, (w_lbl, w) in enumerate(pops):
            E, S, F, d2 = eval_combo(M, w)
            table[(i, j)] = (E, S, F, d2)
            bond_rows.append(
                {
                    "section": "part1a_bond_4combo",
                    "basis": m_lbl,
                    "populations": w_lbl,
                    "i": i,
                    "j": j,
                    "energy": E,
                    "entropy": S,
                    "free_energy": F,
                    "doublon": d2,
                }
            )

    F00, F01, F10, F11 = table[(0, 0)][2], table[(0, 1)][2], table[(1, 0)][2], table[(1, 1)][2]
    E00, E01, E10, E11 = table[(0, 0)][0], table[(0, 1)][0], table[(1, 0)][0], table[(1, 1)][0]
    s_p = float(_bin_entropy(p_exact))
    np.testing.assert_allclose(F10, F00, atol=1e-14)
    np.testing.assert_allclose(F01 - F00, T * (math.log(2.0) - s_p), atol=1e-14)
    np.testing.assert_allclose(F11 - F00, -T * math.log(math.cosh(U / (2.0 * T))), atol=1e-14)
    assert F01 > F00 and F11 < F00
    # 4-term interaction: entropy cancels identically!
    inter_F = F11 - F10 - F01 + F00
    inter_E = E11 - E10 - E01 + E00
    np.testing.assert_allclose(inter_F, inter_E, atol=1e-14)
    np.testing.assert_allclose(inter_F, U * (p_exact - 0.5), atol=1e-14)

    # Derivatives w.r.t. 2nd bit probability at the uniform state w_0: 0 in M_0, U in M_1
    dE0_dq = float(
        jax.grad(lambda q: jnp.sum(jnp.diag((M0 * weights_2bit(0.5, q)[None, :]) @ M0.T) * H_diag))(
            0.5
        )
    )
    dE1_du = float(
        jax.grad(lambda u: jnp.sum(jnp.diag((M1 * weights_2bit(0.5, u)[None, :]) @ M1.T) * H_diag))(
            0.5
        )
    )
    np.testing.assert_allclose(dE0_dq, 0.0, atol=1e-14)
    np.testing.assert_allclose(dE1_du, U, atol=1e-14)

    # Three zero-bias responses -∂_δ⟨D⟩ at δ = 0:
    # (1) Full Gibbs (all 4 probabilities free, 3 logits):
    def gibbs_weights(logits3):
        return jax.nn.softmax(jnp.concatenate([logits3, jnp.zeros(1)]))

    def phi_full(logits3, delta):
        w = gibbs_weights(logits3)
        E = jnp.sum(w * (U * D2_diag + delta * D_diag))
        S = -jnp.sum(w * jnp.log(w))
        return E - T * S

    l0_full = jnp.array([0.0, U / T, U / T])  # exact zero-bias minimizer (exp(-U/T), 1, 1, exp(-U/T))
    _, da_full, rel_f, ok_f = branch_derivative(
        lambda l3, d: jax.grad(phi_full, argnums=0)(l3, d),
        l0_full,
        jnp.asarray(0.0),
        jnp.asarray(1.0),
        readouts={"neg_dD": lambda l3, d: -jnp.sum(gibbs_weights(l3) * D_diag)},
        method="dense",
    )
    assert bool(ok_f) and float(rel_f) < 1e-13
    resp_full = float(da_full["neg_dD"])
    np.testing.assert_allclose(resp_full, p_exact / T, rtol=1e-13)

    # (2) Restricted 2-bit family (u, r) in M_1:
    def phi_2bit(ur, delta):
        u_v, r_v = ur
        return U * u_v + delta * u_v * (2.0 * r_v - 1.0) - T * (_bin_entropy(u_v) + _bin_entropy(r_v))

    ur0 = jnp.array([p_exact, 0.5])
    du_2b, da_2b, rel_2b, ok_2b = branch_derivative(
        lambda ur, d: jax.grad(phi_2bit, argnums=0)(ur, d),
        ur0,
        jnp.asarray(0.0),
        jnp.asarray(1.0),
        readouts={"neg_dD": lambda ur, d: -(ur[0] * (2.0 * ur[1] - 1.0))},
        method="dense",
    )
    assert bool(ok_2b) and float(rel_2b) < 1e-13
    resp_2bit = float(da_2b["neg_dD"])
    np.testing.assert_allclose(float(du_2b[0]), 0.0, atol=1e-14)
    np.testing.assert_allclose(float(du_2b[1]), -p_exact / (2.0 * T), rtol=1e-13)
    np.testing.assert_allclose(resp_2bit, p_exact**2 / T, rtol=1e-13)

    # (3) Isolated unitary evolution under H(δ): [H(δ), D] = 0 => ⟨D(t)⟩ ≡ 0 => response = 0!
    rho0_gibbs = np.diag([0.5 * p_exact, 0.5 * (1.0 - p_exact), 0.5 * (1.0 - p_exact), 0.5 * p_exact])
    delta_iso = 0.2
    U_t = np.diag(np.exp(-1j * 1.7 * (U * np.asarray(D2_diag) + delta_iso * np.asarray(D_diag))))
    rho_t = U_t @ rho0_gibbs @ U_t.conj().T
    resp_iso = float(-np.trace(rho_t @ np.diag(np.asarray(D_diag))).real / delta_iso)
    np.testing.assert_allclose(resp_iso, 0.0, atol=1e-15)

    # Phase-twisted hopping bond diamagnetic cancellation: d⟨I⟩/dφ = -2j + 2j = 0
    j_hop = 1.0
    space_bond = SpinSectorSpace.create(2, 1, 1)

    def bond_H_matvec(phi):
        t_mat = jnp.array(
            [[0.0, -j_hop * jnp.exp(1j * phi)], [-j_hop * jnp.exp(-1j * phi), 0.0]],
            dtype=jnp.complex128,
        )
        return space_bond.hubbard_holstein_matvec(t_mat)

    def bond_I_matvec(phi):
        # I(φ) = -∂_φ H(φ) = i j Σ_σ (e^{iφ} c_{Lσ}† c_{Rσ} - e^{-iφ} c_{Rσ}† c_{Lσ})
        t_cur = jnp.array(
            [[0.0, 1j * j_hop * jnp.exp(1j * phi)], [-1j * j_hop * jnp.exp(-1j * phi), 0.0]],
            dtype=jnp.complex128,
        )
        return space_bond.hubbard_holstein_matvec(t_cur)

    def slater_psi(theta):
        orb = jnp.array([1.0, jnp.exp(1j * theta)], dtype=jnp.complex128) / math.sqrt(2.0)
        return jnp.outer(orb, orb)  # exact 1-dn, 1-up Slater determinant in SpinSectorSpace(2,1,1)

    def E_phase(theta, phi):
        psi = slater_psi(theta)
        return jnp.vdot(psi, bond_H_matvec(phi)(psi)).real

    def I_phase(theta, phi):
        psi = slater_psi(theta)
        return jnp.vdot(psi, bond_I_matvec(phi)(psi)).real

    # Explicit diamagnetic part ∂_φ⟨I⟩|_{θ=0}, state paramagnetic part ∂_θ⟨I⟩ dθ/dφ, total via branch_derivative:
    dI_explicit = float(jax.grad(I_phase, argnums=1)(0.0, 0.0))
    dth_dphi, da_cur, rel_cur, ok_cur = branch_derivative(
        lambda th, ph: jax.grad(E_phase, argnums=0)(th, ph),
        jnp.asarray(0.0),
        jnp.asarray(0.0),
        jnp.asarray(1.0),
        readouts={"I_total": I_phase, "I_state_only": lambda th, ph: I_phase(th, 0.0)},
        method="dense",
    )
    assert bool(ok_cur) and float(rel_cur) < 1e-13
    dI_state = float(da_cur["I_state_only"])
    dI_total = float(da_cur["I_total"])
    np.testing.assert_allclose(dI_explicit, -2.0 * j_hop, atol=1e-14)
    np.testing.assert_allclose(dI_state, +2.0 * j_hop, atol=1e-14)
    np.testing.assert_allclose(dI_total, 0.0, atol=1e-14)

    print(
        f"[Part 1a bond] F10-F00={F10-F00:.2e}, F01-F00={F01-F00:+.6f}, F11-F00={F11-F00:+.6f}, "
        f"Δ_int={inter_F:+.6f}; responses: full={resp_full:.6f} (1/3), 2-bit={resp_2bit:.6f} (1/9), "
        f"iso={resp_iso:.1f}; diamag: {dI_explicit:+.1f} + {dI_state:+.1f} = {dI_total:+.2e}"
    )
    resp_summary = {
        "section": "part1a_bond_responses",
        "F00": F00,
        "F01": F01,
        "F10": F10,
        "F11": F11,
        "interaction_4term": inter_F,
        "dE0_dq_at_w0": dE0_dq,
        "dE1_du_at_w0": dE1_du,
        "resp_full_gibbs": resp_full,
        "resp_full_exact": p_exact / T,
        "resp_2bit_restricted": resp_2bit,
        "resp_2bit_exact": p_exact**2 / T,
        "resp_isolated": resp_iso,
        "diamag_explicit": dI_explicit,
        "diamag_state": dI_state,
        "diamag_total": dI_total,
    }
    return bond_rows, resp_summary


# ---------------------------------------------------------------------------
# 1(b). Thermal 4-combo on mapped quartic oscillator + quadrature convergence
# ---------------------------------------------------------------------------
def run_part1b_quartic_oscillator():
    T = 1.0

    # Exact Fock ED reference in 60-level harmonic basis (H = (P² + X²)/2 + 0.1 X⁴, [X,P]=i):
    n_fock = 60
    a_f = np.diag(np.sqrt(np.arange(1, n_fock, dtype=np.float64)), 1)
    ad_f = a_f.T
    X_f = (a_f + ad_f) / math.sqrt(2.0)
    P_f = 1j * (ad_f - a_f) / math.sqrt(2.0)
    X2_f = X_f @ X_f
    X4_f = X2_f @ X2_f
    X6_f = X4_f @ X2_f
    H_f = 0.5 * (P_f @ P_f + X2_f) + 0.1 * X4_f
    evals_f, evecs_f = np.linalg.eigh(0.5 * (H_f + H_f.conj().T))
    w_ed = np.exp(-(evals_f - evals_f[0]) / T)
    w_ed /= np.sum(w_ed)
    E_ed = float(np.sum(w_ed * evals_f))
    S_ed = float(-np.sum(w_ed[w_ed > 1e-300] * np.log(w_ed[w_ed > 1e-300])))
    F_ed = E_ed - T * S_ed
    X6_ed = float(np.sum(w_ed * np.real(np.sum(evecs_f.conj() * (X6_f @ evecs_f), axis=0))))

    # Fast exact Gauss-Hermite evaluator in reference Z-space (exact for any nu>1, sigma>0, a>=0):
    u_gh, w_gh = hermgauss(96)
    u_gh_j = jnp.asarray(u_gh)
    w_gh_j = jnp.asarray(w_gh / math.sqrt(math.pi))

    def measure_hermite(nu, sigma, a):
        vx = nu * sigma**2
        vp = nu / sigma**2
        z = jnp.sqrt(2.0 * vx) * u_gh_j
        az = a * z
        small = jnp.abs(a) < 1e-7
        safe_a = jnp.where(small, 1.0, a)
        # x = asinh(a z) / a with Taylor series z - a^2 z^3 / 6 for small a
        x = jnp.where(small, z - (a * a) * (z**3) / 6.0, jnp.arcsinh(az) / safe_a)
        jac = jnp.sqrt(1.0 + az * az)
        slope = -z * jac / (2.0 * vx) + (a * a) * z / (2.0 * jac)
        e_kin = w_gh_j @ (slope**2 + (vp - 1.0 / vx) * (jac**2) / 4.0)
        e_pot = w_gh_j @ ((x**2 + 0.1 * x**4) / 4.0)
        x6_phys = w_gh_j @ (x**6 / 8.0)  # X_phys = x / sqrt(2) => X_phys^6 = x^6 / 8
        S = bosons.entropy(jnp.diag(jnp.array([vx, vp])))
        return e_kin, e_pot, e_kin + e_pot, S, (e_kin + e_pot) - T * S, x6_phys

    # Physical-space Gauss-Legendre evaluator using gaussianx `transformations.pullback_log_kernel`:
    def make_legendre_evaluator(order: int, bound: float = 9.0):
        xi, wi = leggauss(order)
        x_nodes = jnp.asarray(bound * xi)
        w_nodes = jnp.asarray(bound * wi)

        @jax.jit
        def eval_gl(nu, sigma, a):
            vx = nu * sigma**2
            vp = nu / sigma**2
            ref = vqs.BosonGaussian(jnp.zeros(2), jnp.diag(jnp.array([vx, vp])))
            kernel = ref.position_kernel()

            def inverse(X):
                aX = a * X
                small = jnp.abs(a) < 1e-7
                safe_a = jnp.where(small, 1.0, a)
                pre = jnp.where(small, X + (a * a) * (X**3) / 6.0, jnp.sinh(aX) / safe_a)
                logjac = jnp.log(jnp.cosh(aX))
                return jnp.atleast_1d(pre), logjac

            def rho(X, Y):
                logk = transformations.pullback_log_kernel(kernel.log_element, inverse, X, Y)
                return jnp.exp(logk.real)

            kin_fn = jax.jacfwd(jax.jacfwd(rho, 0), 1)
            diag_w = w_nodes * jax.vmap(rho)(x_nodes, x_nodes)
            trace = jnp.sum(diag_w)
            e_kin = w_nodes @ jax.vmap(kin_fn)(x_nodes, x_nodes)
            e_pot = diag_w @ ((x_nodes**2 + 0.1 * x_nodes**4) / 4.0)
            x6_phys = diag_w @ (x_nodes**6 / 8.0)
            S = ref.entropy()
            return jnp.array([trace, e_kin, e_pot, e_kin + e_pot, S, e_kin + e_pot - T * S, x6_phys])

        return eval_gl

    # Optimize (M_0, w_0) Gaussian (a = 0) and (M_1, w_1) mapped (free a > 0):
    def unpack_gauss(p):
        nu = 1.0 + jnp.exp(p[0])
        sigma = jnp.exp(p[1])
        return nu, sigma

    def loss_gauss(p):
        nu, sigma = unpack_gauss(p)
        return measure_hermite(nu, sigma, jnp.asarray(0.0))[4]

    def unpack_mapped(p):
        nu = 1.0 + jnp.exp(p[0])
        sigma = jnp.exp(p[1])
        a = p[2]
        return nu, sigma, a

    def loss_mapped(p):
        nu, sigma, a = unpack_mapped(p)
        return measure_hermite(nu, sigma, a)[4]

    res0 = minimizers.lbfgs(loss_gauss, jnp.array([0.0, -0.1]), gtol=1e-12, max_steps=200)
    res1 = minimizers.lbfgs(loss_mapped, jnp.array([0.0, -0.05, 0.25]), gtol=1e-12, max_steps=200)
    assert bool(res0.converged) and bool(res1.converged)

    nu0, sig0 = (float(v) for v in unpack_gauss(res0.x))
    a0 = 0.0
    nu1, sig1, a1 = (float(v) for v in unpack_mapped(res1.x))
    a1 = abs(a1)

    eval_gl_256 = make_legendre_evaluator(256, bound=11.0)
    bases = [("M0 (Gaussian squeeze)", sig0, a0), ("M1 (squeeze + asinh)", sig1, a1)]
    pops = [("w0 (Gaussian opt)", nu0), ("w1 (Mapped opt)", nu1)]

    osc_rows = []
    F_osc = {}
    E_osc = {}
    for i, (m_lbl, sig, a_val) in enumerate(bases):
        for j, (w_lbl, nu_val) in enumerate(pops):
            gl = np.asarray(eval_gl_256(jnp.asarray(nu_val), jnp.asarray(sig), jnp.asarray(a_val)))
            gh = np.asarray(
                [float(v) for v in measure_hermite(jnp.asarray(nu_val), jnp.asarray(sig), jnp.asarray(a_val))]
            )
            # Verify trace == 1 and exact agreement between physical-space pullback_log_kernel & Gauss-Hermite!
            np.testing.assert_allclose(gl[0], 1.0, atol=1e-12)
            np.testing.assert_allclose(gl[1:], gh, rtol=1e-11, atol=1e-11)
            F_osc[(i, j)] = float(gl[5])
            E_osc[(i, j)] = float(gl[3])
            osc_rows.append(
                {
                    "section": "part1b_quartic_4combo",
                    "basis": m_lbl,
                    "populations": w_lbl,
                    "i": i,
                    "j": j,
                    "nu": nu_val,
                    "sigma": sig,
                    "a": a_val,
                    "E_kin": float(gl[1]),
                    "E_pot": float(gl[2]),
                    "energy": float(gl[3]),
                    "entropy": float(gl[4]),
                    "free_energy": float(gl[5]),
                    "X6": float(gl[6]),
                    "F_exact_ED": F_ed,
                    "X6_exact_ED": X6_ed,
                }
            )

    assert F_osc[(1, 1)] < F_osc[(0, 0)] and F_osc[(1, 1)] >= F_ed - 1e-12
    inter_osc_F = F_osc[(1, 1)] - F_osc[(1, 0)] - F_osc[(0, 1)] + F_osc[(0, 0)]
    inter_osc_E = E_osc[(1, 1)] - E_osc[(1, 0)] - E_osc[(0, 1)] + E_osc[(0, 0)]
    np.testing.assert_allclose(inter_osc_F, inter_osc_E, atol=1e-13)

    # Quadrature convergence of kinetic energy AND ∂E_kin/∂a at nonstationary point (ν=1.5, σ=1, a=0.3):
    nu_ns, sig_ns, a_ns = 1.5, 1.0, 0.3
    ekin_ref = float(measure_hermite(jnp.asarray(nu_ns), jnp.asarray(sig_ns), jnp.asarray(a_ns))[0])
    dekin_ref = float(
        jax.grad(lambda a_: measure_hermite(jnp.asarray(nu_ns), jnp.asarray(sig_ns), a_)[0])(
            jnp.asarray(a_ns)
        )
    )
    quad_rows = []
    for order in (24, 36, 48, 64, 96, 128, 192, 256):
        ev = make_legendre_evaluator(order, bound=8.0)
        ekin_gl = float(ev(jnp.asarray(nu_ns), jnp.asarray(sig_ns), jnp.asarray(a_ns))[1])
        dekin_gl = float(
            jax.grad(lambda a_: ev(jnp.asarray(nu_ns), jnp.asarray(sig_ns), a_)[1])(
                jnp.asarray(a_ns)
            )
        )
        quad_rows.append(
            {
                "section": "part1b_quadrature",
                "order": order,
                "E_kin_gl": ekin_gl,
                "E_kin_ref": ekin_ref,
                "E_kin_err": abs(ekin_gl - ekin_ref),
                "dE_kin_da_gl": dekin_gl,
                "dE_kin_da_ref": dekin_ref,
                "dE_kin_da_err": abs(dekin_gl - dekin_ref),
            }
        )
    assert quad_rows[-1]["E_kin_err"] < 1e-10 and quad_rows[-1]["dE_kin_da_err"] < 1e-9

    print(
        f"[Part 1b quartic] F_ED={F_ed:.8f}, F00={F_osc[(0,0)]:.8f}, F10={F_osc[(1,0)]:.8f}, "
        f"F01={F_osc[(0,1)]:.8f}, F11={F_osc[(1,1)]:.8f}, Δ_int={inter_osc_F:+.6e}; "
        f"quad(256) err(E_kin)={quad_rows[-1]['E_kin_err']:.2e}, err(∂E_kin/∂a)={quad_rows[-1]['dE_kin_da_err']:.2e}"
    )
    return osc_rows, quad_rows, {"E_ed": E_ed, "S_ed": S_ed, "F_ed": F_ed, "X6_ed": X6_ed}


# ---------------------------------------------------------------------------
# 2. Matter representation (SpinSlater vs ExactKet) & moving-phonon closed orbit
# ---------------------------------------------------------------------------
def run_part2_matter_and_moving_orbit():
    # (a) Dressed bond: j = 1, U = 2, ω = 2, g = 1 (α = g/ω = 1/2)
    j_hop, U_val, omega, g_val = 1.0, 2.0, 2.0, 1.0
    alpha = g_val / omega
    U_star = U_val - g_val**2 / omega  # 1.5
    j_star = j_hop * math.exp(-0.5 * alpha**2)
    a_pair = math.exp(-2.0 * alpha**2)

    space = SpinSectorSpace.create(2, 1, 1)
    d_vec = jnp.array([[0.5, -0.5]])
    weyl_static = WeylLangFirsov(alpha * d_vec, jnp.zeros_like(d_vec))
    Delta_vac = jnp.zeros(2)
    Gamma_vac = jnp.eye(2)
    K_b = jnp.array([[omega]])
    B_x = jnp.array([[0.5 * g_val, -0.5 * g_val]])
    t_bare = jnp.array([[0.0, -j_hop], [-j_hop, 0.0]], dtype=jnp.complex128)

    # ExactKet effective Hamiltonian matvec (subtract phonon zero-point ω/2 to match ω b† b):
    mv_eff_raw = ngsed_effective_matvec(
        space, Delta_vac, Gamma_vac, weyl_static, t_bare, K_b, K_b, B_x, U=U_val
    )
    mv_eff = lambda psi: mv_eff_raw(psi) - 0.5 * omega * psi

    # SpinSlater bonding determinant via DensityPhonon + LangFirsov (EXACT same operator reduction!):
    orb_b = jnp.array([[1.0], [1.0]]) / math.sqrt(2.0)
    slater_bond = vqs.SpinSlater(down=orb_b, up=orb_b)
    lf_bond = transformations.LangFirsov(
        jnp.array([[0.5 * alpha, -0.5 * alpha, 0.5 * alpha, -0.5 * alpha]])
    )
    V_hub = jnp.zeros((4, 4)).at[0, 2].set(U_val).at[2, 0].set(U_val).at[1, 3].set(U_val).at[3, 1].set(U_val)
    H_dp_bond = operator.DensityPhonon(
        hopping=jnp.block([[t_bare.real, jnp.zeros((2, 2))], [jnp.zeros((2, 2)), t_bare.real]]),
        K_x=K_b,
        K_p=K_b,
        B_x=jnp.array([[0.5 * g_val, -0.5 * g_val, 0.5 * g_val, -0.5 * g_val]]),
        V=V_hub,
        constant=-0.5 * omega,
    )
    ref_slater_pg = vqs.ProductGaussian(
        vqs.BosonGaussian.vacuum(1), vqs.FermionGaussian(slater_bond.Gamma_f)
    )
    ng_slater = vqs.NonGaussian(ref_slater_pg, lf_bond)
    E_slater_bond = float(H_dp_bond.energy(ng_slater))

    # Pair transfer operator A = |D_L⟩⟨D_R| + |D_R⟩⟨D_L| acquires Weyl factor a = exp(-2 α²):
    # On SpinSlater (Wick): ⟨c_{L↓}† c_{L↑}† c_{R↑} c_{R↓}⟩ = ⟨c_{L↓}† c_{R↓}⟩⟨c_{L↑}† c_{R↑}⟩
    rho_dn_sl = slater_bond.down @ slater_bond.down.conj().T
    rho_up_sl = slater_bond.up @ slater_bond.up.conj().T
    pair_slater_bond = float(a_pair * 2.0 * (rho_dn_sl[0, 1] * rho_up_sl[0, 1]).real)

    # ExactKet on bonding determinant, symmetric doublon, antisymmetric doublon:
    psi_bond = jnp.full((2, 2), 0.5, dtype=jnp.complex128)
    psi_sym = jnp.array([[1.0, 0.0], [0.0, 1.0]], dtype=jnp.complex128) / math.sqrt(2.0)
    psi_anti = jnp.array([[1.0, 0.0], [0.0, -1.0]], dtype=jnp.complex128) / math.sqrt(2.0)

    def eval_ket(psi):
        hpsi = mv_eff(psi)
        E = float(jnp.vdot(psi, hpsi).real)
        var_red = float(jnp.vdot(hpsi, hpsi).real - E**2)
        pair_t = float(a_pair * 2.0 * (psi[0, 0].conj() * psi[1, 1]).real)
        rdm = np.asarray(ExactKet(psi, space).one_spin_rdm())
        return E, var_red, pair_t, rdm

    E_ket_bond, var_bond_red, pair_ket_bond, _ = eval_ket(psi_bond)
    E_sym, var_sym_red, pair_sym, rdm_sym = eval_ket(psi_sym)
    E_anti, var_anti_red, pair_anti, rdm_anti = eval_ket(psi_anti)
    # Equal mixture ½|D_L⟩⟨D_L| + ½|D_R⟩⟨D_R|:
    pair_mix = 0.0
    rdm_mix = 0.5 * np.eye(2)

    np.testing.assert_allclose(E_slater_bond, 0.5 * U_star - 2.0 * j_star, atol=1e-13)
    np.testing.assert_allclose(E_ket_bond, E_slater_bond, atol=1e-13)
    np.testing.assert_allclose(pair_slater_bond, 0.5 * a_pair, atol=1e-13)
    np.testing.assert_allclose(pair_ket_bond, pair_slater_bond, atol=1e-13)
    np.testing.assert_allclose(pair_sym, +a_pair, atol=1e-13)
    np.testing.assert_allclose(pair_anti, -a_pair, atol=1e-13)
    np.testing.assert_allclose(var_anti_red, 0.0, atol=1e-13)
    # Verify all three states (sym, anti, mix) have IDENTICAL one-body density matrices!
    np.testing.assert_allclose(rdm_sym, rdm_mix, atol=1e-14)
    np.testing.assert_allclose(rdm_anti, rdm_mix, atol=1e-14)

    # Full coupled electron-phonon energy variance on antisymmetric doublon via 4 × 24 Fock ED:
    n_fock = 24
    b_op = np.diag(np.sqrt(np.arange(1, n_fock, dtype=np.complex128)), 1)
    bd_op = b_op.conj().T
    I_f = np.eye(n_fock, dtype=np.complex128)
    D_mat = np.diag([1.0, 0.0, 0.0, -1.0])
    H_hop_4 = np.array(
        [
            [0.0, -j_hop, -j_hop, 0.0],
            [-j_hop, 0.0, 0.0, -j_hop],
            [-j_hop, 0.0, 0.0, -j_hop],
            [0.0, -j_hop, -j_hop, 0.0],
        ],
        dtype=np.complex128,
    )
    H_full_ep = (
        np.kron(H_hop_4 + U_val * np.diag([1.0, 0.0, 0.0, 1.0]), I_f)
        + omega * np.kron(np.eye(4), bd_op @ b_op)
        + g_val * np.kron(D_mat, b_op + bd_op)
    )
    # Coherent states |±α⟩ in truncated Fock basis:
    vac_f = np.zeros(n_fock, dtype=np.complex128)
    vac_f[0] = 1.0
    coh_minus = _expm_herm(1j * (-alpha * bd_op + alpha * b_op), -1j) @ vac_f
    coh_plus = _expm_herm(1j * (+alpha * bd_op - alpha * b_op), -1j) @ vac_f
    e_LL = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.complex128)
    e_RR = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.complex128)
    psi_anti_full = (np.kron(e_LL, coh_minus) - np.kron(e_RR, coh_plus)) / math.sqrt(2.0)
    Hpsi_anti = H_full_ep @ psi_anti_full
    E_anti_full = float(np.vdot(psi_anti_full, Hpsi_anti).real)
    var_anti_full = float(np.vdot(Hpsi_anti, Hpsi_anti).real - E_anti_full**2)
    var_anti_exact = 2.0 * j_hop**2 * (1.0 - a_pair)
    np.testing.assert_allclose(E_anti_full, U_star, atol=1e-12)
    np.testing.assert_allclose(var_anti_full, var_anti_exact, atol=1e-12)

    print(
        f"[Part 2a matter] bonding: Slater E={E_slater_bond:.8f} == ExactKet E={E_ket_bond:.8f}, "
        f"pair={pair_slater_bond:.8f}; doublons: sym={pair_sym:+.6f}, anti={pair_anti:+.6f}; "
        f"anti Var_red={var_anti_red:.2e} vs Var_full={var_anti_full:.8f} (2j²(1-a)={var_anti_exact:.8f})"
    )

    # (b) Moving-phonon closed-orbit bond phase: j = U = δ = 0, ω = 2, g = 1, α = 1/2
    T_orb = 2.0 * math.pi / omega
    n_steps = 160
    dt_orb = T_orb / n_steps
    ts_orb = np.linspace(0.0, T_orb, n_steps + 1)
    t_zero = jnp.zeros((2, 2), dtype=jnp.complex128)

    ket_cur = ExactKet(psi_bond, space)
    H_ep_orb = omega * np.kron(np.eye(4), bd_op @ b_op) + g_val * np.kron(D_mat, b_op + bd_op)
    psi_ep0 = np.kron(np.full(4, 0.5, dtype=np.complex128), vac_f)

    z_mag_weyl = np.zeros(n_steps + 1)
    purity_weyl = np.zeros(n_steps + 1)
    purity_exact = np.zeros(n_steps + 1)
    vac_fid_ed = np.zeros(n_steps + 1)
    z_mag_ed = np.zeros(n_steps + 1)
    max_C_err_orb = 0.0

    for k_idx in range(n_steps + 1):
        t_cur = ts_orb[k_idx]
        z_t = alpha * (np.exp(-1j * omega * t_cur) - 1.0)
        z_mag_weyl[k_idx] = abs(z_t)

        # Electronic one-spin RDM purity Tr((C C†)²) in the moving Weyl frame:
        rdm_k = np.asarray(ket_cur.one_spin_rdm())
        purity_weyl[k_idx] = float(np.trace(rdm_k @ rdm_k).real)

        # Analytic formula: φ(t) = α²(ω t - sin ω t), Tr((C C†)²) = (1 + cos² φ)/2
        phi_an = (alpha**2) * (omega * t_cur - math.sin(omega * t_cur))
        purity_exact[k_idx] = 0.5 * (1.0 + math.cos(phi_an) ** 2)

        # Coupled electron-phonon Fock ED at time t_cur:
        psi_ep_t = _expm_herm(H_ep_orb, -1j * t_cur) @ psi_ep0
        mat_ep = psi_ep_t.reshape(4, n_fock)
        vac_fid_ed[k_idx] = float(np.sum(np.abs(mat_ep[:, 0]) ** 2))
        # Conditional displacement magnitude on |LL⟩ branch (D = +1):
        branch_LL = mat_ep[0] / np.linalg.norm(mat_ep[0])
        z_mag_ed[k_idx] = float(abs(np.vdot(branch_LL, b_op @ branch_LL)))

        # Un-displace coupled ED state by U_Weyl(t)† to compare electronic amplitude matrix C(t) directly!
        wx_now = alpha * (1.0 - math.cos(omega * t_cur))
        wp_now = alpha * math.sin(omega * t_cur)
        # U_Weyl(t) = exp(i (p w_x - x w_p) D) = exp((z b† - z* b) D) with z = -(w_x + i w_p) = α(e^{-iωt}-1)!
        z_disp = -(wx_now + 1j * wp_now)
        U_disp_LL = _expm_herm(1j * (z_disp * bd_op - np.conj(z_disp) * b_op), -1j)
        U_disp_RR = _expm_herm(1j * (-z_disp * bd_op + np.conj(z_disp) * b_op), -1j)
        C_ed_t = np.array(
            [
                [np.vdot(vac_f, U_disp_LL.conj().T @ mat_ep[0]), mat_ep[1, 0]],
                [mat_ep[2, 0], np.vdot(vac_f, U_disp_RR.conj().T @ mat_ep[3])],
            ],
            dtype=np.complex128,
        )
        C_weyl_t = np.asarray(ket_cur.psi) * np.exp(1j * 0.5 * omega * t_cur)
        C_weyl_t = C_weyl_t * (C_ed_t[0, 1] / C_weyl_t[0, 1])
        max_C_err_orb = max(max_C_err_orb, float(np.max(np.abs(C_weyl_t - C_ed_t))))

        if k_idx < n_steps:
            # 2-stage 4th-order Gauss-Legendre Krylov step (c = 1/2 ± 1/(2√3)):
            for c_gl in (0.5 - 0.5 / math.sqrt(3.0), 0.5 + 0.5 / math.sqrt(3.0)):
                t_s = t_cur + c_gl * dt_orb
                wx_s = alpha * (1.0 - math.cos(omega * t_s)) * d_vec
                wp_s = alpha * math.sin(omega * t_s) * d_vec
                dwx_s = alpha * omega * math.sin(omega * t_s) * d_vec
                dwp_s = alpha * omega * math.cos(omega * t_s) * d_vec
                mv_t = ngsed_effective_matvec(
                    space,
                    Delta_vac,
                    Gamma_vac,
                    WeylLangFirsov(wx_s, wp_s),
                    t_zero,
                    K_b,
                    K_b,
                    B_x,
                    dW_x=dwx_s,
                    dW_p=dwp_s,
                )
                ket_cur = ket_cur.krylov_step(mv_t, 0.5 * dt_orb, m=4)

    C_final = np.asarray(ket_cur.psi) * np.exp(1j * 0.5 * omega * T_orb)
    C_final = C_final * (0.5 / C_final[0, 1])
    C_exact = 0.5 * np.array([[1j, 1.0], [1.0, 1j]], dtype=np.complex128)
    np.testing.assert_allclose(C_final, C_exact, atol=1e-10)
    np.testing.assert_allclose(purity_weyl, purity_exact, atol=1e-10)
    np.testing.assert_allclose(z_mag_weyl, z_mag_ed, atol=1e-10)
    np.testing.assert_allclose(vac_fid_ed[-1], 1.0, atol=1e-10)
    np.testing.assert_allclose(purity_weyl[-1], 0.5, atol=1e-10)
    assert max_C_err_orb < 1e-10

    print(
        f"[Part 2b orbit] t=2π/ω: |z|={z_mag_ed[-1]:.2e}, vac_fid={vac_fid_ed[-1]:.10f}, "
        f"purity: 1.0 -> {purity_weyl[-1]:.10f}, max|C_Weyl - C_ED|={max_C_err_orb:.2e}"
    )
    matter_summary = {
        "section": "part2_matter_and_orbit",
        "U_star": U_star,
        "j_star": j_star,
        "a_pair": a_pair,
        "E_slater_bond": E_slater_bond,
        "E_exactket_bond": E_ket_bond,
        "pair_slater_bond": pair_slater_bond,
        "pair_exactket_bond": pair_ket_bond,
        "pair_sym_doublon": pair_sym,
        "pair_anti_doublon": pair_anti,
        "pair_mixture": pair_mix,
        "anti_var_reduced": var_anti_red,
        "anti_var_full_ed": var_anti_full,
        "anti_var_exact": var_anti_exact,
        "orbit_purity_init": float(purity_weyl[0]),
        "orbit_purity_final": float(purity_weyl[-1]),
        "orbit_vac_fidelity_final": float(vac_fid_ed[-1]),
        "orbit_max_C_err_vs_ed": max_C_err_orb,
    }
    return matter_summary, ts_orb, z_mag_weyl, z_mag_ed, purity_weyl, vac_fid_ed


# ---------------------------------------------------------------------------
# 3. Forced harmonic oscillator integrators (RK4 vs Heun) & linear response
# ---------------------------------------------------------------------------
def run_part3_integrators_and_response():
    f0 = 0.5
    Omega_p = 1.3
    w_p = 2.0 * Omega_p
    T_end = 4.0
    t_checks = np.linspace(0.4, T_end, 10)  # common physical times divisible by all dt!

    def force_step(t):
        return jnp.asarray(f0)

    def exact_step(t):
        return 2.0 * f0 * (1.0 - np.cos(t))

    def force_pulse(t):
        return f0 * jnp.sin(Omega_p * t) ** 2

    def exact_pulse(t):
        return f0 * (1.0 - np.cos(t)) - (f0 / (1.0 - w_p**2)) * (np.cos(w_p * t) - np.cos(t))

    I2 = jnp.eye(2)

    def rhs_forced(t, state, force_fn):
        H_t = operator.Harmonic(I2, linear=jnp.array([-force_fn(t), 0.0]))
        return state.real_time_rhs(H_t)

    def integrate(method: str, force_fn, dt: float):
        n_steps = int(round(T_end / dt))
        state0 = vqs.Coherent(jnp.zeros(2))

        def step_fn(carry, idx):
            st = carry
            t = idx * dt
            if method == "rk4":
                k1 = rhs_forced(t, st, force_fn)
                k2 = rhs_forced(
                    t + 0.5 * dt, vqs.Coherent(st.Delta_R + 0.5 * dt * k1.Delta_R), force_fn
                )
                k3 = rhs_forced(
                    t + 0.5 * dt, vqs.Coherent(st.Delta_R + 0.5 * dt * k2.Delta_R), force_fn
                )
                k4 = rhs_forced(
                    t + dt, vqs.Coherent(st.Delta_R + dt * k3.Delta_R), force_fn
                )
                st_new = vqs.Coherent(
                    st.Delta_R
                    + (dt / 6.0) * (k1.Delta_R + 2.0 * k2.Delta_R + 2.0 * k3.Delta_R + k4.Delta_R)
                )
            elif method == "heun":
                k1 = rhs_forced(t, st, force_fn)
                k2 = rhs_forced(t + dt, vqs.Coherent(st.Delta_R + dt * k1.Delta_R), force_fn)
                st_new = vqs.Coherent(st.Delta_R + 0.5 * dt * (k1.Delta_R + k2.Delta_R))
            else:
                raise ValueError(method)
            return st_new, st_new.Delta_R[0]

        _, xs = jax.lax.scan(step_fn, state0, jnp.arange(n_steps))
        return np.asarray(xs)

    dts = (0.2, 0.1, 0.05, 0.025, 0.0125)
    int_rows = []
    for f_name, f_fn, ex_fn in (("step", force_step, exact_step), ("pulse", force_pulse, exact_pulse)):
        ex_vals = ex_fn(t_checks)
        for method in ("heun", "rk4"):
            errs = []
            for dt in dts:
                xs = integrate(method, f_fn, dt)
                idx_chk = np.round(t_checks / dt).astype(int) - 1
                err = float(np.max(np.abs(xs[idx_chk] - ex_vals)))
                errs.append(err)
                int_rows.append(
                    {
                        "section": "part3_integrators",
                        "force": f_name,
                        "method": method,
                        "dt": dt,
                        "max_err": err,
                    }
                )
            # Verify convergence order on finest pair: log2(err(2dt)/err(dt)) ≈ 4 (RK4) or 2 (Heun)!
            order_est = math.log2(errs[-2] / errs[-1])
            expected_ord = 4.0 if method == "rk4" else 2.0
            assert abs(order_est - expected_ord) < 0.15, f"{f_name} {method}: order={order_est}"

    # Linear response χ(z) via `observable.linear_response.flow_susceptibility` vs exact 2/(1 - z²):
    eta = 0.15
    omegas = np.linspace(0.0, 3.0, 121)
    zs = jnp.asarray(omegas + 1j * eta)

    def rhs_h(state, h):
        return state.real_time_rhs(operator.Harmonic(I2, linear=jnp.array([-h, 0.0])))

    def readout_x(state, h):
        return state.Delta_R[0]

    chi_flow = np.asarray(
        flow_susceptibility(rhs_h, readout_x, vqs.Coherent(jnp.zeros(2)), zs)
    )
    chi_exact = 2.0 / (1.0 - (omegas + 1j * eta) ** 2)
    max_chi_err = float(np.max(np.abs(chi_flow - chi_exact)))
    assert max_chi_err < 1e-13

    # Independent time-domain Laplace transform of impulse/step response χ_TD(z) = -i z ∫_0^∞ x_step(t)/f_0 e^{i z t} dt:
    # Since x_step(t) / f_0 = 2 (1 - cos t), its derivative is the impulse response g(t) = 2 sin t = p_step(t) / f_0!
    # Check using RK4 trajectory of step force over t ∈ [0, 120] (e^{-η T} ≈ 1.5e-8):
    dt_lr = 0.02
    T_lr = 120.0
    n_lr = int(round(T_lr / dt_lr))
    st0 = vqs.Coherent(jnp.zeros(2))
    H_step = operator.Harmonic(I2, linear=jnp.array([-1.0, 0.0]))
    _, p_traj = jax.lax.scan(
        lambda s, _: (
            (s_n := vqs.Coherent(
                s.Delta_R
                + (dt_lr / 6.0)
                * (
                    (k1 := s.real_time_rhs(H_step).Delta_R)
                    + 2.0 * (k2 := vqs.Coherent(s.Delta_R + 0.5 * dt_lr * k1).real_time_rhs(H_step).Delta_R)
                    + 2.0 * (k3 := vqs.Coherent(s.Delta_R + 0.5 * dt_lr * k2).real_time_rhs(H_step).Delta_R)
                    + vqs.Coherent(s.Delta_R + dt_lr * k3).real_time_rhs(H_step).Delta_R
                )
            )),
            s.Delta_R[1],  # p(t) = x'(t) = impulse response g(t) = 2 sin(t)!
        ),
        st0,
        None,
        length=n_lr,
    )
    ts_lr = np.arange(n_lr) * dt_lr
    g_td = np.asarray(p_traj)
    # Trapezoid rule on ∫_0^{T_lr} g(t) e^{i (ω + i η) t} dt:
    w_trap = np.full(n_lr, dt_lr)
    w_trap[0] *= 0.5
    w_trap[-1] *= 0.5
    chi_td = (np.exp(1j * np.outer(omegas + 1j * eta, ts_lr)) @ (w_trap * g_td))
    max_td_err = float(np.max(np.abs(chi_td - chi_exact)))
    assert max_td_err < 1e-4

    print(
        f"[Part 3 osc] RK4(0.0125) pulse err={int_rows[-1]['max_err']:.2e}, "
        f"Heun(0.0125) pulse err={[r['max_err'] for r in int_rows if r['force']=='pulse' and r['method']=='heun'][-1]:.2e}; "
        f"χ(z) max_err(flow)={max_chi_err:.2e}, max_err(TD)={max_td_err:.2e}"
    )
    return int_rows, omegas, chi_flow, chi_exact, chi_td, max_chi_err, max_td_err


# ---------------------------------------------------------------------------
# 4. Bose-polaron vacuum agreement (4-mode recoil Hamiltonian)
# ---------------------------------------------------------------------------
def run_part4_bose_polaron_vacuum():
    M = 4
    k_vec = jnp.array([-1.4, -0.35, 0.65, 1.6])
    m_imp = 1.2
    omega_k = 0.85 + 0.45 * k_vec**2 + 0.5 * (k_vec**2) / m_imp
    V_1b = jnp.array(
        [
            [0.18, 0.30, -0.14, 0.10],
            [0.30, -0.08, 0.24, -0.12],
            [-0.14, 0.24, 0.14, 0.22],
            [0.10, -0.12, 0.22, 0.05],
        ]
    )
    W_rec = jnp.outer(k_vec, k_vec) / m_imp

    H_bp = operator.BosePolaronRecoil(omega=omega_k, V=V_1b, W=W_rec)
    vac_g = vqs.BosonGaussian.vacuum(M)
    lin_g = tangent.linearize(H_bp, vac_g)
    modes_g = lin_g.modes()

    # Displacement-only Coherent control (misses all 10 2-boson modes!):
    lin_c = tangent.linearize(H_bp, vqs.Coherent(jnp.zeros(2 * M)))
    modes_c = lin_c.modes()

    sp_012 = fock.BosonFock(M, 2, total_cutoff=True)
    H_012 = np.asarray(fock.to_dense(H_bp, sp_012))
    basis = list(sp_012.basis_tuples)
    eigs_012, evecs_012 = np.linalg.eigh(H_012)
    # 1 vacuum + 4 one-boson + 10 two-boson = 15 states -> 14 positive excitation frequencies!
    assert len(eigs_012) == 15 and modes_g.frequencies.shape == (14,) and modes_c.frequencies.shape == (4,)
    np.testing.assert_allclose(modes_g.frequencies, eigs_012[1:], rtol=1e-12, atol=1e-12)

    # 1-boson probe A_1 = b_0 + b_0† = x_0:
    x_vac, restore_vac = tangent.real_chart(vac_g)
    g_A1 = jax.grad(lambda x: restore_vac(x).Delta_R[0])(x_vac)
    W_g1 = np.asarray(lin_g.response_weights(modes_g, lin_g.basis.T @ g_A1))
    W_ed1 = np.abs(evecs_012[basis.index((0,)), 1:]) ** 2
    np.testing.assert_allclose(W_g1, W_ed1, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(np.sum(W_g1), 1.0, atol=1e-12)

    # 2-boson probe A_2 = b_0 b_1 + b_0† b_1† = ½ (x_0 x_1 - p_0 p_1):
    def exp_A2(x):
        st = restore_vac(x)
        return 0.5 * (
            st.Gamma_b[0, 1]
            - st.Gamma_b[M, M + 1]
            + st.Delta_R[0] * st.Delta_R[1]
            - st.Delta_R[M] * st.Delta_R[M + 1]
        )

    g_A2 = jax.grad(exp_A2)(x_vac)
    W_g2 = np.asarray(lin_g.response_weights(modes_g, lin_g.basis.T @ g_A2))
    W_ed2 = np.abs(evecs_012[basis.index((0, 1)), 1:]) ** 2
    np.testing.assert_allclose(W_g2, W_ed2, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(np.sum(W_g2), 1.0, atol=1e-12)

    # Verify Coherent matches ONLY the 4 one-boson modes:
    eigs_1b = np.linalg.eigvalsh(np.asarray(jnp.diag(omega_k) + V_1b))
    np.testing.assert_allclose(modes_c.frequencies, eigs_1b, rtol=1e-12, atol=1e-12)

    bp_rows = []
    for idx in range(14):
        bp_rows.append(
            {
                "section": "part4_bose_polaron_vacuum",
                "mode_idx": idx,
                "freq_gaussian": float(modes_g.frequencies[idx]),
                "freq_012_ed": float(eigs_012[idx + 1]),
                "freq_err": float(abs(modes_g.frequencies[idx] - eigs_012[idx + 1])),
                "W1_gaussian": float(W_g1[idx]),
                "W1_012_ed": float(W_ed1[idx]),
                "W2_gaussian": float(W_g2[idx]),
                "W2_012_ed": float(W_ed2[idx]),
            }
        )
    print(
        f"[Part 4 polaron] 14 modes (4×1b + 10×2b): max_freq_err={max(r['freq_err'] for r in bp_rows):.2e}, "
        f"max_W1_err={np.max(np.abs(W_g1 - W_ed1)):.2e}, max_W2_err={np.max(np.abs(W_g2 - W_ed2)):.2e}"
    )
    return bp_rows, np.asarray(modes_g.frequencies), W_g1, W_ed1, W_g2, W_ed2


@plotting.style()
def make_figure(
    bond_rows,
    osc_rows,
    osc_ed,
    quad_rows,
    ts_orb,
    z_mag_weyl,
    z_mag_ed,
    purity_weyl,
    vac_fid_ed,
    int_rows,
    omegas,
    chi_flow,
    chi_exact,
    bp_freqs,
    W_g1,
    W_ed1,
    W_g2,
    W_ed2,
):
    """Build clean 2×2 publication figure `comparisons.pdf` covering all four comparisons."""
    fig = Figure(figsize=(9.6, 6.2))
    (ax1, ax2), (ax3, ax4) = fig.subplots(2, 2)

    # Panel (a): Thermal 4-combo (M_i, w_j) free-energy shifts ΔF = F_{ij} - F_{00}
    # Show BOTH fixed-count bond AND mapped quartic oscillator side by side!
    b_F00 = [r["free_energy"] for r in bond_rows if (r["i"], r["j"]) == (0, 0)][0]
    b_dF = [r["free_energy"] - b_F00 for r in bond_rows]
    o_F00 = [r["free_energy"] for r in osc_rows if (r["i"], r["j"]) == (0, 0)][0]
    o_dF = [r["free_energy"] - o_F00 for r in osc_rows]

    x_c = np.arange(4)
    w_bar = 0.34
    ax1.axhline(0.0, color=plotting.GRAY, lw=0.55)
    ax1.bar(x_c - w_bar / 2, b_dF, width=w_bar, color=plotting.BLUE, alpha=0.88, label="2-site bond ($U=T\\ln 2$)")
    ax1.bar(
        x_c + w_bar / 2,
        [10.0 * v for v in o_dF],
        width=w_bar,
        color=plotting.RUST,
        alpha=0.85,
        label=r"Quartic osc. ($\times 10$, $T=1$)",
    )
    ax1.set_title(r"(a) Thermal $(M_i,w_j)$ cross-table: $F_{ij}-F_{00}$")
    ax1.set_xticks(x_c, [r"$(M_0,w_0)$", r"$(M_0,w_1)$", r"$(M_1,w_0)$", r"$(M_1,w_1)$"])
    ax1.set_ylabel(r"Free-energy shift $\Delta F$")
    ax1.set_ylim(-0.08, 0.085)
    ax1.legend(loc="upper right", fontsize=7.2)

    # Panel (b): Moving-phonon closed-orbit bond phase (ExactKet + WeylLangFirsov vs Fock ED)
    t_norm = ts_orb / ts_orb[-1]
    ax2.plot(t_norm, z_mag_weyl, color=plotting.BLUE, lw=1.4, label=r"Phonon $|z(t)|$ (Weyl)")
    ax2.plot(t_norm[::10], z_mag_ed[::10], "o", color=plotting.BLUE, markersize=3.0, fillstyle="none")
    ax2.plot(
        t_norm,
        purity_weyl,
        color=plotting.RUST,
        lw=1.4,
        label=r"One-spin purity $\mathrm{Tr}((CC^\dagger)^2)$",
    )
    ax2.plot(
        t_norm,
        vac_fid_ed,
        color=plotting.GRAY,
        lw=1.1,
        ls="--",
        label=r"Phonon vacuum $|\langle 0_{\mathrm{ph}}|\Psi\rangle|^2$ (ED)",
    )
    ax2.axhline(0.5, color=plotting.RUST, lw=0.55, ls=":")
    ax2.plot(1.0, 0.5, "D", color=plotting.RUST, markersize=4.5, zorder=5)
    ax2.annotate(
        r"$CC^\dagger=I/2$ (rank 2)",
        (1.0, 0.5),
        xytext=(-136, -24),
        textcoords="offset points",
        fontsize=7.3,
        color=plotting.RUST,
        arrowprops=dict(arrowstyle="-", color=plotting.RUST, lw=0.6, alpha=0.7),
    )
    ax2.set_title(r"(b) Moving-phonon closed orbit ($\omega=2,\ g=1,\ \alpha=1/2$)")
    ax2.set_xlabel(r"Time $\omega t / (2\pi)$")
    ax2.set_ylabel("Amplitude / purity")
    ax2.set_xlim(0.0, 1.0)
    ax2.set_ylim(-0.04, 1.08)
    ax2.legend(loc="lower left", fontsize=7.0)

    # Panel (c): Forced oscillator integrator convergence (RK4 vs Heun) + inset χ(z)
    dts_p = np.array([r["dt"] for r in int_rows if r["force"] == "pulse" and r["method"] == "rk4"])
    err_rk4_p = np.array([r["max_err"] for r in int_rows if r["force"] == "pulse" and r["method"] == "rk4"])
    err_rk4_s = np.array([r["max_err"] for r in int_rows if r["force"] == "step" and r["method"] == "rk4"])
    err_heu_p = np.array([r["max_err"] for r in int_rows if r["force"] == "pulse" and r["method"] == "heun"])
    err_heu_s = np.array([r["max_err"] for r in int_rows if r["force"] == "step" and r["method"] == "heun"])

    from matplotlib.ticker import NullFormatter

    ax3.loglog(dts_p, err_heu_p, "s-", color=plotting.RUST, label=r"Heun pulse ($\propto \Delta t^2$)")
    ax3.loglog(dts_p, err_heu_s, "s--", color=plotting.RUST, alpha=0.65, label="Heun step")
    ax3.loglog(dts_p, err_rk4_p, "o-", color=plotting.BLUE, label=r"RK4 pulse ($\propto \Delta t^4$)")
    ax3.loglog(dts_p, err_rk4_s, "o--", color=plotting.BLUE, alpha=0.65, label="RK4 step")
    ax3.set_title(r"(c) Forced oscillator: RK4 vs Heun & $\chi(z)=2/(1-z^2)$")
    ax3.set_xlabel(r"Step size $\Delta t$")
    ax3.set_ylabel(r"Max $|x(t)-x_{\mathrm{exact}}(t)|$")
    ax3.set_xticks(dts_p)
    ax3.set_xticklabels([f"{d:g}" for d in dts_p])
    ax3.xaxis.set_minor_formatter(NullFormatter())
    ax3.set_ylim(1.0e-10, 6e-2)
    ax3.legend(loc="upper left", fontsize=6.7)

    ins = ax3.inset_axes([0.59, 0.09, 0.38, 0.29])
    ins.set_facecolor("white")
    ins.plot(omegas, chi_flow.imag, color=plotting.INK, lw=1.2)
    ins.plot(omegas[::10], chi_exact.imag[::10], "o", color=plotting.RUST, markersize=2.1)
    ins.set_xlabel(r"$\omega$", fontsize=6.3, labelpad=0.5)
    ins.set_ylabel(r"$\mathrm{Im}\,\chi$", fontsize=6.3, labelpad=1)
    ins.tick_params(labelsize=5.8)
    ins.set_xlim(0.0, 2.6)

    # Panel (d): Bose-polaron 4-mode vacuum agreement (Gaussian tangent vs exact 0/1/2 Fock ED)
    ax4.vlines(bp_freqs, 0.0, W_g1, color=plotting.BLUE, lw=1.8, label=r"1-boson $A_1$: Gaussian TDVP")
    ax4.plot(bp_freqs, W_ed1, "o", color=plotting.BLUE, markersize=4.5, fillstyle="none", label=r"1-boson: 0/1/2-Fock ED")
    ax4.vlines(bp_freqs, 0.0, -W_g2, color=plotting.RUST, lw=1.8, label=r"2-boson $A_2$: Gaussian TDVP")
    ax4.plot(bp_freqs, -W_ed2, "s", color=plotting.RUST, markersize=4.2, fillstyle="none", label=r"2-boson: 0/1/2-Fock ED")
    ax4.axhline(0.0, color=plotting.GRAY, lw=0.6)
    ax4.set_title(r"(d) Bose-polaron vacuum: $T_0\mathcal{M}_G = \mathcal{H}_1\oplus\mathcal{H}_2$ (14 modes)")
    ax4.set_xlabel(r"Excitation frequency $\omega_\lambda$")
    ax4.set_ylabel(r"Spectral weight ($+W_1$ / $-W_2$)")
    ax4.set_ylim(-0.92, 1.08)
    ax4.legend(loc="lower right", fontsize=6.8)

    plotting.savepdf(fig, HERE / "comparisons.pdf")


def main():
    bond_rows, bond_summary = run_part1a_thermal_bond()
    osc_rows, quad_rows, osc_ed = run_part1b_quartic_oscillator()
    matter_summary, ts_orb, z_mag_weyl, z_mag_ed, purity_weyl, vac_fid_ed = (
        run_part2_matter_and_moving_orbit()
    )
    int_rows, omegas, chi_flow, chi_exact, chi_td, max_chi_err, max_td_err = (
        run_part3_integrators_and_response()
    )
    bp_rows, bp_freqs, W_g1, W_ed1, W_g2, W_ed2 = run_part4_bose_polaron_vacuum()

    osc_resp_summary = {
        "section": "part3_linear_response",
        "max_chi_flow_err": max_chi_err,
        "max_chi_td_err": max_td_err,
    }
    all_rows = (
        bond_rows
        + [bond_summary]
        + osc_rows
        + quad_rows
        + [matter_summary]
        + int_rows
        + [osc_resp_summary]
        + bp_rows
    )
    pd.DataFrame(all_rows).to_csv(HERE / "comparisons.csv", index=False, lineterminator="\n")
    make_figure(
        bond_rows,
        osc_rows,
        osc_ed,
        quad_rows,
        ts_orb,
        z_mag_weyl,
        z_mag_ed,
        purity_weyl,
        vac_fid_ed,
        int_rows,
        omegas,
        chi_flow,
        chi_exact,
        bp_freqs,
        W_g1,
        W_ed1,
        W_g2,
        W_ed2,
    )
    print("Saved comparisons.csv and comparisons.pdf successfully.")


if __name__ == "__main__":
    with jax.enable_x64():
        main()
