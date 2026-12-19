"""PRD §4 Study B: Combine independently developed spin ingredients.

Demonstrates three orthogonal axes of composition with zero bespoke energy formulas:
  1. 2×2 spin composition matrix ({Local TFIM chain, Dense disordered QSK} ×
     {Product SpinCoherent, CartanPhase dressed}) on N = 8 spins:
     All four entries evaluate through the exact same `SpinHamiltonian.energy`
     and `CartanPhase` conjugation; verifies family inclusion (M=0, U_out=I),
     strict energy lowering from Cartan entanglement on both local and disordered
     graphs, and exact agreement against 256-dim dense statevectors and ED.
  2. External pair-product `ClusterState` + cross-pair exchange (library_architecture.md §5):
     4-site ring H_0 = -Σ Z_i Z_j - (1/4) Σ X_i, cross-pair exchange
     B = (1/2)(X_2 X_3 + Y_2 Y_3), curve ψ(u) dressed by `CartanPhase` + outer
     cluster Hadamards. Verifies exact analytic curves ⟨H_0 - h B⟩, ⟨B⟩ = (1/8)cos(2u),
     ⟨Y_3⟩ = (√3/4)cos(2u) (and sign flip under opposite phase), minimum u_* = π/8
     (curvature 2√2), and uses ONE unified `branch_derivative` procedure to verify
     du_*/dh = -1/16, d⟨B⟩_*/dh = √2/128, and constrained conjugate-field slope
     dh/d⟨B⟩ = 64√2. Also verifies generic complex pairs with spectator Z_1 Z_3 phase
     and outer rotations against a 16-dim statevector, demonstrating that omitting
     the spectator contribution breaks the prediction.
  3. Cross-statistics single conjugation rule (library_architecture.md §4):
     A spin in |+⟩ coupled by U = exp(-i φ |0⟩⟨0| ⊗ N) through ONE `CartanPhase.expect_product`
     rule to (i) a second spin, (ii) a 2-site shared fermion, and (iii) a coherent boson
     (n̄ = 1.5), verifying ⟨σ_+⟩(φ), ⟨σ_+ N⟩(φ), and their JVP identity across φ ∈ [0, 2π]
     including the singular zero-overlap point φ = π (⟨σ_+⟩ = 0, ⟨σ_+ N⟩ = -1/4 without
     division by zero).
"""

from pathlib import Path
import math

import jax
import jax.numpy as jnp
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from gaussianx import minimizers, plotting
from gaussianx.gaussian import boson_twist, fermion_twist, fermions
from gaussianx.group import su2
from gaussianx.observable.linear_response import branch_derivative
from gaussianx.operator import SpinHamiltonian
from gaussianx.transformations import CartanPhase, LocalRotation
from gaussianx.vqs import ClusterState, NonGaussian, SpinCoherent

HERE = Path(__file__).parent

I2 = np.eye(2, dtype=np.complex128)
SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
SY = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)
SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=np.complex128)
PAULIS = (SX, SY, SZ)
HADAMARD = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)


def _kron_all(mats) -> np.ndarray:
    out = np.array([[1.0 + 0.0j]])
    for m in mats:
        out = np.kron(out, m)
    return out


def _dense_spin_H(H: SpinHamiltonian) -> np.ndarray:
    """Reference 2^N × 2^N dense Pauli matrix for small-N independent verification."""
    N = H.h.shape[0]
    dim = 1 << N
    mat = np.zeros((dim, dim), dtype=np.complex128)
    for i in range(N):
        for a in range(3):
            c1 = float(H.h[i, a])
            if c1 != 0.0:
                mat -= c1 * _kron_all([PAULIS[a] if k == i else I2 for k in range(N)])
        for j in range(i + 1, N):
            for a in range(3):
                for b in range(3):
                    c2 = float(H.J[i, j, a, b])
                    if c2 != 0.0:
                        mat -= c2 * _kron_all(
                            [PAULIS[a] if k == i else (PAULIS[b] if k == j else I2) for k in range(N)]
                        )
    return 0.5 * (mat + mat.conj().T)


def _z_eigs(N: int) -> np.ndarray:
    idx = np.arange(1 << N)
    return np.stack([1.0 - 2.0 * ((idx >> (N - 1 - k)) & 1) for k in range(N)], axis=1)


def _dense_cartan_spin_ket(q_in: np.ndarray, M: np.ndarray, q_out: np.ndarray | None) -> np.ndarray:
    """Explicit 2^N statevector for NonGaussian(SpinCoherent(q_in), CartanPhase(M, outer))."""
    N = q_in.shape[0]
    u_in = [np.asarray(su2.quat_to_su2(jnp.asarray(q_in[k]))) for k in range(N)]
    ket_dn = np.array([0.0, 1.0], dtype=np.complex128)
    psi = _kron_all([u_in[k] @ ket_dn for k in range(N)]).ravel()
    Z = _z_eigs(N)
    # CartanPhase uses V(M) = exp(-i/2 S_z^T M S_z) = exp(-i/8 Z^T M Z):
    M_sym = 0.5 * (M + M.T)
    psi = np.exp(-0.125j * np.einsum("sp,pq,sq->s", Z, M_sym, Z)) * psi
    if q_out is not None:
        u_out = [np.asarray(su2.quat_to_su2(jnp.asarray(q_out[k]))) for k in range(N)]
        psi = _kron_all(u_out) @ psi
    return psi


def run_part1_composition_matrix():
    """Part 1: 2×2 spin composition matrix ({Local TFIM, Disordered QSK} × {Product, Cartan})."""
    N = 8
    rng = np.random.default_rng(2026)

    # System 0: Local critical 1D periodic TFIM chain (J = 1, g = 1)
    H_local = SpinHamiltonian.tfim_chain(N, J=1.0, g=1.0, h_z=0.0, periodic=True)

    # System 1: Dense disordered QSK (J_{ij} ~ N(0, 1/N), g = 0.8)
    J_raw = rng.normal(scale=1.0 / math.sqrt(N), size=(N, N))
    J_qsk = 0.5 * (J_raw + J_raw.T)
    np.fill_diagonal(J_qsk, 0.0)
    H_qsk = SpinHamiltonian.transverse_ising(jnp.asarray(J_qsk), g=0.8, h_z=0.0)

    tri_i, tri_j = jnp.triu_indices(N, k=1)
    n_pairs = int(tri_i.shape[0])

    def norm_quats(q):
        return q / jnp.linalg.norm(q, axis=-1, keepdims=True)

    def make_M(m_upper):
        M = jnp.zeros((N, N), dtype=m_upper.dtype)
        M = M.at[tri_i, tri_j].set(m_upper)
        return M + M.T

    rows = []
    for sys_name, H_op in (("Local TFIM (N=8)", H_local), ("Disordered QSK (N=8)", H_qsk)):
        H_mat = _dense_spin_H(H_op)
        E_ed = float(np.linalg.eigvalsh(H_mat)[0])

        # 1. Product SpinCoherent (multi-start L-BFGS on H_op.energy directly):
        def loss_prod(q):
            return H_op.energy(SpinCoherent(norm_quats(q), spin=0.5))

        opt_prod = jax.jit(lambda q0: minimizers.lbfgs(loss_prod, q0, gtol=1e-11, max_steps=400))
        best_prod = None
        for seed_idx in range(4):
            q0 = jnp.asarray(rng.normal(size=(N, 4)))
            q0 = norm_quats(q0)
            res = opt_prod(q0)
            if best_prod is None or float(res.value) < float(best_prod.value):
                best_prod = res
        q_prod = np.asarray(norm_quats(best_prod.x))
        st_prod = SpinCoherent(jnp.asarray(q_prod), spin=0.5)
        E_prod = float(H_op.energy(st_prod))
        # Exact 2^N statevector cross-check:
        psi_prod_ed = _dense_cartan_spin_ket(q_prod, np.zeros((N, N)), None)
        np.testing.assert_allclose(E_prod, np.vdot(psi_prod_ed, H_mat @ psi_prod_ed).real, atol=1e-12)

        # Verify exact family inclusion at M = 0, outer = I:
        q_id = np.tile(np.array([1.0, 0.0, 0.0, 0.0]), (N, 1))
        st_embed = NonGaussian(
            st_prod,
            CartanPhase(jnp.zeros((N, N)), outer=LocalRotation(jnp.asarray(q_id), group="su2")),
        )
        E_embed = float(H_op.energy(st_embed))
        np.testing.assert_allclose(E_embed, E_prod, rtol=0, atol=1e-14)

        # 2. CartanPhase-dressed SpinCoherent (EXACT SAME H_op.energy, zero bespoke formulas!):
        def loss_cartan(params):
            q_in, q_out, m_up = params
            st = NonGaussian(
                SpinCoherent(norm_quats(q_in), spin=0.5),
                CartanPhase(make_M(m_up), outer=LocalRotation(norm_quats(q_out), group="su2")),
            )
            return H_op.energy(st)

        opt_cartan = jax.jit(
            lambda p0: minimizers.lbfgs(loss_cartan, p0, gtol=1e-10, max_steps=600)
        )
        best_cart = None
        for seed_idx in range(4):
            if seed_idx == 0:
                p0 = (
                    jnp.asarray(q_prod + 0.05 * rng.normal(size=(N, 4))),
                    jnp.asarray(q_id + 0.05 * rng.normal(size=(N, 4))),
                    jnp.asarray(0.15 * rng.normal(size=(n_pairs,))),
                )
            else:
                p0 = (
                    norm_quats(jnp.asarray(rng.normal(size=(N, 4)))),
                    norm_quats(jnp.asarray(rng.normal(size=(N, 4)))),
                    jnp.asarray(0.2 * rng.normal(size=(n_pairs,))),
                )
            res = opt_cartan(p0)
            if best_cart is None or float(res.value) < float(best_cart.value):
                best_cart = res

        q_in_opt = np.asarray(norm_quats(best_cart.x[0]))
        q_out_opt = np.asarray(norm_quats(best_cart.x[1]))
        M_opt = np.asarray(make_M(best_cart.x[2]))
        st_cart = NonGaussian(
            SpinCoherent(jnp.asarray(q_in_opt), spin=0.5),
            CartanPhase(jnp.asarray(M_opt), outer=LocalRotation(jnp.asarray(q_out_opt), group="su2")),
        )
        E_cart = float(H_op.energy(st_cart))
        psi_cart_ed = _dense_cartan_spin_ket(q_in_opt, M_opt, q_out_opt)
        np.testing.assert_allclose(E_cart, np.vdot(psi_cart_ed, H_mat @ psi_cart_ed).real, atol=1e-11)

        # Strict energy lowering by Cartan entanglement on BOTH local and disordered graphs:
        gain = E_prod - E_cart
        corr_total = E_prod - E_ed
        corr_frac = gain / corr_total
        assert gain > 0.05, f"Expected strict Cartan gain on {sys_name}, got {gain}"
        assert E_cart >= E_ed - 1e-11, "Variational principle violated!"

        rows.append(
            {
                "section": "part1_2x2_matrix",
                "system": sys_name,
                "E_product": E_prod,
                "E_embedded": E_embed,
                "E_cartan": E_cart,
                "E_exact_ED": E_ed,
                "cartan_gain": gain,
                "corr_recovered_frac": corr_frac,
                "prod_grad_inf": float(best_prod.gradient),
                "cartan_grad_inf": float(best_cart.gradient),
                "prod_converged": bool(best_prod.converged),
                "cartan_converged": bool(best_cart.converged),
                "max_abs_M": float(np.max(np.abs(M_opt))),
            }
        )
        print(
            f"[Part 1 2×2] {sys_name:22s}: E_prod={E_prod:.8f}, E_cartan={E_cart:.8f}, "
            f"E_ED={E_ed:.8f}, gain={gain:.6f} ({100*corr_frac:.1f}% of corr. energy)"
        )
    return rows


def run_part2_cluster_exchange():
    """Part 2: Pair-product ClusterState + cross-pair exchange + spectator check."""
    # 4-site ring H_0 = -Σ_{<ij>} Z_i Z_j - (1/4) Σ_i X_i
    H_0 = SpinHamiltonian.tfim_chain(4, J=1.0, g=0.25, h_z=0.0, periodic=True)
    # Cross-pair exchange B = (1/2)(X_2 X_3 + Y_2 Y_3) (0-indexed sites 1 and 2)
    J_xy_B = jnp.zeros((4, 4), dtype=jnp.float64).at[1, 2].set(-0.5).at[2, 1].set(-0.5)
    B_op = SpinHamiltonian.xxz_exchange(J_xy_B, jnp.zeros((4, 4), dtype=jnp.float64))
    # Single-site Y_3 probe (0-indexed site 2): H = -Σ h_ia σ_i^a => h[2, 1] = -1 gives +⟨Y_3⟩
    h_Y3 = jnp.zeros((4, 3), dtype=jnp.float64).at[2, 1].set(-1.0)
    Y3_op = SpinHamiltonian(jnp.zeros((4, 4, 3, 3), dtype=jnp.float64), h_Y3)

    # Local pair charges: Pauli Z eigenvalues on {|00⟩, |01⟩, |10⟩, |11⟩}
    q_pair = jnp.array([[1.0, 1.0, -1.0, -1.0], [1.0, -1.0, 1.0, -1.0]], dtype=jnp.float64)
    charges = jnp.stack([q_pair, q_pair], axis=0)  # (N_c=2, k_c=2, d_c=4)

    W = jnp.asarray(HADAMARD)
    I2_j = jnp.eye(2, dtype=jnp.complex128)
    U_outer = jnp.stack([jnp.kron(W, W), jnp.kron(I2_j, W)], axis=0)  # W_1 W_2, W_4
    psi_pair1 = jnp.kron(W, I2_j) @ jnp.array(
        [math.cos(math.pi / 6.0), 0.0, 0.0, math.sin(math.pi / 6.0)], dtype=jnp.complex128
    )

    def make_state(u, phase_angle=math.pi / 6.0):
        psi0 = jnp.array([jnp.cos(u), 0.0, 0.0, jnp.sin(u)], dtype=jnp.complex128)
        psi = jnp.stack([psi0, psi_pair1], axis=0)
        # V(M) = exp(-i/2 Q^T M Q) with Q = Z => M[1,2] = M[2,1] = phase_angle gives exp(-i phase_angle Z_2 Z_3)
        M = jnp.zeros((4, 4), dtype=jnp.float64).at[1, 2].set(phase_angle).at[2, 1].set(phase_angle)
        return NonGaussian(
            ClusterState(psi, charges),
            CartanPhase(M, outer=LocalRotation(U_outer, group="cluster")),
        )

    def H_coupled(h):
        return SpinHamiltonian(H_0.J - h * B_op.J, H_0.h - h * B_op.h)

    def E_curve(u, h=0.0):
        return H_coupled(h).energy(make_state(u))

    def B_curve(u):
        return B_op.energy(make_state(u))

    def Y3_curve(u, phase_angle=math.pi / 6.0):
        return Y3_op.energy(make_state(u, phase_angle=phase_angle))

    # 1. Verify exact analytic curves across u ∈ [0, π]:
    us = np.linspace(0.0, math.pi, 65)
    h_test = 0.7
    E_vals = np.array([float(E_curve(u, 0.0)) for u in us])
    Eh_vals = np.array([float(E_curve(u, h_test)) for u in us])
    B_vals = np.array([float(B_curve(u)) for u in us])
    Y3_pos = np.array([float(Y3_curve(u, +math.pi / 6.0)) for u in us])
    Y3_neg = np.array([float(Y3_curve(u, -math.pi / 6.0)) for u in us])
    E_neg = np.array([float(H_0.energy(make_state(u, -math.pi / 6.0))) for u in us])

    E_exact = -math.sqrt(3.0) / 2.0 - 3.0 / 16.0 - 0.5 * np.cos(2.0 * us) - 0.5 * np.sin(2.0 * us)
    Eh_exact = (
        -math.sqrt(3.0) / 2.0
        - 3.0 / 16.0
        - (0.5 + h_test / 8.0) * np.cos(2.0 * us)
        - 0.5 * np.sin(2.0 * us)
    )
    B_exact = 0.125 * np.cos(2.0 * us)
    Y3_exact = (math.sqrt(3.0) / 4.0) * np.cos(2.0 * us)

    np.testing.assert_allclose(E_vals, E_exact, atol=1e-13)
    np.testing.assert_allclose(Eh_vals, Eh_exact, atol=1e-13)
    np.testing.assert_allclose(B_vals, B_exact, atol=1e-13)
    np.testing.assert_allclose(Y3_pos, Y3_exact, atol=1e-13)
    # Opposite phase -π/6 preserves ⟨H_0⟩ identically while flipping ⟨Y_3⟩ sign!
    np.testing.assert_allclose(E_neg, E_vals, atol=1e-13)
    np.testing.assert_allclose(Y3_neg, -Y3_pos, atol=1e-13)

    # 2. Verify minimum u_* = π/8, curvature 2√2, and BOTH branch-derivative experiments
    #    using ONE unified `branch_derivative` procedure:
    u_star = jnp.asarray(math.pi / 8.0)
    grad_E = jax.grad(E_curve, argnums=0)
    hess_E = jax.grad(grad_E, argnums=0)
    grad_at_star = float(grad_E(u_star, 0.0))
    curv_at_star = float(hess_E(u_star, 0.0))
    np.testing.assert_allclose(grad_at_star, 0.0, atol=1e-14)
    np.testing.assert_allclose(curv_at_star, 2.0 * math.sqrt(2.0), rtol=1e-13)

    # Experiment A: couple field h (Φ = ⟨H_0⟩ - h ⟨B⟩), solve R(u, h) = ∂_u Φ = 0:
    du_h, da_h, rel_h, ok_h = branch_derivative(
        lambda u, h: grad_E(u, h),
        u_star,
        jnp.asarray(0.0),
        jnp.asarray(1.0),
        readouts={"u": lambda u, h: u, "B": lambda u, h: B_curve(u)},
        method="dense",
    )
    assert bool(ok_h) and float(rel_h) < 1e-13
    # Also cross-check GMRES backend on the exact same call:
    du_h_g, da_h_g, _, ok_h_g = branch_derivative(
        lambda u, h: grad_E(u, h),
        u_star,
        jnp.asarray(0.0),
        jnp.asarray(1.0),
        readouts={"B": lambda u, h: B_curve(u)},
        method="gmres",
    )
    assert bool(ok_h_g)
    np.testing.assert_allclose(float(du_h), -1.0 / 16.0, rtol=1e-13)
    np.testing.assert_allclose(float(da_h["B"]), math.sqrt(2.0) / 128.0, rtol=1e-13)
    np.testing.assert_allclose(float(da_h_g["B"]), float(da_h["B"]), rtol=1e-12)

    # Experiment B: constrain ⟨B⟩(u) = b_0, solve R((u, h), b_0) = (∂_u(⟨H_0⟩ - h ⟨B⟩), ⟨B⟩ - b_0) = 0:
    b0_star = B_curve(u_star)  # √2 / 16

    def res_constrained(uh, b0):
        u_v, h_v = uh
        return jnp.array([grad_E(u_v, h_v), B_curve(u_v) - b0])

    duh_b, da_b, rel_b, ok_b = branch_derivative(
        res_constrained,
        jnp.array([u_star, 0.0]),
        b0_star,
        jnp.asarray(1.0),
        readouts={"u": lambda uh, b0: uh[0], "h": lambda uh, b0: uh[1]},
        method="dense",
    )
    assert bool(ok_b) and float(rel_b) < 1e-13
    np.testing.assert_allclose(float(da_b["h"]), 64.0 * math.sqrt(2.0), rtol=1e-13)
    np.testing.assert_allclose(float(da_b["u"]), -4.0 * math.sqrt(2.0), rtol=1e-13)
    np.testing.assert_allclose(float(da_b["h"]) * float(da_h["B"]), 1.0, rtol=1e-13)

    # 3. Generic complex pairs with spectator Z_1 Z_3 phase + outer rotations vs 16-dim statevector:
    rng = np.random.default_rng(77)
    psi_gen = rng.normal(size=(2, 4)) + 1j * rng.normal(size=(2, 4))
    psi_gen /= np.linalg.norm(psi_gen, axis=-1, keepdims=True)
    # Random 4×4 outer unitaries per pair (product of 4 site SU(2)s so we can also drop spectator site 0!)
    u_sites = []
    for _ in range(4):
        Z_r = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))
        Q_r, R_r = np.linalg.qr(Z_r)
        ph = np.diag(R_r) / np.abs(np.diag(R_r))
        u_sites.append(Q_r * ph[None, :])
    U_out_gen = np.stack([np.kron(u_sites[0], u_sites[1]), np.kron(u_sites[2], u_sites[3])], axis=0)

    M_gen = np.zeros((4, 4), dtype=np.float64)
    M_gen[1, 2] = M_gen[2, 1] = 0.71  # active cross-pair Z_2 Z_3
    M_gen[0, 2] = M_gen[2, 0] = 0.53  # spectator Z_1 Z_3 phase!

    cart_gen = CartanPhase(
        jnp.asarray(M_gen), outer=LocalRotation(jnp.asarray(U_out_gen), group="cluster")
    )
    st_gen = NonGaussian(ClusterState(jnp.asarray(psi_gen), charges), cart_gen)

    # Explicit 16-dim statevector:
    Z4 = _z_eigs(4)
    V_gen_diag = np.exp(-0.5j * np.einsum("sp,pq,sq->s", Z4, M_gen, Z4))
    psi_16 = np.kron(U_out_gen[0], U_out_gen[1]) @ (V_gen_diag * np.kron(psi_gen[0], psi_gen[1]))

    H0_16 = _dense_spin_H(H_0)
    B_16 = _dense_spin_H(B_op)
    sp_op = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=np.complex128)  # |0⟩⟨1| = σ_+
    sm_op = sp_op.conj().T
    S2p_S3m_16 = _kron_all([I2, sp_op, sm_op, I2])

    E_gen = float(H_0.energy(st_gen))
    B_gen = float(B_op.energy(st_gen))
    amp_gen = complex(
        cart_gen.expect_cluster(
            jnp.asarray(psi_gen),
            charges,
            (0, 1),
            (jnp.asarray(np.kron(I2, sp_op)), jnp.asarray(np.kron(sm_op, I2))),
        )
    )
    E_gen_ed = float(np.vdot(psi_16, H0_16 @ psi_16).real)
    B_gen_ed = float(np.vdot(psi_16, B_16 @ psi_16).real)
    amp_gen_ed = complex(np.vdot(psi_16, S2p_S3m_16 @ psi_16))

    np.testing.assert_allclose(E_gen, E_gen_ed, atol=1e-13)
    np.testing.assert_allclose(B_gen, B_gen_ed, atol=1e-13)
    np.testing.assert_allclose(amp_gen, amp_gen_ed, atol=1e-13)

    # Directional derivative check against 16-dim statevector FD:
    dpsi0 = rng.normal(size=(4,)) + 1j * rng.normal(size=(4,))
    dpsi0 = dpsi0 - np.vdot(psi_gen[0], dpsi0) * psi_gen[0]  # tangent to unit sphere

    def B_of_eps(eps):
        p0 = jnp.asarray(psi_gen[0]) + eps * jnp.asarray(dpsi0)
        p0 = p0 / jnp.linalg.norm(p0)
        p_all = jnp.stack([p0, jnp.asarray(psi_gen[1])], axis=0)
        return B_op.energy(NonGaussian(ClusterState(p_all, charges), cart_gen))

    _, dB_ad = jax.jvp(B_of_eps, (jnp.asarray(0.0),), (jnp.asarray(1.0),))
    eps_fd = 1e-6

    def B_ed_eps(eps):
        p0 = psi_gen[0] + eps * dpsi0
        p0 /= np.linalg.norm(p0)
        v16 = np.kron(U_out_gen[0], U_out_gen[1]) @ (V_gen_diag * np.kron(p0, psi_gen[1]))
        return float(np.vdot(v16, B_16 @ v16).real)

    dB_fd_ed = (B_ed_eps(eps_fd) - B_ed_eps(-eps_fd)) / (2.0 * eps_fd)
    np.testing.assert_allclose(float(dB_ad), dB_fd_ed, rtol=1e-9, atol=1e-10)

    # Demonstrate omitting spectator Z_1 Z_3 phase breaks both ⟨B⟩ and ⟨σ_2^+ σ_3^-⟩!
    M_no_spec = M_gen.copy()
    M_no_spec[0, 2] = M_no_spec[2, 0] = 0.0
    cart_no_spec = CartanPhase(
        jnp.asarray(M_no_spec), outer=LocalRotation(jnp.asarray(U_out_gen), group="cluster")
    )
    B_no_spec = float(B_op.energy(NonGaussian(ClusterState(jnp.asarray(psi_gen), charges), cart_no_spec)))
    amp_no_spec = complex(
        cart_no_spec.expect_cluster(
            jnp.asarray(psi_gen),
            charges,
            (0, 1),
            (jnp.asarray(np.kron(I2, sp_op)), jnp.asarray(np.kron(sm_op, I2))),
        )
    )
    spec_err_B = abs(B_no_spec - B_gen_ed)
    spec_err_amp = abs(amp_no_spec - amp_gen_ed)
    assert spec_err_B > 1e-2 and spec_err_amp > 1e-2

    print(
        f"[Part 2 cluster] u_*=π/8 curv={curv_at_star:.8f} (2√2={2*math.sqrt(2):.8f}), "
        f"du_*/dh={float(du_h):.8f}, d⟨B⟩_*/dh={float(da_h['B']):.10f}, "
        f"dh/d⟨B⟩={float(da_b['h']):.8f}; "
        f"spectator test: ⟨B⟩={B_gen:.8f} (ED {B_gen_ed:.8f}, omit-spec err={spec_err_B:.4f})"
    )

    summary = {
        "section": "part2_cluster_exchange",
        "u_star": float(u_star),
        "curvature": curv_at_star,
        "curvature_exact": 2.0 * math.sqrt(2.0),
        "du_dh": float(du_h),
        "du_dh_exact": -1.0 / 16.0,
        "dB_dh": float(da_h["B"]),
        "dB_dh_exact": math.sqrt(2.0) / 128.0,
        "dh_dB": float(da_b["h"]),
        "dh_dB_exact": 64.0 * math.sqrt(2.0),
        "gen_E": E_gen,
        "gen_E_ed": E_gen_ed,
        "gen_B": B_gen,
        "gen_B_ed": B_gen_ed,
        "gen_B_omit_spectator": B_no_spec,
        "gen_B_omit_spectator_err": spec_err_B,
        "gen_amp_re": amp_gen.real,
        "gen_amp_im": amp_gen.imag,
        "gen_amp_omit_spectator_err": spec_err_amp,
        "gen_dB_ad": float(dB_ad),
        "gen_dB_ed_fd": dB_fd_ed,
    }
    return summary, us, E_vals, B_vals, Y3_pos, Y3_neg


def run_part3_cross_statistics():
    """Part 3: Single CartanPhase conjugation rule across spin, fermion, and boson statistics."""
    # Coupling: U = exp(-i φ |0⟩⟨0| ⊗ N) = exp(-i/2 Q^T M Q) with Q = (|0⟩⟨0|, N), M = [[0, φ], [φ, 0]].
    # For L = σ_+ = |0⟩⟨1|, charge change is η = (+1, 0), giving θ = M η = (0, φ) and phase = 1!
    eta_sp = jnp.array([1.0, 0.0], dtype=jnp.float64)

    # Probe spin reference: |+⟩ = (|0⟩ + |1⟩)/√2 = u_plus |1⟩ (with |1⟩ = |S=-1/2⟩ = [0, 1]ᵀ)
    u_plus = jnp.array([[1.0, 1.0], [-1.0, 1.0]], dtype=jnp.complex128) / math.sqrt(2.0)
    op_sp = jnp.array([[0.0, 1.0], [0.0, 0.0]], dtype=jnp.complex128)  # σ_+ = |0⟩⟨1|

    def eval_probe_spin(theta_0):
        # ⟨+| e^{i θ_0 |0⟩⟨0|} σ_+ |+⟩ (here θ_0 = 0, included for completeness via su2 kernel)
        # Note |0⟩⟨0| = S_z + 1/2 => e^{i θ |0⟩⟨0|} = e^{i θ/2} e^{i θ S_z}
        th = theta_0[0]
        return jnp.exp(0.5j * th) * su2.su2_single_site_twisted(
            u_plus, th, S=0.5, ops=(op_sp,)
        )

    # Bath (i): second spin in |+⟩, N = |0⟩⟨0| = (I + Z)/2 = S_z + 1/2
    op_P0 = jnp.array([[1.0, 0.0], [0.0, 0.0]], dtype=jnp.complex128)

    def eval_bath_spin(theta_1, insert_N: bool):
        th = theta_1[0]
        pref = jnp.exp(0.5j * th)
        if not insert_N:
            return pref * su2.su2_single_site_twisted(u_plus, th, S=0.5, ops=())
        # Note: su2_single_site_twisted applies 0.5 * op for S=1/2!
        # Let's check su2.py:L186: d1 = 0.5 * (g @ P_rot)[1,1] because Pauli ops have factor 1/2 for S_a = σ_a/2!
        # Passing 2 * op_P0 gives exact ⟨e^{i θ S_z} P_0⟩!
        return pref * su2.su2_single_site_twisted(u_plus, th, S=0.5, ops=(2.0 * op_P0,))

    # Bath (ii): single fermion equally shared between 2 sites (bonding orbital (c_0† + c_1†)/√2 |0⟩), N = n_0
    rho_f = 0.5 * jnp.ones((2, 2), dtype=jnp.float64)
    Gamma_f = fermions.normal_covariance(rho_f)
    Gamma_m = fermions.majorana_covariance(Gamma_f)
    row_c0d = fermion_twist.majorana_row_c(2, 0, dagger=True)
    row_c0 = fermion_twist.majorana_row_c(2, 0, dagger=False)
    rows_n0 = jnp.stack([row_c0d, row_c0], axis=0)

    def eval_bath_fermion(theta_1, insert_N: bool):
        alpha = jnp.array([theta_1[0], 0.0], dtype=jnp.float64)
        if not insert_N:
            return fermion_twist.fermion_twisted_expect(Gamma_m, alpha, None, is_majorana=True)
        return fermion_twist.fermion_twisted_expect(Gamma_m, alpha, rows_n0, is_majorana=True)

    # Bath (iii): coherent oscillator of mean population n̄ = 1.5, N = b† b
    n_bar = 1.5
    Delta_R_b = jnp.array([2.0 * math.sqrt(n_bar), 0.0], dtype=jnp.float64)
    Gamma_b = jnp.eye(2, dtype=jnp.float64)
    rows_nb = jnp.stack(
        [boson_twist.boson_row_b(1, 0, dagger=True), boson_twist.boson_row_b(1, 0, dagger=False)],
        axis=0,
    )

    def eval_bath_boson(theta_1, insert_N: bool):
        beta = jnp.atleast_1d(theta_1[0])
        if not insert_N:
            return boson_twist.boson_twisted_expect(Delta_R_b, Gamma_b, beta, None)
        return boson_twist.boson_twisted_expect(Delta_R_b, Gamma_b, beta, rows_nb)

    # Wait: check eval_probe_spin factor of 2 in su2_single_site_twisted!
    # In su2.py:L186, for S=1/2 (n2s=1), d1 = 0.5 * (g @ P_rot)[1, 1], so ops=(2 * op_sp,) gives exact ⟨σ_+⟩!
    def eval_probe_spin_exact(theta_0):
        th = theta_0[0]
        return jnp.exp(0.5j * th) * su2.su2_single_site_twisted(
            u_plus, th, S=0.5, ops=(2.0 * op_sp,)
        )

    baths = {
        "spin": eval_bath_spin,
        "fermion": eval_bath_fermion,
        "boson": eval_bath_boson,
    }

    def measure_one(bath_fn, phi, insert_N: bool):
        M = jnp.array([[0.0, phi], [phi, 0.0]], dtype=jnp.float64)
        cart = CartanPhase(M)
        return cart.expect_product(
            eta_sp,
            (1, 1),
            (eval_probe_spin_exact, lambda th: bath_fn(th, insert_N)),
        )

    phis = np.linspace(0.0, 2.0 * math.pi, 129)  # includes exact φ = π at index 64!
    assert abs(phis[64] - math.pi) < 1e-15

    curves = {}
    summary_rows = []
    for name, bfn in baths.items():
        fn_sp = jax.jit(lambda p, _b=bfn: measure_one(_b, p, False))
        fn_spN = jax.jit(lambda p, _b=bfn: measure_one(_b, p, True))
        # Independent derivative check: ⟨σ_+ N⟩ = (1/i) d/dφ ⟨σ_+⟩!
        def fn_jvp(p, _b=bfn):
            _, d_re = jax.jvp(lambda x: measure_one(_b, x, False).real, (p,), (jnp.asarray(1.0),))
            _, d_im = jax.jvp(lambda x: measure_one(_b, x, False).imag, (p,), (jnp.asarray(1.0),))
            return (d_re + 1j * d_im) / 1j

        fn_jvp_jit = jax.jit(fn_jvp)

        sp_vals = np.array([complex(fn_sp(jnp.asarray(p))) for p in phis])
        spN_vals = np.array([complex(fn_spN(jnp.asarray(p))) for p in phis])
        jvp_vals = np.array([complex(fn_jvp_jit(jnp.asarray(p))) for p in phis])

        if name in ("spin", "fermion"):
            G_ex = 0.5 * (1.0 + np.exp(1j * phis))
            sp_ex = 0.5 * G_ex
            spN_ex = 0.25 * np.exp(1j * phis)
        else:
            G_ex = np.exp(n_bar * (np.exp(1j * phis) - 1.0))
            sp_ex = 0.5 * G_ex
            spN_ex = 0.5 * n_bar * np.exp(1j * phis) * G_ex

        np.testing.assert_allclose(sp_vals, sp_ex, atol=1e-13)
        np.testing.assert_allclose(spN_vals, spN_ex, atol=1e-13)
        np.testing.assert_allclose(jvp_vals, spN_vals, atol=1e-13)

        # Singular point φ = π check:
        sp_pi = sp_vals[64]
        spN_pi = spN_vals[64]
        jvp_pi = jvp_vals[64]
        if name in ("spin", "fermion"):
            np.testing.assert_allclose(sp_pi, 0.0, atol=1e-14)
            np.testing.assert_allclose(spN_pi, -0.25, atol=1e-14)
            np.testing.assert_allclose(jvp_pi, -0.25, atol=1e-14)
        else:
            np.testing.assert_allclose(sp_pi, 0.5 * math.exp(-2.0 * n_bar), atol=1e-14)
            np.testing.assert_allclose(spN_pi, -0.5 * n_bar * math.exp(-2.0 * n_bar), atol=1e-14)

        curves[name] = (sp_vals, spN_vals, sp_ex, spN_ex)
        summary_rows.append(
            {
                "section": "part3_cross_statistics",
                "bath_statistics": name,
                "max_err_sp": float(np.max(np.abs(sp_vals - sp_ex))),
                "max_err_spN": float(np.max(np.abs(spN_vals - spN_ex))),
                "max_err_jvp": float(np.max(np.abs(jvp_vals - spN_vals))),
                "sp_at_pi_re": float(sp_pi.real),
                "sp_at_pi_im": float(sp_pi.imag),
                "spN_at_pi_re": float(spN_pi.real),
                "spN_at_pi_im": float(spN_pi.imag),
            }
        )
        print(
            f"[Part 3 {name:7s}] φ=π: ⟨σ_+⟩={sp_pi.real:+.3e}, ⟨σ_+ N⟩={spN_pi.real:+.10f} "
            f"(JVP={jvp_pi.real:+.10f}), max_err={np.max(np.abs(spN_vals - spN_ex)):.2e}"
        )

    return summary_rows, phis, curves


@plotting.style()
def make_figure(mat_rows, cl_summary, us, E_vals, B_vals, Y3_pos, Y3_neg, phis, curves):
    """Build clean three-panel publication figure `study_b_spins.pdf`."""
    fig = Figure(figsize=(10.2, 3.25))
    ax1, ax2, ax3 = fig.subplots(1, 3)

    # Panel (a): 2×2 spin composition matrix (Product vs Cartan vs Exact ED)
    x = np.arange(len(mat_rows))
    w = 0.25
    e_prod = [r["E_product"] for r in mat_rows]
    e_cart = [r["E_cartan"] for r in mat_rows]
    e_ed = [r["E_exact_ED"] for r in mat_rows]
    ax1.bar(x - w, e_prod, width=w, color=plotting.GRAY, alpha=0.85, label="Product")
    ax1.bar(x, e_cart, width=w, color=plotting.BLUE, alpha=0.9, label="CartanPhase")
    ax1.bar(x + w, e_ed, width=w, color=plotting.RUST, alpha=0.85, label="Exact ED")
    for i, r in enumerate(mat_rows):
        ax1.text(
            i,
            r["E_cartan"] - 0.55,
            f"{100*r['corr_recovered_frac']:.0f}% corr.",
            ha="center",
            va="top",
            fontsize=7.3,
            color=plotting.INK,
        )
    ax1.set_title(r"(a) $2\times2$ composition ($N=8$)")
    ax1.set_xticks(x, ["Local TFIM\n" + r"($J=g=1$)", "Disordered QSK\n" + r"($g=0.8$)"])
    ax1.set_ylabel("Ground-state energy $E$")
    ax1.set_ylim(min(e_ed) * 1.16, 0.0)
    ax1.legend(loc="lower right", fontsize=7.3)

    # Panel (b): External pair-product ClusterState + cross-pair exchange curves
    u_pi = us / math.pi
    ax2.axhline(0.0, color=plotting.GRAY, lw=0.45)
    ax2.plot(u_pi, E_vals, color=plotting.INK, lw=1.4, label=r"$\langle H_0\rangle(u)$")
    ax2.plot(u_pi, B_vals, color=plotting.BLUE, lw=1.35, label=r"$\langle B\rangle=\frac{1}{8}\cos 2u$")
    ax2.plot(u_pi, Y3_pos, color=plotting.RUST, lw=1.25, label=r"$\langle Y_3\rangle$ ($+\pi/6$)")
    ax2.plot(u_pi, Y3_neg, color=plotting.RUST, lw=0.95, ls="--", label=r"$\langle Y_3\rangle$ ($-\pi/6$)")
    ax2.axvline(1.0 / 8.0, color=plotting.GRAY, lw=0.7, ls=":")
    u_st = 1.0 / 8.0
    e_st = float(np.interp(u_st, u_pi, E_vals))
    ax2.plot(u_st, e_st, "o", color=plotting.BLUE, markersize=4.5, zorder=5)
    ax2.annotate(
        r"$u_*=\pi/8$",
        (u_st, e_st),
        xytext=(8, -4),
        textcoords="offset points",
        fontsize=7.5,
        color=plotting.INK,
    )
    ax2.set_title(r"(b) Pair-cluster + cross-pair exchange")
    ax2.set_xlabel(r"Pair angle $u/\pi$")
    ax2.set_ylabel("Expectation value")
    ax2.set_xlim(0.0, 1.0)
    ax2.legend(loc="lower right", fontsize=7.0, ncol=1)

    # Panel (c): Cross-statistics single conjugation rule across φ ∈ [0, 2π]
    p_pi = phis / math.pi
    ax3.axhline(0.0, color=plotting.GRAY, lw=0.45)
    ax3.axvline(1.0, color=plotting.GRAY, lw=0.65, ls=":")
    sp_s, spN_s, _, _ = curves["spin"]
    sp_f, spN_f, _, _ = curves["fermion"]
    sp_b, spN_b, _, _ = curves["boson"]

    ax3.plot(p_pi, sp_s.real, color=plotting.BLUE, lw=1.4, label=r"Spin / Fermion $\mathrm{Re}\langle\sigma_+\rangle$")
    ax3.plot(p_pi[::8], sp_f.real[::8], "o", color=plotting.BLUE, markersize=2.8, fillstyle="none")
    ax3.plot(p_pi, spN_s.real, color=plotting.RUST, lw=1.4, label=r"Spin / Fermion $\mathrm{Re}\langle\sigma_+ N\rangle$")
    ax3.plot(p_pi[::8], spN_f.real[::8], "s", color=plotting.RUST, markersize=2.8, fillstyle="none")
    ax3.plot(p_pi, sp_b.real, color=plotting.INK, lw=1.2, ls="-.", label=r"Boson ($\bar n=1.5$) $\mathrm{Re}\langle\sigma_+\rangle$")
    ax3.plot(p_pi, spN_b.real, color=plotting.GRAY, lw=1.2, ls="--", label=r"Boson $\mathrm{Re}\langle\sigma_+ N\rangle$")
    ax3.plot(1.0, -0.25, "D", color=plotting.RUST, markersize=4.5, zorder=6)
    ax3.annotate(
        r"$\varphi=\pi:\ -1/4$",
        (1.0, -0.25),
        xytext=(6, -12),
        textcoords="offset points",
        fontsize=7.3,
        color=plotting.RUST,
    )
    ax3.set_title(r"(c) Cross-statistics $e^{-i\varphi|0\rangle\langle 0|\otimes N}$")
    ax3.set_xlabel(r"Phase $\varphi/\pi$")
    ax3.set_ylabel("Real amplitude")
    ax3.set_xlim(0.0, 2.0)
    ax3.set_ylim(-0.42, 0.85)
    ax3.legend(loc="upper center", fontsize=6.6)

    plotting.savepdf(fig, HERE / "study_b_spins.pdf")


def main():
    mat_rows = run_part1_composition_matrix()
    cl_summary, us, E_vals, B_vals, Y3_pos, Y3_neg = run_part2_cluster_exchange()
    stat_rows, phis, curves = run_part3_cross_statistics()
    all_rows = mat_rows + [cl_summary] + stat_rows
    pd.DataFrame(all_rows).to_csv(HERE / "study_b_spins.csv", index=False, lineterminator="\n")
    make_figure(mat_rows, cl_summary, us, E_vals, B_vals, Y3_pos, Y3_neg, phis, curves)
    print("Saved study_b_spins.csv and study_b_spins.pdf successfully.")


if __name__ == "__main__":
    with jax.enable_x64():
        main()
