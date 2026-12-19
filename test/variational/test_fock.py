"""Golden verification suite for the unified Layer-3 exact Fock / ED package `gaussianx.fock`."""

from __future__ import annotations

import itertools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import gaussianx as ng
from gaussianx import fock
from gaussianx.gaussian import bosons, fermions, overlap, transition
from gaussianx.lattice import PeriodicLattice
from gaussianx.operator import (
    BoseHubbard,
    BosePolaronRecoil,
    DensityPhonon,
    Harmonic,
    Hubbard,
    InFrame,
    OperatorSum,
    OperatorWord,
    QuadraticFermion,
    Schwinger1D,
    SpinHamiltonian,
    bose_fermi_density_word,
    boson_density_density_word,
    boson_linear_word,
    boson_quadratic_word,
    contraction,
    factor_word,
    fermion_density_density_word,
    fermion_quadratic_word,
    fermion_spin_exchange_word,
    local_spin_word,
    product_word,
)
from gaussianx.transformations import (
    AndersonParity,
    BosonParityDecoupling,
    CartanPhase,
    ComposedTransformation,
    ConditionalWeyl,
    LangFirsov,
    LocalRotation,
    NumberTwist,
    ParityFilter,
    SpinParityDecoupling,
    TwoSpinParityDecoupling,
    WeylLangFirsov,
)
from gaussianx.vqs import (
    BlochBosonGaussian,
    BosonGaussian,
    BosonKet,
    ClusterState,
    Coherent,
    EffectiveHubbardHamiltonian,
    ExactKet,
    FermionGaussian,
    GaussianMixture,
    GaussianSum,
    HFBKet,
    NonGaussian,
    ProductGaussian,
    ProductState,
    SlaterKet,
    SpinCoherent,
    SpinSectorSpace,
    SpinSlater,
    SUnCoherent,
    ThermalSpinCoherent,
    TransformedState,
    project_parity,
    project_translation,
    project_u1_number,
)


def _random_unitary(rng: np.random.Generator, n: int) -> np.ndarray:
    z = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    q, r = np.linalg.qr(z)
    ph = np.diag(r) / np.abs(np.diag(r))
    return q * ph[None, :]


def _random_so(rng: np.random.Generator, n: int) -> np.ndarray:
    a = rng.normal(size=(n, n))
    q, _ = np.linalg.qr(a)
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1.0
    return q


def _random_pure_boson_cov(rng: np.random.Generator, n: int, scale: float = 0.25) -> np.ndarray:
    a = rng.normal(scale=scale, size=(n, n))
    b = rng.normal(scale=scale, size=(n, n))
    x = np.eye(n) + 0.5 * (a + a.T)
    w, v = np.linalg.eigh(x)
    x = (v * np.clip(w, 0.4, 2.5)[None, :]) @ v.T
    k = 0.5 * (b + b.T)
    y = x @ k
    z = np.linalg.inv(x) + k @ y
    G = np.block([[x, y], [y.T, z]])
    return 0.5 * (G + G.T)


# ---------------------------------------------------------------------------
# 1. Spaces & canonical NOTATION.md algebra
# ---------------------------------------------------------------------------


def test_spaces_canonical_conventions_and_algebra():
    """Verify CAR, CCR, spin algebra, bit orders, SpinSectorSpace wrapping, and BosonFock total cutoff."""
    with jax.enable_x64():
        # FermionFock full MSB & LSB CAR + Majorana + spin ops
        sp_f = fock.FermionFock(4, spinful=True)
        assert isinstance(sp_f, fock.FockSpace)
        assert sp_f.dim == 16 and sp_f.local_dims == (2, 2, 2, 2)
        for bit_order in ("msb", "lsb"):
            c, cd = sp_f.fermion_ops(bit_order=bit_order)
            I16 = jnp.eye(16, dtype=jnp.complex128)
            for i in range(4):
                for j in range(4):
                    np.testing.assert_allclose(c[i] @ cd[j] + cd[j] @ c[i], (1.0 if i == j else 0.0) * I16, atol=1e-14)
                    np.testing.assert_allclose(c[i] @ c[j] + c[j] @ c[i], 0.0, atol=1e-14)
            a1, a2 = sp_f.majorana_ops(bit_order=bit_order)
            A = a1 + a2
            for p in range(8):
                for q in range(8):
                    np.testing.assert_allclose(A[p] @ A[q] + A[q] @ A[p], (2.0 if p == q else 0.0) * I16, atol=1e-14)

        # MSB canonical ordering: c_0† |0> = |1, 0, 0, 0> = e_8, c_0† c_1† |0> = +|1, 1, 0, 0> = e_12
        c, cd = sp_f.fermion_ops()
        vac = sp_f.vacuum()
        np.testing.assert_allclose(cd[0] @ vac, jnp.zeros(16).at[8].set(1.0), atol=1e-14)
        np.testing.assert_allclose(cd[0] @ (cd[1] @ vac), jnp.zeros(16).at[12].set(1.0), atol=1e-14)
        np.testing.assert_allclose(cd[1] @ (cd[0] @ vac), jnp.zeros(16).at[12].set(-1.0), atol=1e-14)

        # Spin ops [S_i^x, S_i^y] = i S_i^z on both full and fixed-K
        for sp_cur in (sp_f, fock.FermionFock(4, 2, spinful=True)):
            sx, sy, sz = sp_cur.spin_ops()
            for i in range(2):
                np.testing.assert_allclose(sx[i] @ sy[i] - sy[i] @ sx[i], 1j * sz[i], atol=1e-14)

        # SpinSectorSpace wrapping roundtrip
        ss = SpinSectorSpace.create(3, 1, 2)
        sp_wrap = fock.FermionFock.from_spin_sector(ss)
        assert sp_wrap.dim == ss.dim == 9
        assert sp_wrap.as_spin_sector() is ss
        sp_direct = fock.FermionFock(6, (1, 2))
        assert sp_direct.dim == 9 and sp_direct.spinful and sp_direct.local_dims == (3, 3)

        # BosonFock per-mode & total_cutoff=True
        sp_b = fock.BosonFock(2, 6)
        b, bd = sp_b.boson_ops()
        x, p = sp_b.quadrature_ops()
        vac_b = sp_b.vacuum()
        # Check [x_j, p_k] = 2i delta_{jk} on low-occupation states
        low = bd[0] @ (bd[1] @ vac_b)
        for j in range(2):
            for k in range(2):
                comm = (x[j] @ p[k] - p[k] @ x[j]) @ low
                np.testing.assert_allclose(comm, (2j if j == k else 0.0) * low, atol=1e-13)

        sp_tot = fock.BosonFock(3, 2, total_cutoff=True)
        assert sp_tot.dim == 10
        assert sp_tot.basis_tuples == (
            (),
            (0,),
            (1,),
            (2,),
            (0, 0),
            (0, 1),
            (0, 2),
            (1, 1),
            (1, 2),
            (2, 2),
        )

        # SpinFock S=1/2, S=1, S=3/2
        for S in (0.5, 1.0, 1.5):
            sp_s = fock.SpinFock(2, spin=S)
            sx, sy, sz = sp_s.spin_ops(pauli=False)
            for i in range(2):
                np.testing.assert_allclose(sx[i] @ sy[i] - sy[i] @ sx[i], 1j * sz[i], atol=1e-13)
                s2 = sx[i] @ sx[i] + sy[i] @ sy[i] + sz[i] @ sz[i]
                np.testing.assert_allclose(s2, S * (S + 1.0) * jnp.eye(sp_s.dim), atol=1e-13)


# ---------------------------------------------------------------------------
# 2. Operator compilation: dense vs matvec + every OperatorWord.kind & Hamiltonian
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_compile_all_fermion_words_and_hamiltonians():
    """Verify every fermionic OperatorWord.kind and Hamiltonian in dense vs matvec and vs analytic expectation."""
    with jax.enable_x64():
        rng = np.random.default_rng(101)
        N_s = 2
        N = 2 * N_s  # 4 spin-orbitals
        sp_full = fock.FermionFock(N, spinful=True)
        sp_k2 = fock.FermionFock(N, 2, spinful=True)
        ss = SpinSectorSpace.create(N_s, 1, 1)

        # Random Hermitian matrices
        A = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
        M_full = 0.5 * (A + A.conj().T)
        B = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
        Delta = 0.5 * (B - B.T)
        H_bdg = jnp.asarray(np.block([[M_full, Delta], [Delta.conj().T, -M_full.T]]))
        V_raw = rng.normal(size=(N, N))
        V_dd = jnp.asarray(0.5 * (V_raw + V_raw.T))
        offset = jnp.asarray(rng.normal(size=(N,)))
        t_site = jnp.asarray(np.array([[-0.2, -1.1 + 0.2j], [-1.1 - 0.2j, 0.3]]))
        J_ex = jnp.asarray(np.array([[0.4, 0.9], [0.9, -0.2]]))
        tw = jnp.asarray(rng.uniform(-1.0, 1.0, size=(N,)))
        tw_mat = jnp.asarray(rng.uniform(-1.0, 1.0, size=(N, N, N)))

        # Random paired thermal FermionGaussian for exact analytic verification
        fg_state = FermionGaussian.thermal(0.8 * H_bdg)
        rho_fg = fock.density_matrix(fg_state, sp_full)

        words_full = [
            OperatorWord("constant", "fermion", jnp.asarray(1.25)),
            fermion_quadratic_word(jnp.asarray(M_full), kind="fermion_hopping"),
            fermion_quadratic_word(jnp.asarray(M_full), kind="fermion_hopping", twist=tw),
            OperatorWord("fermion_quadratic", "fermion", jnp.asarray(M_full)),
            OperatorWord("fermion_hopping_twisted_matrix", "fermion", jnp.asarray(M_full), twist=tw_mat),
            fermion_quadratic_word(jnp.asarray(Delta), kind="fermion_pairing"),
            fermion_quadratic_word(jnp.asarray(Delta), kind="fermion_pairing", twist=tw),
            fermion_quadratic_word(H_bdg, kind="fermion_nambu"),
            OperatorWord("fermion_bdg", "fermion", H_bdg, twist=tw),
            fermion_density_density_word(V_dd, offset=offset),
            fermion_spin_exchange_word(J_ex),
        ]
        for w in words_full:
            op_d = fock.compile_operator(w, sp_full, mode="dense")
            op_m = fock.compile_operator(w, sp_full, mode="matvec")
            assert op_m._dense is None
            np.testing.assert_allclose(op_m.to_dense(), op_d.to_dense(), atol=1e-13)
            # Compare against FermionGaussian.contract_terms (handle aliases)
            if w.kind not in ("constant", "fermion_quadratic", "fermion_bdg"):
                np.testing.assert_allclose(
                    fock.expect(op_d, rho_fg), fg_state.contract_terms(w), atol=1e-11
                )

        # fermion_2body_general across full, fixed-K, and SpinSectorSpace
        V4_np = np.zeros((N, N, N, N), dtype=np.complex128)
        # Populate spin-conserving entries so we can compare across all three spaces!
        for i in range(N):
            for j in range(N):
                for k in range(N):
                    for l_i in range(N):
                        if ((i < N_s) + (j < N_s)) == ((k < N_s) + (l_i < N_s)):
                            V4_np[i, j, k, l_i] = rng.normal() + 0.3j * rng.normal()
        V4 = jnp.asarray(0.5 * (V4_np + V4_np.transpose(2, 3, 0, 1).conj()))
        w_2b = OperatorWord("fermion_2body_general", "fermion", V4)
        U_dn = jnp.asarray(_random_unitary(rng, N_s)[:, :1])
        U_up = jnp.asarray(_random_unitary(rng, N_s)[:, :1])
        ss_state = SpinSlater(U_dn, U_up)
        sl_state = SlaterKet(
            jnp.block([[U_dn, jnp.zeros((N_s, 1))], [jnp.zeros((N_s, 1)), U_up]])
        )
        e_ref_2b = sl_state.expect(w_2b)
        for sp_cur, st_cur in ((sp_full, sl_state), (sp_k2, sl_state), (ss, ss_state)):
            op_d = fock.compile_operator(w_2b, sp_cur, mode="dense")
            op_m = fock.compile_operator(w_2b, sp_cur, mode="matvec")
            np.testing.assert_allclose(op_m.to_dense(), op_d.to_dense(), atol=1e-13)
            psi = fock.state_vector(st_cur, sp_cur)
            np.testing.assert_allclose(fock.expect(op_d, psi), e_ref_2b, atol=1e-12)

        # fermion_spin_exchange across full, fixed-K, and SpinSectorSpace
        w_ex = fermion_spin_exchange_word(J_ex)
        e_ref_ex = ss_state.expect(w_ex)
        for sp_cur in (sp_full, sp_k2, ss):
            op_d = fock.compile_operator(w_ex, sp_cur, mode="dense")
            op_m = fock.compile_operator(w_ex, sp_cur, mode="matvec")
            np.testing.assert_allclose(op_m.to_dense(), op_d.to_dense(), atol=1e-13)
            psi = fock.state_vector(ss_state, sp_cur)
            np.testing.assert_allclose(fock.expect(op_d, psi), e_ref_ex, atol=1e-12)

        # Hubbard, QuadraticFermion, Schwinger1D, EffectiveHubbardHamiltonian (with peierls_omega!)
        H_hub = Hubbard(t_site, jnp.array([1.7, 0.9]))
        e_hub = ss_state.expect(H_hub)
        for sp_cur in (sp_full, sp_k2, ss):
            op_h = fock.compile_operator(H_hub, sp_cur, mode="matvec")
            np.testing.assert_allclose(
                fock.expect(op_h, fock.state_vector(ss_state, sp_cur)), e_hub, atol=1e-12
            )

        H_qf = QuadraticFermion(H_bdg, constant=-0.3)
        np.testing.assert_allclose(
            fock.expect(fock.compile_operator(H_qf, sp_full), rho_fg),
            H_qf.energy(fg_state),
            atol=1e-11,
        )

        H_sw = Schwinger1D(N=4, eps=jnp.asarray(1.0), mass=jnp.asarray(0.4), g=jnp.asarray(0.8), E0=jnp.asarray(0.25))
        np.testing.assert_allclose(
            fock.expect(fock.compile_operator(H_sw, sp_full), rho_fg),
            H_sw.energy(fg_state),
            atol=1e-11,
        )

        # EffectiveHubbardHamiltonian with nonzero skew peierls_omega across SpinSectorSpace, fixed-K, full
        om = jnp.array([[0.0, 0.37], [-0.37, 0.0]])
        H_eff = EffectiveHubbardHamiltonian(
            t_mat=t_site,
            U=jnp.array([1.5, 0.8]),
            h_n=jnp.array([0.2, -0.35]),
            V_nn=jnp.array([[0.1, 0.45], [0.45, -0.2]]),
            const_shift=jnp.asarray(0.6),
            peierls_omega=om,
        )
        psi_ss = fock.state_vector(ss_state, ss)
        e_eff_ss = fock.expect(fock.compile_operator(H_eff, ss, mode="matvec"), psi_ss)
        for sp_cur in (sp_full, sp_k2, ss):
            op_d = fock.compile_operator(H_eff, sp_cur, mode="dense")
            op_m = fock.compile_operator(H_eff, sp_cur, mode="matvec")
            np.testing.assert_allclose(op_m.to_dense(), op_d.to_dense(), atol=1e-13)
            np.testing.assert_allclose(
                fock.expect(op_m, fock.state_vector(ss_state, sp_cur)), e_eff_ss, atol=1e-12
            )


@pytest.mark.slow
def test_compile_all_boson_spin_product_words_and_hamiltonians():
    """Verify every bosonic, spin, SU(d), cluster, and cross-sector OperatorWord and Hamiltonian."""
    with jax.enable_x64():
        rng = np.random.default_rng(202)
        M = 2
        sp_b = fock.BosonFock(M, 12)

        Delta_R = jnp.asarray([0.35, -0.25, 0.2, -0.15])
        Gamma_b = jnp.asarray(_random_pure_boson_cov(rng, M, scale=0.12))
        bg_pure = BosonGaussian(Delta_R, Gamma_b)
        psi_b = fock.state_vector(bg_pure, sp_b)

        A = rng.normal(size=(2 * M, 2 * M))
        h_q = jnp.asarray(0.5 * (A + A.T))
        f_lin = jnp.asarray(rng.normal(size=(2 * M,)))
        g_cr = jnp.asarray(rng.normal(size=(M,)) + 1j * rng.normal(size=(M,)))
        H_raw = rng.normal(size=(M, M))
        H_hop = jnp.asarray(0.5 * (H_raw + H_raw.T))
        W_raw = rng.normal(size=(M, M))
        W_q = jnp.asarray(0.5 * (W_raw + W_raw.T))
        tw = jnp.asarray([0.4, -0.3])
        tw_mat = jnp.asarray(rng.uniform(-0.5, 0.5, size=(M, M, M)))

        b_words = [
            boson_linear_word(f_lin, kind="boson_quadrature_linear"),
            boson_linear_word(f_lin, kind="boson_quadrature_linear", twist=tw),
            OperatorWord("boson_linear", "boson", f_lin),
            boson_linear_word(g_cr, kind="boson_creation"),
            boson_linear_word(g_cr, kind="boson_creation", twist=tw),
            boson_quadratic_word(h_q, kind="boson_quadrature"),
            boson_quadratic_word(h_q, kind="boson_quadrature", twist=tw),
            OperatorWord("boson_quadratic", "boson", h_q),
            boson_quadratic_word(H_hop, kind="boson_hopping"),
            boson_quadratic_word(H_hop, kind="boson_hopping", twist=tw),
            OperatorWord("boson_hopping_twisted_matrix", "boson", H_hop, twist=tw_mat),
            boson_density_density_word(W_q, normal_ordered=True),
            boson_density_density_word(W_q, normal_ordered=False),
            OperatorWord("boson_quartic_diag", "boson", jnp.array([0.8, 1.3])),
        ]
        for w in b_words:
            op_d = fock.compile_operator(w, sp_b, mode="dense")
            op_m = fock.compile_operator(w, sp_b, mode="matvec")
            np.testing.assert_allclose(op_m.to_dense(), op_d.to_dense(), atol=1e-12)
            if w.kind not in ("boson_linear", "boson_quadratic", "boson_quartic_diag"):
                np.testing.assert_allclose(
                    fock.expect(op_d, psi_b), bg_pure.contract_terms(w), atol=1e-7
                )

        # Harmonic, BoseHubbard, BosePolaronRecoil (per-mode AND total_cutoff=True)
        H_harm = Harmonic(h_q, f_lin, constant=0.75)
        np.testing.assert_allclose(
            fock.expect(fock.compile_operator(H_harm, sp_b), psi_b), H_harm.energy(bg_pure), atol=1e-7
        )
        H_bh = BoseHubbard(H_hop, jnp.array([0.9, 1.2]))
        np.testing.assert_allclose(
            fock.expect(fock.compile_operator(H_bh, sp_b), psi_b), H_bh.energy(bg_pure), atol=1e-7
        )
        H_bp = BosePolaronRecoil(jnp.array([1.2, 2.1]), H_hop, W_q)
        np.testing.assert_allclose(
            fock.expect(fock.compile_operator(H_bp, sp_b), psi_b), H_bp.energy(bg_pure), atol=1e-7
        )
        sp_b012 = fock.BosonFock(M, 2, total_cutoff=True)
        op_bp_d = fock.compile_operator(H_bp, sp_b012, mode="dense")
        op_bp_m = fock.compile_operator(H_bp, sp_b012, mode="matvec")
        np.testing.assert_allclose(op_bp_m.to_dense(), op_bp_d.to_dense(), atol=1e-13)

        # SpinHamiltonian (spin-1/2 pauli=True and spin-1 pauli=False) + local_product (with twist & repeated site)
        for S, pauli in ((0.5, True), (1.0, False)):
            sp_s = fock.SpinFock(3, spin=S)
            J_zz = jnp.array([[0.0, 1.1, -0.4], [1.1, 0.0, 0.7], [-0.4, 0.7, 0.0]])
            J_xy = jnp.array([[0.0, 0.5, 0.2], [0.5, 0.0, -0.3], [0.2, -0.3, 0.0]])
            h_s = jnp.array([[0.3, -0.2, 0.4], [0.1, 0.5, -0.2], [-0.4, 0.2, 0.3]])
            H_sp = SpinHamiltonian.xxz_exchange(J_xy, J_zz, h_s, pauli=pauli)
            op_d = fock.compile_operator(H_sp, sp_s, mode="dense")
            op_m = fock.compile_operator(H_sp, sp_s, mode="matvec")
            np.testing.assert_allclose(op_m.to_dense(), op_d.to_dense(), atol=1e-13)
            sc = SpinCoherent.from_angles(
                jnp.array([0.4, 1.2, 2.1]), jnp.array([0.2, -0.5, 0.8]), spin=S
            )
            psi_s = fock.state_vector(sc, sp_s)
            np.testing.assert_allclose(fock.expect(op_d, psi_s), H_sp.energy(sc), atol=1e-12)

        # local_product with repeated site and twist
        sp_s2 = fock.SpinFock(2, spin=0.5)
        ox, oy, oz = sp_s2.local_spin_ops(pauli=True)
        w_loc = local_spin_word(
            jnp.array([[0, 0, 1]]),
            jnp.stack([ox, oy, oz], axis=0)[None, ...],
            jnp.array([0.75]),
            twist=jnp.array([[0.4, -0.6]]),
        )
        sc2 = SpinCoherent.from_angles(jnp.array([0.5, 1.1]), jnp.array([0.3, -0.4]))
        op_loc_d = fock.compile_operator(w_loc, sp_s2, mode="dense")
        op_loc_m = fock.compile_operator(w_loc, sp_s2, mode="matvec")
        np.testing.assert_allclose(op_loc_m.to_dense(), op_loc_d.to_dense(), atol=1e-13)
        np.testing.assert_allclose(
            fock.expect(op_loc_d, fock.state_vector(sc2, sp_s2)), sc2.contract_terms(w_loc), atol=1e-12
        )

        # ProductSpace: DensityPhonon + factor_word + product_word + bose_fermi_density
        sp_bf = fock.ProductSpace((fock.BosonFock(2, 8), fock.FermionFock(2)))
        t_f = jnp.array([[0.1, -0.8], [-0.8, -0.2]])
        K_x = jnp.array([[1.4, 0.1], [0.1, 1.2]])
        K_p = jnp.array([[1.1, 0.0], [0.0, 1.3]])
        B_x = jnp.array([[0.3, -0.15], [0.2, 0.25]])
        V_f = jnp.array([[0.0, 0.5], [0.5, 0.0]])
        H_dp = DensityPhonon(t_f, K_x, K_p, B_x, V=V_f, constant=0.35)
        pg = ProductGaussian(
            BosonGaussian.coherent(jnp.array([0.2 + 0.1j, -0.15 + 0.05j])),
            FermionGaussian.fermi_sea(t_f, 1),
        )
        psi_bf = fock.state_vector(pg, sp_bf)
        op_dp_d = fock.compile_operator(H_dp, sp_bf, mode="dense")
        op_dp_m = fock.compile_operator(H_dp, sp_bf, mode="matvec")
        np.testing.assert_allclose(op_dp_m.to_dense(), op_dp_d.to_dense(), atol=1e-12)
        np.testing.assert_allclose(fock.expect(op_dp_d, psi_bf), H_dp.energy(pg), atol=1e-9)

        w_prod = product_word(
            (boson_linear_word(jnp.array([0.3, -0.2, 0.1, 0.4])), fermion_quadratic_word(t_f)),
            coeff=1.5,
        )
        op_pw_d = fock.compile_operator(w_prod, sp_bf, mode="dense")
        op_pw_m = fock.compile_operator(w_prod, sp_bf, mode="matvec")
        np.testing.assert_allclose(op_pw_m.to_dense(), op_pw_d.to_dense(), atol=1e-12)
        np.testing.assert_allclose(fock.expect(op_pw_d, psi_bf), pg.contract_terms(w_prod), atol=1e-9)


# ---------------------------------------------------------------------------
# 3. Every VariationalState lifting & exact overlap phase gauges
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_lift_boson_states_and_overlap_phase_gauge():
    """Verify Coherent, pure/thermal BosonGaussian, BosonKet overlap phase gauge, and BlochBosonGaussian."""
    with jax.enable_x64():
        rng = np.random.default_rng(303)
        sp_b = fock.BosonFock(2, 14)

        # Two general displaced, squeezed, chirped BosonKets with nontrivial phases
        d_a = jnp.asarray([0.4, -0.3, 0.25, -0.2])
        G_a = jnp.asarray(_random_pure_boson_cov(rng, 2, scale=0.18))
        d_b = jnp.asarray([-0.25, 0.35, -0.15, 0.3])
        G_b = jnp.asarray(_random_pure_boson_cov(rng, 2, scale=0.18))
        ket_a = BosonKet(BosonGaussian(d_a, G_a), phase=0.73)
        ket_b = BosonKet(BosonGaussian(d_b, G_b), phase=-1.12)

        psi_a = fock.state_vector(ket_a, sp_b)
        psi_b = fock.state_vector(ket_b, sp_b)
        np.testing.assert_allclose(jnp.vdot(psi_a, psi_a), 1.0, atol=1e-9)
        np.testing.assert_allclose(jnp.vdot(psi_a, psi_b), ket_a.overlap(ket_b), atol=1e-9)

        # Coherent state
        coh = Coherent(jnp.asarray([0.5, -0.4, -0.2, 0.3]))
        psi_c = fock.to_fock(coh, sp_b)
        np.testing.assert_allclose(jnp.vdot(psi_c, psi_a), overlap.amplitude(coh.Delta_R, coh.Gamma_b, d_a, G_a, 0.0, 0.73), atol=1e-9)

        # Thermal squeezed displaced BosonGaussian
        sp_th = fock.BosonFock(2, 12)
        A = rng.normal(scale=0.15, size=(4, 4))
        Omega_b = jnp.asarray(2.4 * np.eye(4) + 0.5 * (A + A.T))
        bg_th = BosonGaussian.thermal(Omega_b, Delta_R=jnp.asarray([0.2, -0.15, 0.1, -0.2]))
        rho_th = fock.to_fock(bg_th, sp_th)
        assert rho_th.shape == (sp_th.dim, sp_th.dim)
        np.testing.assert_allclose(jnp.trace(rho_th), 1.0, atol=1e-7)
        np.testing.assert_allclose(fock.vn_entropy(rho_th), bg_th.entropy(), atol=1e-6)
        np.testing.assert_allclose(
            fock.renyi2_entropy(rho_th), -bosons.log_purity(bg_th.Gamma_b), atol=1e-6
        )
        # Check exact 1st & 2nd moments against Delta_R, Gamma_b
        H_test = Harmonic(jnp.asarray(Omega_b), jnp.asarray([0.3, -0.2, 0.1, 0.25]))
        np.testing.assert_allclose(
            fock.expect(fock.compile_operator(H_test, sp_th), rho_th), H_test.energy(bg_th), atol=1e-6
        )

        # BlochBosonGaussian (1D pure & thermal)
        N_bl = 2
        sp_bl = fock.BosonFock(N_bl, 12)
        v_k = jnp.array([0.1, 0.15])
        u_k = jnp.sqrt(1.0 + v_k**2)
        bl_pure = BlochBosonGaussian(
            beta0=jnp.asarray(0.4),
            u_k=u_k,
            v_k=v_k,
            U_k=jnp.zeros(N_bl),
            V_k=jnp.zeros(N_bl),
            E_k=jnp.ones(N_bl),
            nu_k=jnp.ones(N_bl),
            A=jnp.sum(u_k * v_k),
            B=jnp.sum(v_k**2),
            shape=(N_bl,),
        )
        psi_bl = fock.to_fock(bl_pure, sp_bl)
        H_bl = BoseHubbard.ring_1d(N_bl, J=0.7, U=1.1, mu=0.2)
        np.testing.assert_allclose(
            fock.expect(fock.compile_operator(H_bl, sp_bl), psi_bl),
            H_bl.energy(bl_pure.to_real_space_1d()),
            atol=1e-7,
        )


@pytest.mark.slow
def test_lift_fermion_states_slater_hfb_singular_and_superpositions():
    """Verify FermionGaussian (pure/thermal), SlaterKet, SpinSlater, HFBKet (regular/near-singular/singular), GaussianSum, GaussianMixture, SymmetryProjectedState, ExactKet."""
    with jax.enable_x64():
        rng = np.random.default_rng(404)
        N = 4
        sp_f = fock.FermionFock(N)
        sp_k2 = fock.FermionFock(N, 2)

        # 1. Pure & thermal FermionGaussian (including mixed + partially-pure modes!)
        A = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
        H1 = 0.5 * (A + A.conj().T)
        B = rng.normal(size=(N, N)) + 1j * rng.normal(size=(N, N))
        D = 0.5 * (B - B.T)
        H_bdg = jnp.asarray(np.block([[H1, D], [D.conj().T, -H1.T]]))
        fg_pure = FermionGaussian.ground_state_bdg(H_bdg)
        fg_th = FermionGaussian.thermal(1.1 * H_bdg)
        psi_fg = fock.to_fock(fg_pure, sp_f)
        rho_fg = fock.to_fock(fg_th, sp_f)
        assert psi_fg.ndim == 1 and rho_fg.ndim == 2
        np.testing.assert_allclose(fock.vn_entropy(rho_fg), fg_th.entropy(), atol=1e-12)
        np.testing.assert_allclose(
            fock.renyi2_entropy(rho_fg), -fermions.log_purity(fg_th.Gamma_f), atol=1e-12
        )
        # Reconstruct Gamma_f = <C C†> from lifted ket/rho
        c, cd = sp_f.fermion_ops()
        C_ops = c + cd
        G_pure_rec = jnp.array(
            [[fock.expect(C_ops[p] @ C_ops[q].conj().T, psi_fg) for q in range(2 * N)] for p in range(2 * N)]
        )
        G_th_rec = jnp.array(
            [[fock.expect(C_ops[p] @ C_ops[q].conj().T, rho_fg) for q in range(2 * N)] for p in range(2 * N)]
        )
        np.testing.assert_allclose(G_pure_rec, fg_pure.Gamma_f, atol=1e-12)
        np.testing.assert_allclose(G_th_rec, fg_th.Gamma_f, atol=1e-12)

        # 2. SlaterKet exact signed overlaps on full AND fixed-K
        U_a = jnp.asarray(_random_unitary(rng, N)[:, :2])
        U_b = jnp.asarray(_random_unitary(rng, N)[:, :2])
        sl_a, sl_b = SlaterKet(U_a), SlaterKet(U_b)
        for sp_cur in (sp_f, sp_k2):
            va = fock.state_vector(sl_a, sp_cur)
            vb = fock.state_vector(sl_b, sp_cur)
            np.testing.assert_allclose(jnp.vdot(va, vb), sl_a.overlap(sl_b), atol=1e-13)

        # 3. SpinSlater on SpinSectorSpace & full FermionFock
        ss = SpinSectorSpace.create(2, 1, 1)
        ss_a = SpinSlater(jnp.asarray(_random_unitary(rng, 2)[:, :1]), jnp.asarray(_random_unitary(rng, 2)[:, :1]))
        ss_b = SpinSlater(jnp.asarray(_random_unitary(rng, 2)[:, :1]), jnp.asarray(_random_unitary(rng, 2)[:, :1]))
        for sp_cur in (ss, sp_f):
            va = fock.state_vector(ss_a, sp_cur)
            vb = fock.state_vector(ss_b, sp_cur)
            ov_an = (
                transition.slater_transition(ss_a.down, ss_b.down).overlap
                * transition.slater_transition(ss_a.up, ss_b.up).overlap
            )
            np.testing.assert_allclose(jnp.vdot(va, vb), ov_an, atol=1e-13)

        # 4. HFBKet: (a) non-singular Thouless, (b) near-singular calibrated Robledo sign, (c) strictly singular det U == 0
        Z1 = jnp.asarray(0.5 * (rng.normal(size=(N, N)) - rng.normal(size=(N, N)).T) + 0.3j * (D))
        Z2 = jnp.asarray(0.5 * (rng.normal(size=(N, N)) - rng.normal(size=(N, N)).T))
        hfb1 = HFBKet.from_thouless(Z1)
        hfb2 = HFBKet.from_thouless(Z2)
        p1 = fock.state_vector(hfb1, sp_f)
        p2 = fock.state_vector(hfb2, sp_f)
        np.testing.assert_allclose(jnp.vdot(p1, p1), 1.0, atol=1e-12)
        np.testing.assert_allclose(jnp.vdot(p1, p2), hfb1.overlap(hfb2), atol=1e-12)

        # Near-singular HFBKet (min singular value 1e-8 -> hits Bloch-Messiah SVD + Robledo calibration!)
        eps_s = 1e-8
        u_near = np.diag([eps_s, eps_s, 0.8, 0.8])
        v_near = np.zeros((N, N), dtype=np.complex128)
        v_near[0, 1] = math.sqrt(1.0 - eps_s**2)
        v_near[1, 0] = -math.sqrt(1.0 - eps_s**2)
        v_near[2, 3] = 0.6
        v_near[3, 2] = -0.6
        D_rot = _random_unitary(rng, N)
        C_rot = _random_unitary(rng, N)
        hfb_near = HFBKet(
            U=jnp.asarray(D_rot @ u_near @ C_rot.conj().T),
            V=jnp.asarray(D_rot.conj() @ v_near @ C_rot.conj().T),
        )
        p_near = fock.state_vector(hfb_near, sp_f)
        np.testing.assert_allclose(jnp.vdot(p1, p_near), hfb1.overlap(hfb_near), atol=1e-11)

        # Strictly singular HFBKet (det U == 0, odd & even occupied modes!)
        u_sing = np.diag([0.0, 0.0, 0.8, 0.8])
        v_sing = np.zeros((N, N), dtype=np.complex128)
        v_sing[0, 0] = 1.0
        v_sing[1, 1] = 1.0
        v_sing[2, 3] = 0.6
        v_sing[3, 2] = -0.6
        hfb_sing = HFBKet(
            U=jnp.asarray(D_rot @ u_sing @ C_rot.conj().T),
            V=jnp.asarray(D_rot.conj() @ v_sing @ C_rot.conj().T),
        )
        p_sing = fock.state_vector(hfb_sing, sp_f)
        np.testing.assert_allclose(jnp.linalg.norm(p_sing), 1.0, atol=1e-13)
        G_sing_rec = jnp.array(
            [[fock.expect(C_ops[p] @ C_ops[q].conj().T, p_sing) for q in range(2 * N)] for p in range(2 * N)]
        )
        np.testing.assert_allclose(G_sing_rec, hfb_sing.Gamma_f, atol=1e-12)

        # 5. GaussianSum, GaussianMixture, SymmetryProjectedState (U(1), Z_2 parity, translation)
        gsum = GaussianSum.from_branches(jnp.array([0.6 + 0.2j, -0.4 + 0.5j]), [sl_a, sl_b])
        psi_gs = fock.state_vector(gsum, sp_k2, normalize=False)
        np.testing.assert_allclose(jnp.vdot(psi_gs, psi_gs), gsum.norm_squared(), atol=1e-12)
        H_tv = fermion_quadratic_word(jnp.asarray(H1)) + fermion_density_density_word(
            jnp.asarray(0.5 * (H1.real + H1.real.T))
        )
        op_tv = fock.compile_operator(H_tv, sp_k2)
        np.testing.assert_allclose(fock.expect(op_tv, psi_gs), gsum.expect(H_tv), atol=1e-12)
        np.testing.assert_allclose(
            fock.variance(op_tv, psi_gs), contraction.energy_variance(H_tv, gsum), atol=1e-11
        )

        gmix = GaussianMixture.from_weights(jnp.array([0.35, 0.65]), [sl_a, sl_b])
        rho_gm = fock.to_fock(gmix, sp_k2)
        np.testing.assert_allclose(fock.expect(op_tv, rho_gm), gmix.expect(H_tv), atol=1e-12)
        np.testing.assert_allclose(fock.vn_entropy(rho_gm), gmix.entropy(), atol=1e-12)
        np.testing.assert_allclose(fock.renyi2_entropy(rho_gm), gmix.renyi2_entropy(), atol=1e-12)

        # U(1) number projector on HFBKet
        proj_u1 = project_u1_number(hfb1, n_target=2, n_quad=8)
        psi_u1 = fock.state_vector(proj_u1, sp_f, normalize=False)
        np.testing.assert_allclose(jnp.vdot(psi_u1, psi_u1), proj_u1.norm_squared(), atol=1e-12)
        # All weight is strictly in N=2 sector!
        n_tot_diag = jnp.sum(sp_f.occupations, axis=-1)
        np.testing.assert_allclose(jnp.where(n_tot_diag != 2.0, jnp.abs(psi_u1), 0.0), 0.0, atol=1e-12)

        # Parity projector on BosonKet
        sp_b1 = fock.BosonFock(1, 16)
        bket = BosonKet(Coherent(jnp.array([1.2, -0.4])), phase=0.3)
        proj_p = project_parity(bket, sector=-1)
        psi_p = fock.state_vector(proj_p, sp_b1, normalize=False)
        np.testing.assert_allclose(jnp.vdot(psi_p, psi_p), proj_p.norm_squared(), atol=1e-11)

        # Translation projector on SlaterKet
        lat = PeriodicLattice.chain(4)
        proj_tr = project_translation(sl_a, lat, k_index=1)
        psi_tr = fock.state_vector(proj_tr, sp_k2, normalize=False)
        np.testing.assert_allclose(jnp.vdot(psi_tr, psi_tr), proj_tr.norm_squared(), atol=1e-12)

        # ExactKet lifting across SpinSectorSpace, fixed-K, and full
        psi_raw = jnp.asarray(rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)))
        eket = ExactKet(psi_raw, ss).retract()
        v_ss = fock.state_vector(eket, ss)
        v_k2 = fock.state_vector(eket, sp_k2)
        v_full = fock.state_vector(eket, sp_f)
        H_hub = Hubbard(jnp.array([[0.0, -1.0], [-1.0, 0.0]]), 2.3)
        np.testing.assert_allclose(
            fock.expect(fock.compile_operator(H_hub, ss), v_ss),
            fock.expect(fock.compile_operator(H_hub, sp_k2), v_k2),
            atol=1e-13,
        )
        np.testing.assert_allclose(
            fock.expect(fock.compile_operator(H_hub, sp_f), v_full),
            fock.expect(fock.compile_operator(H_hub, ss), v_ss),
            atol=1e-13,
        )


def test_lift_compact_group_and_composite_states():
    """Verify SpinCoherent, ThermalSpinCoherent, SUnCoherent (pure & thermal), ClusterState, ProductState."""
    with jax.enable_x64():
        rng = np.random.default_rng(505)

        # ThermalSpinCoherent (S=1)
        sp_s1 = fock.SpinFock(2, spin=1.0)
        sc = SpinCoherent.from_angles(jnp.array([0.6, 1.3]), jnp.array([0.2, -0.7]), spin=1.0)
        tsc = ThermalSpinCoherent(sc.q, jnp.array([0.9, -1.3]), spin=1.0)
        rho_tsc = fock.to_fock(tsc, sp_s1)
        np.testing.assert_allclose(fock.vn_entropy(rho_tsc), tsc.entropy(), atol=1e-12)
        H_sp1 = SpinHamiltonian.tfim_chain(2, J=1.1, g=0.8, h_z=0.3, periodic=False, pauli=False)
        np.testing.assert_allclose(
            fock.expect(fock.compile_operator(H_sp1, sp_s1), rho_tsc), H_sp1.energy(tsc), atol=1e-12
        )

        # SUnCoherent (SU(3), pure & thermal)
        sp_u3 = fock.SpinFock(2, local_dim=3, sector="sun")
        u3 = jnp.stack([jnp.asarray(_random_unitary(rng, 3)) for _ in range(2)], axis=0)
        sun_p = SUnCoherent(u3)
        sun_t = SUnCoherent(u3, lam=jnp.array([[0.3, -0.5, 0.8], [-0.2, 0.6, 0.1]]))
        psi_sun = fock.to_fock(sun_p, sp_u3)
        rho_sun = fock.to_fock(sun_t, sp_u3)
        np.testing.assert_allclose(fock.vn_entropy(rho_sun), sun_t.entropy(), atol=1e-12)
        obs_3 = jnp.asarray(_random_unitary(rng, 3))
        obs_3 = 0.5 * (obs_3 + obs_3.conj().T)
        w_sun = local_spin_word(
            jnp.array([[0, 1]]), jnp.stack([obs_3, obs_3], axis=0)[None, ...], jnp.array([1.2]), sector="sun"
        )
        op_sun = fock.compile_operator(w_sun, sp_u3)
        np.testing.assert_allclose(fock.expect(op_sun, psi_sun), sun_p.contract_terms(w_sun), atol=1e-12)
        np.testing.assert_allclose(fock.expect(op_sun, rho_sun), sun_t.contract_terms(w_sun), atol=1e-12)

        # ClusterState (two 2-spin pair clusters, d_c = 4)
        charges = jnp.broadcast_to(
            jnp.array([[0.5, 0.5, -0.5, -0.5], [0.5, -0.5, 0.5, -0.5]]), (2, 2, 4)
        )
        sp_cl = fock.SpinFock(2, local_dim=4, sector="cluster", charges=charges)
        psi_c = jnp.asarray(rng.normal(size=(2, 4)) + 1j * rng.normal(size=(2, 4)))
        cl = ClusterState(psi_c, charges).retract()
        psi_cl = fock.to_fock(cl, sp_cl)
        # Check ProductState(BosonGaussian, ClusterState)
        sp_prod = fock.ProductSpace((fock.BosonFock(1, 8), sp_cl))
        pst = ProductState((BosonGaussian.coherent(jnp.array([0.3 - 0.2j])), cl))
        psi_pst = fock.to_fock(pst, sp_prod)
        np.testing.assert_allclose(jnp.linalg.norm(psi_pst), 1.0, atol=1e-10)
        np.testing.assert_allclose(fock.partial_trace(psi_pst, sp_prod, [1]), jnp.outer(psi_cl, psi_cl.conj()), atol=1e-10)


# ---------------------------------------------------------------------------
# 4. Every Transformation in apply_transformation + InFrame
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_apply_all_transformations_and_inframe():
    """Verify every Transformation (Cartan, LocalRotation, NumberTwist, LangFirsov, WeylLangFirsov, ConditionalWeyl, ParityFilter, all ParityDecouplings, ComposedTransformation) and InFrame."""
    with jax.enable_x64():
        rng = np.random.default_rng(606)

        # 1. CartanPhase + outer LocalRotation(su2) + NumberTwist + InFrame on SpinFock
        sp_s = fock.SpinFock(3, spin=0.5)
        sc = SpinCoherent.from_angles(jnp.array([0.4, 1.1, 1.9]), jnp.array([0.2, -0.5, 0.7]))
        M_s = jnp.array([[0.0, 0.35, -0.2], [0.35, 0.0, 0.4], [-0.2, 0.4, 0.0]])
        ell_s = jnp.array([0.15, -0.25, 0.3])
        outer_q = SpinCoherent.from_angles(jnp.array([0.3, 0.8, 1.2]), jnp.array([0.4, 0.1, -0.3])).q
        U_cartan = CartanPhase(M_s, ell=ell_s, outer=LocalRotation(outer_q, group="su2"))
        H_sp = SpinHamiltonian.tfim_chain(3, J=1.1, g=0.7, h_z=0.2, periodic=True)

        ng_s = NonGaussian(sc, U_cartan)
        psi_ng = fock.state_vector(ng_s, sp_s)
        op_sp = fock.compile_operator(H_sp, sp_s)
        # Check <psi|U† H U|psi> == <U psi|H|U psi> == ng_s.expect(H_sp)
        e_inframe = fock.expect(fock.compile_operator(InFrame(H_sp, U_cartan), sp_s), fock.state_vector(sc, sp_s))
        np.testing.assert_allclose(fock.expect(op_sp, psi_ng), e_inframe, atol=1e-12)
        # Note: SpinHamiltonian.energy handles CartanPhase with ell=None; test ell=None against SpinHamiltonian.energy!
        U_cartan_noell = CartanPhase(M_s, outer=LocalRotation(outer_q, group="su2"))
        np.testing.assert_allclose(
            fock.expect(op_sp, fock.state_vector(NonGaussian(sc, U_cartan_noell), sp_s)),
            NonGaussian(sc, U_cartan_noell).expect(H_sp),
            atol=1e-12,
        )

        # ComposedTransformation(NumberTwist, CartanPhase)
        U_nt = NumberTwist(jnp.array([0.3, -0.4, 0.2]))
        U_comp = ComposedTransformation((U_nt, U_cartan_noell))
        psi_ref = fock.state_vector(sc, sp_s)
        psi_c1 = fock.apply_transformation(U_comp, psi_ref, sp_s)
        psi_c2 = fock.apply_transformation(U_nt, fock.apply_transformation(U_cartan_noell, psi_ref, sp_s), sp_s)
        np.testing.assert_allclose(psi_c1, psi_c2, atol=1e-13)
        np.testing.assert_allclose(
            fock.apply_transformation(U_comp, psi_c1, sp_s, dagger=True), psi_ref, atol=1e-13
        )

        # 2. LocalRotation(group="so2n") including exact pi rotation (eigenvalue -1!)
        sp_f2 = fock.FermionFock(2)
        O1 = jnp.asarray(_random_so(rng, 4))
        # Also explicitly construct an SO(4) matrix with eigenvalue -1 (180-deg rotation in 0-1 plane)
        O_pi = jnp.diag(jnp.array([-1.0, -1.0, 1.0, 1.0]))
        fg2 = FermionGaussian.ground_state_bdg(
            jnp.array([[0.3, -0.5, 0.0, 0.4], [-0.5, -0.2, -0.4, 0.0], [0.0, -0.4, -0.3, 0.5], [0.4, 0.0, 0.5, 0.2]])
        )
        w_f2 = fermion_quadratic_word(jnp.array([[0.4, -0.7], [-0.7, -0.3]]))
        op_f2 = fock.compile_operator(w_f2, sp_f2)
        for O_cur in (O1, O_pi):
            U_so = LocalRotation(O_cur, group="so2n")
            st_so = NonGaussian(fg2, U_so)
            psi_so = fock.state_vector(st_so, sp_f2)
            np.testing.assert_allclose(fock.expect(op_f2, psi_so), st_so.expect(w_f2), atol=1e-12)
            np.testing.assert_allclose(
                fock.apply_transformation(U_so, psi_so, sp_f2, dagger=True),
                fock.state_vector(fg2, sp_f2),
                atol=1e-12,
            )

        # 3. LocalRotation(group="sp2n") (squeezing + rotation on BosonFock)
        sp_b1 = fock.BosonFock(1, 22)
        r_sq, th_rot = 0.22, 0.7
        S_sp = jnp.array([[math.exp(r_sq), 0.0], [0.0, math.exp(-r_sq)]]) @ jnp.array(
            [[math.cos(th_rot), math.sin(th_rot)], [-math.sin(th_rot), math.cos(th_rot)]]
        )
        U_sp = LocalRotation(S_sp, group="sp2n")
        bg1 = BosonGaussian.coherent(jnp.array([0.3 - 0.2j]))
        w_b1 = boson_quadratic_word(jnp.array([[1.3, 0.2], [0.2, 0.9]]), kind="boson_quadrature")
        st_sp = NonGaussian(bg1, U_sp)
        np.testing.assert_allclose(
            fock.expect(fock.compile_operator(w_b1, sp_b1), fock.state_vector(st_sp, sp_b1)),
            st_sp.expect(w_b1),
            atol=1e-7,
        )

        # 4. LangFirsov, WeylLangFirsov, ConditionalWeyl on ProductSpace((BosonFock, FermionFock))
        sp_bf = fock.ProductSpace((fock.BosonFock(1, 16), fock.FermionFock(2)))
        t_2 = jnp.array([[0.1, -0.7], [-0.7, -0.2]])
        H_dp = DensityPhonon(t_2, jnp.array([[1.2]]), jnp.array([[1.0]]), jnp.array([[0.35, -0.2]]))
        pg = ProductGaussian(
            BosonGaussian.coherent(jnp.array([0.2 + 0.1j])),
            FermionGaussian.fermi_sea(t_2, 1),
        )
        op_dp = fock.compile_operator(H_dp, sp_bf)

        U_lf = LangFirsov(jnp.array([[0.25, -0.15]]))
        st_lf = NonGaussian(pg, U_lf)
        np.testing.assert_allclose(
            fock.expect(op_dp, fock.state_vector(st_lf, sp_bf)), H_dp.energy(st_lf), atol=1e-8
        )

        U_cw = ConditionalWeyl(jnp.array([0.18, -0.22]), orbital=0)
        st_cw = NonGaussian(pg, U_cw)
        np.testing.assert_allclose(
            fock.expect(op_dp, fock.state_vector(st_cw, sp_bf)), H_dp.energy(st_cw), atol=1e-8
        )

        # WeylLangFirsov: check U† x U = x - 2 W_x n and U† p U = p - 2 W_p n via expectation
        U_wlf = WeylLangFirsov(jnp.array([[0.2, -0.1]]), jnp.array([[-0.15, 0.25]]))
        psi_wlf = fock.state_vector(NonGaussian(pg, U_wlf), sp_bf)
        b_sp = sp_bf.factors[0]
        assert isinstance(b_sp, fock.BosonFock)
        x_op = fock.compile_operator(
            factor_word(0, boson_linear_word(jnp.array([1.0, 0.0]))), sp_bf
        )
        p_op = fock.compile_operator(
            factor_word(0, boson_linear_word(jnp.array([0.0, 1.0]))), sp_bf
        )
        n_mean = jnp.real(jnp.diagonal(pg.fermions.density_matrix))
        np.testing.assert_allclose(
            fock.expect(x_op, psi_wlf), pg.bosons.Delta_R[0] - 2.0 * (U_wlf.W_x[0] @ n_mean), atol=1e-8
        )
        np.testing.assert_allclose(
            fock.expect(p_op, psi_wlf), pg.bosons.Delta_R[1] - 2.0 * (U_wlf.W_p[0] @ n_mean), atol=1e-8
        )

        # 5. ParityFilter (projector & hyperbolic)
        pf_proj = ParityFilter(jnp.asarray(1.0), sign=-1)
        psi_b1 = fock.state_vector(bg1, sp_b1)
        psi_pf = fock.apply_transformation(pf_proj, psi_b1, sp_b1)
        P_b1 = sp_b1.parity_op()
        np.testing.assert_allclose(fock.expect(P_b1, psi_pf), -1.0, atol=1e-12)
        pf_hyp = ParityFilter(jnp.asarray(0.6), sign=1)
        psi_hyp = fock.apply_transformation(pf_hyp, psi_b1, sp_b1)
        p_exp = fock.expect(P_b1, psi_b1)
        n_op_b1 = fock.compile_operator(boson_quadratic_word(jnp.array([[1.0]]), kind="boson_hopping"), sp_b1)
        expected_hyp = (fock.expect(n_op_b1, psi_b1) + 0.6 * fock.expect(P_b1 @ n_op_b1.to_dense(), psi_b1)) / (
            1.0 + 0.6 * p_exp
        )
        np.testing.assert_allclose(fock.expect(n_op_b1, psi_hyp), expected_hyp, atol=1e-12)

        # 6. SpinParityDecoupling (spin_up & global_sc), BosonParityDecoupling, AndersonParity, TwoSpinParityDecoupling
        sp_sf = fock.ProductSpace((fock.SpinFock(1, spin=0.5), fock.FermionFock(4, spinful=True)))
        v_sf = jnp.asarray(rng.normal(size=sp_sf.dim) + 1j * rng.normal(size=sp_sf.dim))
        v_sf = v_sf / jnp.linalg.norm(v_sf)
        for mode in ("spin_up", "global_sc"):
            U_sp_dec = SpinParityDecoupling(sector_sign=-1.0, mode=mode)
            u_v = fock.apply_transformation(U_sp_dec, v_sf, sp_sf)
            np.testing.assert_allclose(fock.apply_transformation(U_sp_dec, u_v, sp_sf, dagger=True), v_sf, atol=1e-13)

        sp_sb = fock.ProductSpace((fock.SpinFock(1, spin=0.5), fock.BosonFock(2, 4)))
        v_sb = jnp.asarray(rng.normal(size=sp_sb.dim) + 1j * rng.normal(size=sp_sb.dim))
        U_bp_dec = BosonParityDecoupling(subset=(0,), sector_sign=1.0)
        np.testing.assert_allclose(
            fock.apply_transformation(U_bp_dec, fock.apply_transformation(U_bp_dec, v_sb, sp_sb), sp_sb, dagger=True),
            v_sb,
            atol=1e-13,
        )

        sp_and = fock.ProductSpace((fock.SpinFock(1, spin=0.5), fock.FermionFock(3)))
        v_and = jnp.asarray(rng.normal(size=sp_and.dim) + 1j * rng.normal(size=sp_and.dim))
        U_and = AndersonParity(jnp.asarray(math.pi), sector_sign=1.0)
        np.testing.assert_allclose(
            fock.apply_transformation(U_and, fock.apply_transformation(U_and, v_and, sp_and), sp_and, dagger=True),
            v_and,
            atol=1e-13,
        )

        sp_2s = fock.ProductSpace((fock.SpinFock(2, spin=0.5), fock.FermionFock(4)))
        v_2s = jnp.asarray(rng.normal(size=sp_2s.dim) + 1j * rng.normal(size=sp_2s.dim))
        U_2s = TwoSpinParityDecoupling(s1_x=-1.0, s2_z=-1.0)
        np.testing.assert_allclose(
            fock.apply_transformation(U_2s, fock.apply_transformation(U_2s, v_2s, sp_2s), sp_2s, dagger=True),
            v_2s,
            atol=1e-12,
        )


# ---------------------------------------------------------------------------
# 5. Solvers, Krylov equivalence, fidelity, and non-contiguous fermionic partial_trace
# ---------------------------------------------------------------------------


def test_evolution_matches_return_amplitude_from_spectral_weights():
    """Dense and Krylov evolution at irregular times give the amplitude fixed by the spectral weights."""
    with jax.enable_x64():
        space = fock.BosonFock(2, 6)
        H = fock.compile_operator(BoseHubbard(jnp.array([[0.2, -1.0], [-1.0, 0.3]]), 0.7), space)
        psi0 = jnp.zeros(space.dim).at[2 * 6 + 1].set(1.0)
        times = np.array([0.0, 0.3, 2.0, 2.1])
        energies, weights = fock.spectral_weights(H, psi0)
        np.testing.assert_allclose(jnp.sum(weights), 1.0, atol=1e-13)
        np.testing.assert_allclose(weights @ energies, fock.expect(H, psi0).real, atol=1e-12)
        amplitude = jnp.exp(-1j * jnp.outer(times, energies)) @ weights

        def observe(psi):
            return jnp.vdot(psi0, psi), jnp.linalg.norm(psi)

        kets = fock.evolve(H, psi0, times)
        np.testing.assert_allclose(kets @ psi0, amplitude, atol=1e-12)
        for threshold in (0, space.dim):
            overlap, norm = fock.evolve(H, psi0, times, observe, max_dt=0.25, dense_threshold=threshold)
            np.testing.assert_allclose(overlap, amplitude, atol=1e-11)
            np.testing.assert_allclose(norm, 1.0, atol=1e-12)


@pytest.mark.slow
def test_solvers_krylov_and_noncontiguous_fermionic_partial_trace():
    """Verify eigh vs Krylov ground_state (k=1, k=3) & expm_step, fidelity, and non-contiguous fermionic partial_trace."""
    with jax.enable_x64():
        rng = np.random.default_rng(707)
        # 4-site Hubbard (2 dn, 2 up): dim = 36
        ss = SpinSectorSpace.create(4, 2, 2)
        lat = PeriodicLattice.chain(4)
        H_hub = Hubbard(lat.hopping_matrix(t=1.0), 3.0)
        op_m = fock.compile_operator(H_hub, ss, mode="matvec")

        e0_d, psi0_d = fock.ground_state(op_m, k=1, dense_threshold=1024)
        e0_k, psi0_k = fock.ground_state(op_m, k=1, dense_threshold=0, m=36)
        np.testing.assert_allclose(e0_k, e0_d, atol=1e-11)
        np.testing.assert_allclose(fock.fidelity(psi0_k, psi0_d), 1.0, atol=1e-11)

        # k=3 lowest eigenvalues via deflated Lanczos vs eigh
        ek_d, vk_d = fock.ground_state(op_m, k=3, dense_threshold=1024)
        ek_k, vk_k = fock.ground_state(op_m, k=3, dense_threshold=0, m=36)
        np.testing.assert_allclose(ek_k, ek_d, atol=1e-10)
        # Check orthonormality of Lanczos eigenvectors
        np.testing.assert_allclose(vk_k.conj().T @ vk_k, jnp.eye(3), atol=1e-10)

        # expm_step real-time (imag=True) and imaginary-time (imag=False): dense vs Krylov
        v_init = jnp.asarray(rng.normal(size=ss.dim) + 1j * rng.normal(size=ss.dim))
        v_init = v_init / jnp.linalg.norm(v_init)
        for imag_flag in (True, False):
            v_d = fock.expm_step(op_m, v_init, 0.35, imag=imag_flag, dense_threshold=1024)
            v_k = fock.expm_step(op_m, v_init, 0.35, imag=imag_flag, m=25, dense_threshold=0)
            np.testing.assert_allclose(v_k, v_d, atol=1e-11)

        # Uhlmann fidelity: pure-pure, pure-mixed, mixed-mixed
        rho1 = jnp.outer(psi0_d, psi0_d.conj())
        rho2 = 0.7 * rho1 + 0.3 * jnp.outer(vk_d[:, 1], vk_d[:, 1].conj())
        np.testing.assert_allclose(fock.fidelity(psi0_d, rho2), 0.7, atol=1e-13)
        np.testing.assert_allclose(fock.fidelity(rho2, rho2), 1.0, atol=1e-12)
        np.testing.assert_allclose(fock.fidelity(rho1, rho2), 0.7, atol=1e-12)

        # Non-contiguous fermionic partial_trace: exact swap signs for odd-crossing hopping c_0† c_2!
        sp_f4 = fock.FermionFock(4)
        A = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        H1 = 0.5 * (A + A.conj().T)
        B = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
        D = 0.5 * (B - B.T)
        fg = FermionGaussian.ground_state_bdg(jnp.asarray(np.block([[H1, D], [D.conj().T, -H1.T]])))
        psi4 = fock.state_vector(fg, sp_f4)

        keep_A = (0, 2)
        keep_B = (1, 3)
        rho_A = fock.partial_trace(psi4, sp_f4, keep_A)
        rho_B = fock.partial_trace(psi4, sp_f4, keep_B)
        rho_A_from_rho = fock.partial_trace(jnp.outer(psi4, psi4.conj()), sp_f4, keep_A)
        np.testing.assert_allclose(rho_A, rho_A_from_rho, atol=1e-13)

        # Exact operator agreement Tr(rho_A O_A) == <psi|O_full|psi> for c_0† c_2 and c_0 c_2!
        c4, cd4 = sp_f4.fermion_ops()
        sp_f2 = fock.FermionFock(2)
        c2, cd2 = sp_f2.fermion_ops()
        np.testing.assert_allclose(
            fock.expect(cd2[0] @ c2[1], rho_A), fock.expect(cd4[0] @ c4[2], psi4), atol=1e-12
        )
        np.testing.assert_allclose(
            fock.expect(c2[0] @ c2[1], rho_A), fock.expect(c4[0] @ c4[2], psi4), atol=1e-12
        )
        # Reordered keep=(2, 0): c_{A,0} = c_2, c_{A,1} = c_0 -> <c_2† c_0>
        rho_A_rev = fock.partial_trace(psi4, sp_f4, (2, 0))
        np.testing.assert_allclose(
            fock.expect(cd2[0] @ c2[1], rho_A_rev), fock.expect(cd4[2] @ c4[0], psi4), atol=1e-12
        )

        # Exact A/B entropy equality & agreement with Gaussian subsystem covariance Gamma_f[A, A]
        idx_A = jnp.array([0, 2, 4, 6])
        G_A = fg.Gamma_f[idx_A[:, None], idx_A[None, :]]
        np.testing.assert_allclose(fock.vn_entropy(rho_A), fock.vn_entropy(rho_B), atol=1e-12)
        np.testing.assert_allclose(fock.vn_entropy(rho_A), fermions.entropy(G_A), atol=1e-12)
        np.testing.assert_allclose(
            fock.vn_entropy(rho_A, units="bits"),
            fock.vn_entropy(rho_A, units="nats") / math.log(2.0),
            atol=1e-13,
        )
        np.testing.assert_allclose(fock.renyi2_entropy(rho_A), fock.renyi2_entropy(rho_B), atol=1e-12)
        np.testing.assert_allclose(
            fock.renyi2_entropy(rho_A), -fermions.log_purity(G_A), atol=1e-12
        )
        np.testing.assert_allclose(
            fock.renyi2_entropy(rho_A, units="bits"),
            fock.renyi2_entropy(rho_A, units="nats") / math.log(2.0),
            atol=1e-13,
        )


def test_compiled_operators_are_real_exactly_when_their_matrix_elements_are():
    """Real couplings compile to float64 in every mode and under jit; odd powers of p or S^y stay complex."""
    with jax.enable_x64():
        rng = np.random.default_rng(3)
        J = jnp.asarray(np.triu(rng.normal(size=(4, 4)), 1))
        spins, modes = fock.SpinFock(4), fock.BosonFock(2, 4)
        g = jnp.array([0.3, 0.4])
        raising, lowering = np.array([[0.0, 1.0], [0.0, 0.0]]), np.array([[0.0, 0.0], [1.0, 0.0]])
        flips = ng.operator.local_spin_word(
            np.array([[0, 1], [1, 0]]), np.stack([[raising, lowering]] * 2), jnp.array([0.5, 0.5])
        )
        real = [
            (ng.operator.SpinHamiltonian.xxz_exchange(J, J), spins),
            (flips, spins),
            (ng.operator.boson_linear_word(g, kind="boson_creation"), modes),
            (ng.operator.Harmonic(jnp.diag(jnp.arange(1.0, 5.0))), modes),
        ]
        odd = [
            (ng.operator.SpinHamiltonian(jnp.zeros((4, 4, 3, 3)), jnp.ones((4, 3))), spins),
            (ng.operator.boson_linear_word(1j * g, kind="boson_creation"), modes),
            (ng.operator.Harmonic(jnp.eye(4), jnp.ones(4)), modes),
        ]
        for dtype, cases in ((jnp.float64, real), (jnp.complex128, odd)):
            for op, space in cases:
                dense = fock.compile_operator(op, space, mode="dense")
                matvec = fock.compile_operator(op, space, mode="matvec")
                assert dense.dtype == matvec.dtype == dense.to_dense().dtype == dtype
                ket = jnp.asarray(rng.normal(size=(2, space.dim)).T @ np.array([1.0, 1j]))
                np.testing.assert_allclose(jax.jit(matvec.matvec)(ket), dense(ket), atol=1e-12)

        traced = jax.jit(lambda c: fock.to_dense(ng.operator.boson_linear_word(c * g, kind="boson_creation"), modes))
        assert traced(1.0).dtype == jnp.float64


def test_symmetry_sectors_exhaust_the_spectrum():
    """Sector spectra add up to the full one, and operators that leave a sector are rejected."""
    with jax.enable_x64():
        rng = np.random.default_rng(4)
        n = 5
        space = fock.SpinFock(n)
        J_xy, J_zz = (jnp.asarray(np.triu(rng.normal(size=(n, n)), 1)) for _ in range(2))
        index = np.arange(space.dim).reshape(space.local_dims)
        shift = np.moveaxis(index, 0, -1).ravel()
        total_sz = np.asarray(space.cartan_diag()).sum(axis=1)
        tfim = ng.operator.SpinHamiltonian.tfim_chain(n, 1.0, 0.7, 0.2)
        momenta = np.exp(2j * np.pi * np.arange(n) / n)
        cases = [
            (ng.operator.SpinHamiltonian.xxz_exchange(J_xy, J_zz), [fock.SpinFock(n, k) for k in range(n + 1)]),
            (
                ng.operator.SpinHamiltonian.xxz_exchange(J_xy, J_zz),
                [fock.SymmetrySector.from_diagonal(space, total_sz, k - n / 2) for k in range(n + 1)],
            ),
            (tfim, [fock.SymmetrySector.from_permutation(space, shift, z) for z in momenta]),
        ]
        for H, sectors in cases:
            parts = [fock.eigh(fock.compile_operator(H, sector, mode=mode))[0]
                     for sector, mode in zip(sectors, ("dense", "matvec") * n)]
            full = fock.eigh(fock.compile_operator(H, space))[0]
            np.testing.assert_allclose(np.sort(np.concatenate(parts)), full, atol=1e-12)
        for sector in (cases[0][1][2], cases[1][1][2]):
            with pytest.raises(ValueError):
                fock.compile_operator(tfim, sector)


def test_boson_number_sector_matvec_matches_free_spectra():
    """Sector spectra are sums of single-particle levels: multisets for bosons, sets under a hard core."""
    n_modes, n_bosons = 5, 3
    matrix = np.random.default_rng(0).normal(size=(n_modes, n_modes))
    matrix = jnp.asarray(matrix + matrix.T)
    tables = fock.boson_raising_tables(n_modes, n_bosons)
    assert tables.dimension == math.comb(n_modes + n_bosons - 1, n_bosons)
    assert all(np.unique(column).size == column.size for column in tables.target)

    def dense(matvec):
        return jax.vmap(matvec)(jnp.eye(tables.dimension))

    levels = np.linalg.eigvalsh(np.asarray(matrix))
    full = dense(fock.boson_sector_matvec(matrix, tables))
    np.testing.assert_allclose(full, full.T, atol=1e-12)
    expected = sorted(sum(c) for c in itertools.combinations_with_replacement(levels, n_bosons))
    np.testing.assert_allclose(jnp.linalg.eigvalsh(full), expected, atol=1e-12)

    # Hard-core bosons with nearest-neighbour hopping on an open chain are free fermions.
    chain = jnp.asarray(np.diag(np.arange(1.0, n_modes + 1)) - np.eye(n_modes, k=1) - np.eye(n_modes, k=-1))
    capped = dense(fock.boson_sector_matvec(chain, tables, max_occupation=np.ones(n_modes, int)))
    levels = np.linalg.eigvalsh(np.asarray(chain))
    fermions_spectrum = sorted(sum(c) for c in itertools.combinations(levels, n_bosons))
    forbidden = tables.dimension - len(fermions_spectrum)  # states violating the hard core decouple at zero
    expected = np.sort([*fermions_spectrum, *np.zeros(forbidden)])
    np.testing.assert_allclose(jnp.linalg.eigvalsh(capped), expected, atol=1e-11)
