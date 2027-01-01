"""Exact Fock spaces: compiled operators, lifted states, transformations, and solvers of `gaussianx.fock`."""

from __future__ import annotations

import itertools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.stats import special_ortho_group, unitary_group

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
    OperatorWord,
    QuadraticFermion,
    Schwinger1D,
    SpinHamiltonian,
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
    project_parity,
    project_translation,
    project_u1_number,
)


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


def _random_bdg(rng: np.random.Generator, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Random Hermitian hopping, antisymmetric pairing, and their Nambu matrix."""
    a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    b = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    hopping, pairing = 0.5 * (a + a.conj().T), 0.5 * (b - b.T)
    return hopping, pairing, np.block([[hopping, pairing], [pairing.conj().T, -hopping.T]])


def _compiled(ops, space, jit=True):
    """Dense matrices of `ops`, after checking that the matrix-free form of each acts in the same way."""

    def both(ops):
        return [
            [fock.compile_operator(op, space, mode=mode).to_dense() for mode in ("dense", "matvec")] for op in ops
        ]

    pairs = (jax.jit(both) if jit else both)(ops)
    for dense, matrix_free in pairs:
        np.testing.assert_allclose(matrix_free, dense, atol=1e-12)
    return [dense for dense, _ in pairs]


# The recursion that lifts boson states compiles once per level, so every test shares these two modes.
TWO_MODES = fock.BosonFock(2, 10)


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

        # The same operators without matrices, on a batch of vectors, and sectors as parts of the full space
        psi = jnp.asarray(np.random.default_rng(0).normal(size=(3, 16)))
        for m in range(4):
            np.testing.assert_allclose(sp_f.apply_c(psi, m), psi @ c[m].T, atol=1e-14)
            np.testing.assert_allclose(sp_f.apply_cd(psi, m), psi @ cd[m].T, atol=1e-14)
        for sector in (fock.FermionFock(4, 2), fock.FermionFock(4, (1, 1))):
            basis = sector.to_full(jnp.eye(sector.dim))
            np.testing.assert_array_equal(basis @ basis.T, jnp.eye(sector.dim))
            np.testing.assert_array_equal(basis @ sp_f.occupations, sector.occupations)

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


def test_fermion_words_match_gaussian_contractions():
    """Every quadratic, twisted, density, and exchange word has the expectation given by Wick's theorem."""
    with jax.enable_x64():
        rng = np.random.default_rng(101)
        N, space = 4, fock.FermionFock(4, spinful=True)
        hopping, pairing, H_bdg = map(jnp.asarray, _random_bdg(rng, N))
        V_raw = rng.normal(size=(N, N))
        twist = jnp.asarray(rng.uniform(-1.0, 1.0, size=(N,)))
        twist_matrix = jnp.asarray(rng.uniform(-1.0, 1.0, size=(N, N, N)))
        state = FermionGaussian.thermal(0.8 * H_bdg)
        words = [
            fermion_quadratic_word(hopping, kind="fermion_hopping"),
            fermion_quadratic_word(hopping, kind="fermion_hopping", twist=twist),
            OperatorWord("fermion_hopping_twisted_matrix", "fermion", hopping, twist=twist_matrix),
            fermion_quadratic_word(pairing, kind="fermion_pairing"),
            fermion_quadratic_word(pairing, kind="fermion_pairing", twist=twist),
            fermion_quadratic_word(H_bdg, kind="fermion_nambu"),
            fermion_density_density_word(jnp.asarray(V_raw + V_raw.T), offset=jnp.asarray(rng.normal(size=N))),
            fermion_spin_exchange_word(jnp.array([[0.4, 0.9], [0.9, -0.2]])),
        ]
        rho = fock.density_matrix(state, space)
        expected = jax.jit(lambda words: [state.contract_terms(word) for word in words])(words)
        for word, matrix, value in zip(words, _compiled(words, space), expected):
            np.testing.assert_allclose(jnp.trace(rho @ matrix), value, atol=1e-11, err_msg=word.kind)

        # Constants and zero-twist Nambu form
        constant, twisted_bdg, untwisted = _compiled(
            [
                OperatorWord("constant", "fermion", jnp.asarray(1.25)),
                OperatorWord("fermion_nambu", "fermion", H_bdg, twist=0.0 * twist),
                words[5],
            ],
            space,
        )
        np.testing.assert_allclose(constant, 1.25 * np.eye(space.dim), atol=1e-13)
        np.testing.assert_allclose(twisted_bdg, untwisted, atol=1e-13)


def test_spin_conserving_operators_agree_in_every_fermion_space():
    """Interactions have the same expectation in the full space, at fixed number, and in a spin sector."""
    with jax.enable_x64():
        rng = np.random.default_rng(101)
        N_s, N = 2, 4
        spin_up_count = np.add.outer(np.arange(N) >= N_s, np.arange(N) >= N_s, dtype=int)
        V4 = rng.normal(size=(N,) * 4) + 1j * rng.normal(size=(N,) * 4)
        V4 = np.where(spin_up_count[:, :, None, None] == spin_up_count, V4, 0.0)
        hopping = jnp.array([[-0.2, -1.1 + 0.2j], [-1.1 - 0.2j, 0.3]])
        ops = [
            OperatorWord("fermion_2body_general", "fermion", jnp.asarray(V4 + V4.transpose(2, 3, 0, 1).conj())),
            fermion_spin_exchange_word(jnp.array([[0.4, 0.9], [0.9, -0.2]])),
            Hubbard(hopping, jnp.array([1.7, 0.9])),
            EffectiveHubbardHamiltonian(
                t_mat=hopping,
                U=jnp.array([1.5, 0.8]),
                h_n=jnp.array([0.2, -0.35]),
                V_nn=jnp.array([[0.1, 0.45], [0.45, -0.2]]),
                const_shift=jnp.asarray(0.6),
                peierls_omega=jnp.array([[0.0, 0.37], [-0.37, 0.0]]),
            ),
        ]
        state = SpinSlater(*(jnp.asarray(unitary_group.rvs(N_s, random_state=rng)[:, :1]) for _ in range(2)))
        as_slater = SlaterKet(jax.scipy.linalg.block_diag(state.down, state.up))
        values = []
        spaces = [fock.FermionFock(N, particles, spinful=True) for particles in (None, 2)]
        for space in (*spaces, SpinSectorSpace.create(N_s, 1, 1)):
            psi = fock.state_vector(state, space)
            # At fixed number the compiler reads the occupations as NumPy arrays, so it cannot be traced.
            values.append([jnp.vdot(psi, matrix @ psi) for matrix in _compiled(ops, space, jit=False)])
        np.testing.assert_allclose(values[1:], values[:1] * 2, atol=1e-12)
        exact = [as_slater.expect(ops[0]), state.expect(ops[1]), state.expect(ops[2])]
        np.testing.assert_allclose(values[0][:3], exact, atol=1e-12)


def test_fermion_hamiltonians_match_gaussian_energies():
    with jax.enable_x64():
        H_bdg = jnp.asarray(_random_bdg(np.random.default_rng(101), 4)[2])
        state, space = FermionGaussian.thermal(0.8 * H_bdg), fock.FermionFock(4)
        hamiltonians = [
            QuadraticFermion(H_bdg, constant=-0.3),
            Schwinger1D(N=4, eps=jnp.asarray(1.0), mass=jnp.asarray(0.4), g=jnp.asarray(0.8), E0=jnp.asarray(0.25)),
        ]
        rho = fock.density_matrix(state, space)
        for H, matrix in zip(hamiltonians, _compiled(hamiltonians, space)):
            np.testing.assert_allclose(jnp.trace(rho @ matrix), H.energy(state), atol=1e-11)


def test_boson_words_and_hamiltonians_match_gaussian_contractions():
    """Every bosonic word and Hamiltonian has the expectation given by Wick's theorem in a squeezed coherent state."""
    with jax.enable_x64():
        rng = np.random.default_rng(202)
        M, space = 2, TWO_MODES
        Gamma_b = jnp.asarray(_random_pure_boson_cov(rng, M, scale=0.06))
        state = BosonGaussian(jnp.asarray([0.35, -0.25, 0.2, -0.15]), Gamma_b)
        A, hop_raw, W_raw = rng.normal(size=(2 * M, 2 * M)), rng.normal(size=(M, M)), rng.normal(size=(M, M))
        quadratic, hopping, W = (jnp.asarray(0.5 * (x + x.T)) for x in (A, hop_raw, W_raw))
        linear = jnp.asarray(rng.normal(size=2 * M))
        creation = jnp.asarray(rng.normal(size=M) + 1j * rng.normal(size=M))
        twist = jnp.asarray([0.4, -0.3])
        words = [
            boson_linear_word(linear, kind="boson_quadrature_linear"),
            boson_linear_word(linear, kind="boson_quadrature_linear", twist=twist),
            boson_linear_word(creation, kind="boson_creation"),
            boson_linear_word(creation, kind="boson_creation", twist=twist),
            boson_quadratic_word(quadratic, kind="boson_quadrature"),
            boson_quadratic_word(quadratic, kind="boson_quadrature", twist=twist),
            boson_quadratic_word(hopping, kind="boson_hopping"),
            boson_quadratic_word(hopping, kind="boson_hopping", twist=twist),
            OperatorWord(
                "boson_hopping_twisted_matrix", "boson", hopping, twist=jnp.asarray(rng.uniform(-0.5, 0.5, size=(M, M, M)))
            ),
            boson_density_density_word(W, normal_ordered=True),
            boson_density_density_word(W, normal_ordered=False),
        ]
        hamiltonians = [
            Harmonic(quadratic, linear, constant=0.75),
            BoseHubbard(hopping, jnp.array([0.9, 1.2])),
            BosePolaronRecoil(jnp.array([1.2, 2.1]), hopping, W),
        ]
        expected = jax.jit(
            lambda words, hs: [state.contract_terms(word) for word in words] + [H.energy(state) for H in hs]
        )(words, hamiltonians)
        psi = fock.state_vector(state, space)
        values = [jnp.vdot(psi, matrix @ psi) for matrix in _compiled(words + hamiltonians, space)]
        np.testing.assert_allclose(values, expected, atol=1e-5)

        # Diagonal quartic word and a cutoff on the total number
        quartic = jnp.array([0.8, 1.3])
        space = fock.BosonFock(M, 2, total_cutoff=True)
        c, _ = _compiled([OperatorWord("boson_quartic_diag", "boson", quartic), hamiltonians[2]], space)
        n = space.occupations
        np.testing.assert_allclose(jnp.diagonal(c), 0.5 * (n * (n - 1)) @ quartic, atol=1e-13)


def test_spin_operators_match_product_state_energies():
    """Exchange Hamiltonians for S = 1/2 and S = 1, and a twisted product with a repeated site."""
    with jax.enable_x64():
        J_zz = jnp.array([[0.0, 1.1, -0.4], [1.1, 0.0, 0.7], [-0.4, 0.7, 0.0]])
        J_xy = jnp.array([[0.0, 0.5, 0.2], [0.5, 0.0, -0.3], [0.2, -0.3, 0.0]])
        field = jnp.array([[0.3, -0.2, 0.4], [0.1, 0.5, -0.2], [-0.4, 0.2, 0.3]])
        angles = jnp.array([0.4, 1.2, 2.1]), jnp.array([0.2, -0.5, 0.8])
        for S, pauli in ((0.5, True), (1.0, False)):
            space = fock.SpinFock(3, spin=S)
            H = SpinHamiltonian.xxz_exchange(J_xy, J_zz, field, pauli=pauli)
            state = SpinCoherent.from_angles(*angles, spin=S)
            psi = fock.state_vector(state, space)
            (matrix,) = _compiled([H], space)
            np.testing.assert_allclose(jnp.vdot(psi, matrix @ psi), H.energy(state), atol=1e-12)

        space = fock.SpinFock(2, spin=0.5)
        word = local_spin_word(
            jnp.array([[0, 0, 1]]),
            jnp.stack(space.local_spin_ops(pauli=True))[None],
            jnp.array([0.75]),
            twist=jnp.array([[0.4, -0.6]]),
        )
        state = SpinCoherent.from_angles(jnp.array([0.5, 1.1]), jnp.array([0.3, -0.4]))
        psi = fock.state_vector(state, space)
        (matrix,) = _compiled([word], space)
        np.testing.assert_allclose(jnp.vdot(psi, matrix @ psi), state.contract_terms(word), atol=1e-12)


def test_coupled_operators_match_product_gaussian_energies():
    """A density-phonon Hamiltonian and a boson-fermion product word on a product space."""
    with jax.enable_x64():
        space = fock.ProductSpace((fock.BosonFock(2, 8), fock.FermionFock(2)))
        hopping = jnp.array([[0.1, -0.8], [-0.8, -0.2]])
        H = DensityPhonon(
            hopping,
            jnp.array([[1.4, 0.1], [0.1, 1.2]]),
            jnp.array([[1.1, 0.0], [0.0, 1.3]]),
            jnp.array([[0.3, -0.15], [0.2, 0.25]]),
            V=jnp.array([[0.0, 0.5], [0.5, 0.0]]),
            constant=0.35,
        )
        word = product_word(
            (boson_linear_word(jnp.array([0.3, -0.2, 0.1, 0.4])), fermion_quadratic_word(hopping)), coeff=1.5
        )
        state = ProductGaussian(
            BosonGaussian.coherent(jnp.array([0.2 + 0.1j, -0.15 + 0.05j])), FermionGaussian.fermi_sea(hopping, 1)
        )
        psi = fock.state_vector(state, space)
        values = [jnp.vdot(psi, matrix @ psi) for matrix in _compiled([H, word], space)]
        np.testing.assert_allclose(values, [H.energy(state), state.contract_terms(word)], atol=1e-9)


# ---------------------------------------------------------------------------
# 3. Every VariationalState lifting & exact overlap phase gauges
# ---------------------------------------------------------------------------


def test_lifted_boson_kets_have_the_exact_overlap_phase():
    """Squeezed kets with global phases and a coherent state have the overlaps of the Gaussian formulas."""
    with jax.enable_x64():
        rng = np.random.default_rng(303)
        sp_b = TWO_MODES
        d_a = jnp.asarray([0.4, -0.3, 0.25, -0.2])
        G_a = jnp.asarray(_random_pure_boson_cov(rng, 2, scale=0.06))
        d_b = jnp.asarray([-0.25, 0.35, -0.15, 0.3])
        G_b = jnp.asarray(_random_pure_boson_cov(rng, 2, scale=0.06))
        ket_a = BosonKet(BosonGaussian(d_a, G_a), phase=0.73)
        ket_b = BosonKet(BosonGaussian(d_b, G_b), phase=-1.12)

        psi_a = fock.state_vector(ket_a, sp_b)
        psi_b = fock.state_vector(ket_b, sp_b)
        np.testing.assert_allclose(jnp.vdot(psi_a, psi_a), 1.0, atol=1e-6)
        np.testing.assert_allclose(jnp.vdot(psi_a, psi_b), ket_a.overlap(ket_b), atol=1e-6)

        # Coherent state
        coh = Coherent(jnp.asarray([0.5, -0.4, -0.2, 0.3]))
        psi_c = fock.to_fock(coh, sp_b)
        np.testing.assert_allclose(jnp.vdot(psi_c, psi_a), overlap.amplitude(coh.Delta_R, coh.Gamma_b, d_a, G_a, 0.0, 0.73), atol=1e-6)


def test_lifted_thermal_boson_state():
    """The density matrix of a displaced squeezed thermal state has the Gaussian entropies and energy."""
    with jax.enable_x64():
        rng = np.random.default_rng(303)
        sp_th = fock.BosonFock(1, 14)
        A = rng.normal(scale=0.15, size=(2, 2))
        Omega_b = jnp.asarray(2.4 * np.eye(2) + 0.5 * (A + A.T))
        bg_th = BosonGaussian.thermal(Omega_b, Delta_R=jnp.asarray([0.2, -0.15]))
        rho_th = fock.to_fock(bg_th, sp_th)
        np.testing.assert_allclose(jnp.trace(rho_th), 1.0, atol=1e-7)
        np.testing.assert_allclose(fock.vn_entropy(rho_th), bg_th.entropy(), atol=1e-6)
        np.testing.assert_allclose(
            fock.renyi2_entropy(rho_th), -bosons.log_purity(bg_th.Gamma_b), atol=1e-6
        )
        H_test = Harmonic(jnp.asarray(Omega_b), jnp.asarray([0.3, -0.2]))
        np.testing.assert_allclose(
            fock.expect(fock.compile_operator(H_test, sp_th), rho_th), H_test.energy(bg_th), atol=1e-6
        )


def test_lifted_bloch_boson_state():
    with jax.enable_x64():
        N_bl = 2
        sp_bl = TWO_MODES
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
            H_bl.energy(bl_pure.to_real_space()),
            atol=1e-5,
        )


def _fermion_covariance(state, space):
    """<C C^dag> of a lifted ket or density matrix, with C = (c, c^dag)."""
    c, c_dagger = space.fermion_ops()
    C = jnp.stack(c + c_dagger)
    if state.ndim == 1:
        kets = C.conj().mT @ state
        return kets.conj() @ kets.T
    return jnp.einsum("aij,bkj,ki->ab", C, C.conj(), state)


def test_lifted_fermion_gaussians():
    """Pure and thermal paired states have the entropies and covariances of their Gaussian descriptions."""
    with jax.enable_x64():
        N, sp_f = 4, fock.FermionFock(4)
        H_bdg = jnp.asarray(_random_bdg(np.random.default_rng(404), N)[2])
        fg_pure = FermionGaussian.ground_state_bdg(H_bdg)
        fg_th = FermionGaussian.thermal(1.1 * H_bdg)
        psi_fg = fock.to_fock(fg_pure, sp_f)
        rho_fg = fock.to_fock(fg_th, sp_f)
        np.testing.assert_allclose(fock.vn_entropy(rho_fg), fg_th.entropy(), atol=1e-12)
        np.testing.assert_allclose(
            fock.renyi2_entropy(rho_fg), -fermions.log_purity(fg_th.Gamma_f), atol=1e-12
        )
        for lifted, gaussian in ((psi_fg, fg_pure), (rho_fg, fg_th)):
            np.testing.assert_allclose(_fermion_covariance(lifted, sp_f), gaussian.Gamma_f, atol=1e-12)


def test_lifted_slater_determinants_have_signed_overlaps():
    """Overlaps in full, fixed-number, and spin-resolved spaces equal determinants of orbital overlaps."""
    with jax.enable_x64():
        rng = np.random.default_rng(404)
        N, sp_f, sp_k2 = 4, fock.FermionFock(4), fock.FermionFock(4, 2)
        U_a = jnp.asarray(unitary_group.rvs(N, random_state=rng)[:, :2])
        U_b = jnp.asarray(unitary_group.rvs(N, random_state=rng)[:, :2])
        sl_a, sl_b = SlaterKet(U_a), SlaterKet(U_b)
        for sp_cur in (sp_f, sp_k2):
            va = fock.state_vector(sl_a, sp_cur)
            vb = fock.state_vector(sl_b, sp_cur)
            np.testing.assert_allclose(jnp.vdot(va, vb), sl_a.overlap(sl_b), atol=1e-13)

        ss = SpinSectorSpace.create(2, 1, 1)
        orbitals = [jnp.asarray(unitary_group.rvs(2, random_state=rng)[:, :1]) for _ in range(4)]
        ss_a, ss_b = SpinSlater(*orbitals[:2]), SpinSlater(*orbitals[2:])
        for sp_cur in (ss, sp_f):
            va = fock.state_vector(ss_a, sp_cur)
            vb = fock.state_vector(ss_b, sp_cur)
            ov_an = (
                transition.slater_transition(ss_a.down, ss_b.down).overlap
                * transition.slater_transition(ss_a.up, ss_b.up).overlap
            )
            np.testing.assert_allclose(jnp.vdot(va, vb), ov_an, atol=1e-13)


def test_slater_lift_derivative_at_singular_occupation_minors():
    r"""Moving any one occupied orbital into the empty mode gives a signed replacement."""
    with jax.enable_x64():
        space = fock.FermionFock(5, 4)

        def lift(row):
            frame = jnp.eye(5, 4).at[4].set(row)
            return fock.state_vector(SlaterKet(frame), space)

        zero = jnp.zeros(4)
        velocity = jnp.arange(1., 5.)
        ket, tangent = jax.jvp(lift, (zero,), (velocity,))
        # Fixed-number order is 0123, 0124, 0134, 0234, 1234.
        np.testing.assert_allclose(ket, [1, 0, 0, 0, 0], rtol=0, atol=1e-14)
        np.testing.assert_allclose(tangent, [0, 4, -3, 2, -1], rtol=0, atol=1e-14)
        gradient = jax.grad(lambda row: lift(row).real.sum())(zero)
        np.testing.assert_allclose(gradient, [-1, 1, -1, 1], rtol=0, atol=1e-14)


def test_lifted_hfb_kets_near_and_at_zero_vacuum_overlap():
    """Overlaps and covariances stay exact when the overlap with the vacuum is 1e-16, and when it vanishes."""
    with jax.enable_x64():
        rng = np.random.default_rng(404)
        N, sp_f = 4, fock.FermionFock(4)
        D = _random_bdg(rng, N)[1]
        Z1 = jnp.asarray(0.5 * (rng.normal(size=(N, N)) - rng.normal(size=(N, N)).T) + 0.3j * (D))
        Z2 = jnp.asarray(0.5 * (rng.normal(size=(N, N)) - rng.normal(size=(N, N)).T))
        hfb1 = HFBKet.from_thouless(Z1)
        hfb2 = HFBKet.from_thouless(Z2)
        p1 = fock.state_vector(hfb1, sp_f)
        p2 = fock.state_vector(hfb2, sp_f)
        np.testing.assert_allclose(jnp.vdot(p1, p1), 1.0, atol=1e-12)
        np.testing.assert_allclose(jnp.vdot(p1, p2), hfb1.overlap(hfb2), atol=1e-12)

        # Two singular values of U equal to 1e-8
        eps_s = 1e-8
        u_near = np.diag([eps_s, eps_s, 0.8, 0.8])
        v_near = np.zeros((N, N), dtype=np.complex128)
        v_near[0, 1] = math.sqrt(1.0 - eps_s**2)
        v_near[1, 0] = -math.sqrt(1.0 - eps_s**2)
        v_near[2, 3] = 0.6
        v_near[3, 2] = -0.6
        D_rot = unitary_group.rvs(N, random_state=rng)
        C_rot = unitary_group.rvs(N, random_state=rng)
        hfb_near = HFBKet(
            U=jnp.asarray(D_rot @ u_near @ C_rot.conj().T),
            V=jnp.asarray(D_rot.conj() @ v_near @ C_rot.conj().T),
        )
        p_near = fock.state_vector(hfb_near, sp_f)
        np.testing.assert_allclose(jnp.vdot(p1, p_near), hfb1.overlap(hfb_near), atol=1e-11)

        # Two occupied modes, so det U = 0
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
        np.testing.assert_allclose(_fermion_covariance(p_sing, sp_f), hfb_sing.Gamma_f, atol=1e-12)


def test_lifted_superpositions_and_mixtures():
    """Energies, variance, and entropies of a coherent sum and a mixture of two determinants."""
    with jax.enable_x64():
        rng = np.random.default_rng(404)
        sp_k2 = fock.FermionFock(4, 2)
        H1 = _random_bdg(rng, 4)[0]
        sl_a, sl_b = (SlaterKet(jnp.asarray(unitary_group.rvs(4, random_state=rng)[:, :2])) for _ in range(2))
        gsum = GaussianSum.from_branches(jnp.array([0.6 + 0.2j, -0.4 + 0.5j]), [sl_a, sl_b])
        psi_gs = fock.state_vector(gsum, sp_k2, normalize=False)
        np.testing.assert_allclose(jnp.vdot(psi_gs, psi_gs), gsum.norm_squared(), atol=1e-12)
        H_tv = fermion_quadratic_word(jnp.asarray(H1)) + fermion_density_density_word(
            jnp.asarray(0.5 * (H1.real + H1.real.T))
        )
        op_tv = fock.compile_operator(H_tv, sp_k2)
        np.testing.assert_allclose(fock.expect(op_tv, psi_gs), jax.jit(lambda: gsum.expect(H_tv))(), atol=1e-12)
        np.testing.assert_allclose(
            fock.variance(op_tv, psi_gs), jax.jit(lambda: contraction.energy_variance(H_tv, gsum))(), atol=1e-11
        )

        gmix = GaussianMixture.from_weights(jnp.array([0.35, 0.65]), [sl_a, sl_b])
        rho_gm = fock.to_fock(gmix, sp_k2)
        np.testing.assert_allclose(fock.expect(op_tv, rho_gm), jax.jit(lambda: gmix.expect(H_tv))(), atol=1e-12)
        np.testing.assert_allclose(fock.vn_entropy(rho_gm), gmix.entropy(), atol=1e-12)
        np.testing.assert_allclose(fock.renyi2_entropy(rho_gm), gmix.renyi2_entropy(), atol=1e-12)


def test_lifted_projected_states_have_the_exact_norm():
    """Number, parity, and translation projections of Gaussian kets."""
    with jax.enable_x64():
        rng = np.random.default_rng(404)
        sp_f, sp_k2 = fock.FermionFock(4), fock.FermionFock(4, 2)
        Z = rng.normal(size=(4, 4))
        hfb1 = HFBKet.from_thouless(jnp.asarray(0.5 * (Z - Z.T)))
        sl_a = SlaterKet(jnp.asarray(unitary_group.rvs(4, random_state=rng)[:, :2]))
        proj_u1 = project_u1_number(hfb1, n_target=2, n_quad=8)
        psi_u1 = fock.state_vector(proj_u1, sp_f, normalize=False)
        np.testing.assert_allclose(jnp.vdot(psi_u1, psi_u1), proj_u1.norm_squared(), atol=1e-12)
        # All weight is strictly in N=2 sector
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


@pytest.mark.parametrize("sites", [2, 40])  # the index of a state of 80 modes does not fit into 64 bits
def test_lifted_exact_ket_has_one_energy_in_every_space(sites):
    with jax.enable_x64():
        rng = np.random.default_rng(404)
        ss = SpinSectorSpace.create(sites, 1, 1)
        psi = rng.normal(size=(sites, sites)) + 1j * rng.normal(size=(sites, sites))
        ket = ExactKet(jnp.asarray(psi), ss).retract()
        H = Hubbard(-jnp.eye(sites, k=1) - jnp.eye(sites, k=-1), 2.3)
        spaces = [ss, fock.FermionFock(2 * sites, 2)] + [fock.FermionFock(4)] * (sites == 2)
        energies = [
            fock.expect(fock.compile_operator(H, space, mode="matvec"), fock.state_vector(ket, space)) for space in spaces
        ]
        np.testing.assert_allclose(energies[1:], energies[0], atol=1e-13)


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
        u3 = jnp.stack([jnp.asarray(unitary_group.rvs(3, random_state=rng)) for _ in range(2)], axis=0)
        sun_p = SUnCoherent(u3)
        sun_t = SUnCoherent(u3, lam=jnp.array([[0.3, -0.5, 0.8], [-0.2, 0.6, 0.1]]))
        psi_sun = fock.to_fock(sun_p, sp_u3)
        rho_sun = fock.to_fock(sun_t, sp_u3)
        np.testing.assert_allclose(fock.vn_entropy(rho_sun), sun_t.entropy(), atol=1e-12)
        obs_3 = jnp.asarray(unitary_group.rvs(3, random_state=rng))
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


def test_spin_cartan_phase_frames_and_composition():
    """<U psi|H|U psi> equals the energy of H in the frame of U; composed transformations act in sequence."""
    with jax.enable_x64():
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
        np.testing.assert_allclose(ng_s.expect(H_sp), e_inframe, atol=1e-12)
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


def test_majorana_rotations_of_lifted_states():
    """A random SO(4) rotation, and a rotation by pi, whose generator is not a principal logarithm."""
    with jax.enable_x64():
        rng = np.random.default_rng(606)
        sp_f2 = fock.FermionFock(2)
        O1 = jnp.asarray(special_ortho_group.rvs(4, random_state=rng))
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


def test_symplectic_rotation_of_a_lifted_state():
    with jax.enable_x64():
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


def test_conditional_displacements_of_lifted_states():
    """Lang-Firsov, conditional Weyl, and two-quadrature displacements give the analytic energies and means."""
    with jax.enable_x64():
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


def test_parity_filters():
    """A projector selects odd parity, and 1 + w P reweights expectations with the parity."""
    with jax.enable_x64():
        sp_b1 = fock.BosonFock(1, 22)
        bg1 = BosonGaussian.coherent(jnp.array([0.3 - 0.2j]))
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


def test_parity_decouplings_are_unitary():
    """Each decoupling preserves the norm, changes a random ket, and is undone by its adjoint."""
    with jax.enable_x64():
        rng = np.random.default_rng(606)
        spin = fock.SpinFock(1, spin=0.5)
        for space, U in (
            (fock.ProductSpace((spin, fock.FermionFock(4, spinful=True))), SpinParityDecoupling(-1.0, mode="spin_up")),
            (fock.ProductSpace((spin, fock.FermionFock(4, spinful=True))), SpinParityDecoupling(-1.0, mode="global_sc")),
            (fock.ProductSpace((spin, fock.BosonFock(2, 4))), BosonParityDecoupling(subset=(0,), sector_sign=1.0)),
            (fock.ProductSpace((spin, fock.FermionFock(3))), AndersonParity(sector_sign=1.0)),
            (
                fock.ProductSpace((fock.SpinFock(2, spin=0.5), fock.FermionFock(4))),
                TwoSpinParityDecoupling(s1_x=-1.0, s2_z=-1.0),
            ),
        ):
            ket = rng.normal(size=space.dim) + 1j * rng.normal(size=space.dim)
            ket = jnp.asarray(ket / np.linalg.norm(ket))
            rotated = fock.apply_transformation(U, ket, space)
            np.testing.assert_allclose(jnp.linalg.norm(rotated), 1.0, atol=1e-13)
            assert jnp.linalg.norm(rotated - ket) > 0.1
            np.testing.assert_allclose(fock.apply_transformation(U, rotated, space, dagger=True), ket, atol=1e-12)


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


def test_krylov_solvers_match_dense_diagonalization():
    """Lowest states and time steps of a Hubbard ring from Krylov spaces; fidelities of pure and mixed states."""
    with jax.enable_x64():
        rng = np.random.default_rng(707)
        # 4-site Hubbard (2 dn, 2 up): dim = 36
        ss = SpinSectorSpace.create(4, 2, 2)
        lat = PeriodicLattice.chain(4)
        H_hub = Hubbard(lat.hopping_matrix(t=1.0), 3.0)
        op_m = fock.compile_operator(H_hub, ss, mode="matvec")

        e0_d, psi0_d = fock.ground_state(op_m, k=1, dense_threshold=1024)
        e0_k, psi0_k = fock.ground_state(op_m, k=1, dense_threshold=0)
        np.testing.assert_allclose(e0_k, e0_d, atol=1e-11)
        np.testing.assert_allclose(fock.fidelity(psi0_k, psi0_d), 1.0, atol=1e-11)

        # k=3 lowest eigenvalues, matrix-free vs eigh
        ek_d, vk_d = fock.ground_state(op_m, k=3, dense_threshold=1024)
        ek_k, vk_k = fock.ground_state(op_m, k=3, dense_threshold=0)
        np.testing.assert_allclose(ek_k, ek_d, atol=1e-10)
        # Check orthonormality of the matrix-free eigenvectors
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


def test_fermionic_partial_trace_of_separated_modes():
    """Reduced states of modes (0, 2) keep the exchange signs of operators that cross mode 1."""
    with jax.enable_x64():
        sp_f4 = fock.FermionFock(4)
        fg = FermionGaussian.ground_state_bdg(jnp.asarray(_random_bdg(np.random.default_rng(707), 4)[2]))
        psi4 = fock.state_vector(fg, sp_f4)

        keep_A = (0, 2)
        keep_B = (1, 3)
        rho_A = fock.partial_trace(psi4, sp_f4, keep_A)
        rho_B = fock.partial_trace(psi4, sp_f4, keep_B)
        rho_A_from_rho = fock.partial_trace(jnp.outer(psi4, psi4.conj()), sp_f4, keep_A)
        np.testing.assert_allclose(rho_A, rho_A_from_rho, atol=1e-13)

        # Exact operator agreement Tr(rho_A O_A) == <psi|O_full|psi> for c_0† c_2 and c_0 c_2
        c4, cd4 = sp_f4.fermion_ops()
        sp_f2 = fock.FermionFock(2)
        c2, cd2 = sp_f2.fermion_ops()
        np.testing.assert_allclose(
            fock.expect(cd2[0] @ c2[1], rho_A), fock.expect(cd4[0] @ c4[2], psi4), atol=1e-12
        )
        np.testing.assert_allclose(
            fock.expect(c2[0] @ c2[1], rho_A), fock.expect(c4[0] @ c4[2], psi4), atol=1e-12
        )
        with pytest.raises(ValueError, match="out of range"):  # before it allocates 2^40 amplitudes
            fock.partial_trace(jnp.ones(40), fock.FermionFock(40, 1), (40,))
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


def test_signed_site_permutations_on_spin_sectors():
    """The signs of the two one-species minors multiply, also for an empty species."""
    with jax.enable_x64():
        p = np.array([[1, 0, 3, 2], [1, 2, 3, 0]])
        for dn, up in ((2, 2), (0, 3), (2, 1)):
            space = ng.vqs.SpinSectorSpace.create(4, dn, up)
            images, signs = space.site_permutations(p)
            for perm, image, sign in zip(p, images, signs, strict=True):
                unitary = np.eye(4)[:, perm]

                def lift(occ):
                    ids = np.stack([np.flatnonzero(row) for row in np.asarray(occ)])
                    return np.linalg.det(unitary[ids[:, None, :, None], ids[None, :, None, :]])

                exact = np.kron(lift(space.occ_dn), lift(space.occ_up))
                np.testing.assert_array_equal(np.eye(space.dim)[:, image] * sign, exact)
                np.testing.assert_array_equal(space.site_permutations(perm), (image, sign))
        with pytest.raises(ValueError, match="permutation"):
            space.site_permutations([2, 3, 0, 0])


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


def test_normal_sector_density_lifts_probabilities_and_coherences():
    with jax.enable_x64():
        U = jnp.linalg.qr(jax.random.normal(
            jax.random.PRNGKey(117), (4, 4), dtype=jnp.complex128
        ))[0]
        full = fock.FermionFock(4)
        for p in (jnp.array([.13, .33, .71, .90]), jnp.array([1., 0., 0., 1.])):
            C = (U.conj() * p) @ U.T
            rho = fock.density_matrix(ng.vqs.FermionGaussian.from_density(C), full)
            total = 0.0
            for k in range(5):
                space = fock.FermionFock(4, k)
                rows = np.asarray([
                    int(np.flatnonzero(np.all(np.asarray(full.occupations) == x, axis=1))[0])
                    for x in np.asarray(space.occupations)
                ])
                block = fock.normal_sector_density(C, space)
                np.testing.assert_allclose(block, np.asarray(rho)[np.ix_(rows, rows)], atol=1e-12)
                total += jnp.trace(block)
            np.testing.assert_allclose(total, 1, atol=1e-13)
        with pytest.raises(ValueError):
            fock.normal_sector_density(C, full)




def test_normal_sector_density_derivative_at_equal_occupations():
    """For two modes the one-particle block is C.T - det(C) I."""
    with jax.enable_x64():
        space = fock.FermionFock(2, 1)
        eye = jnp.eye(2)
        dC = jnp.array([[.4, .2+.1j], [.2-.1j, .7]])
        weight = jnp.array([[.8, .2+.6j], [.2-.6j, -.3]])

        def block(c):
            return fock.normal_sector_density(c, space)

        for p in (0., .5, 1.):
            C = (p * eye).astype(dC.dtype)
            expected = dC.T - p * jnp.trace(dC) * eye
            _, tangent = jax.jvp(block, (C,), (dC,))
            np.testing.assert_allclose(tangent, expected, rtol=0., atol=1e-14)
            slope = jax.grad(lambda t: jnp.vdot(weight, block(C + t * dC)).real)(0.)
            np.testing.assert_allclose(slope, jnp.vdot(weight, expected).real, atol=1e-14)


def test_normal_sector_density_derivative_in_rotated_shells():
    """Replacing columns of I-R by columns of R gives the sector minors."""
    with jax.enable_x64():
        m = 4
        U, D = [jax.random.normal(jax.random.key(i), (m, m), dtype=jnp.complex128)
                for i in (27, 55)]
        U = jnp.linalg.qr(U)[0]
        D = (D + D.conj().T) / 2
        C = (U * jnp.array([.0, .35, .35, 1.])) @ U.conj().T
        for k in (0, 2, 4):
            space = fock.FermionFock(m, k)
            occ = list(itertools.combinations(range(m), k))

            def minors(c):
                r = np.asarray(c.T)
                out = np.empty((len(occ), len(occ)), dtype=complex)
                for i, rows in enumerate(occ):
                    for j, cols in enumerate(occ):
                        matrix = np.eye(m) - r
                        matrix[:, rows] = r[:, cols]
                        out[i, j] = np.linalg.det(matrix)
                return out

            val, tangent = jax.jvp(lambda c: fock.normal_sector_density(c, space), (C,), (D,))
            np.testing.assert_allclose(val, minors(C), atol=1e-13)
            step = 1e-5
            difference = (minors(C + step * D) - minors(C - step * D)) / (2 * step)
            np.testing.assert_allclose(tangent, difference, rtol=0., atol=2e-9)


def test_second_quantization_and_independent_occupation_probabilities():
    with jax.enable_x64():
        U, V = [jnp.linalg.qr(jax.random.normal(
            jax.random.PRNGKey(i), (4, 4), dtype=jnp.complex128
        ))[0] for i in (27, 55)]
        space = fock.FermionFock(4)
        A, B = (fock.orbital_lift(x, space) for x in (U,V))
        np.testing.assert_allclose(A.conj().T @ A, np.eye(16), atol=1e-13)
        np.testing.assert_allclose(A @ B, fock.orbital_lift(U @ V, space), atol=1e-13)
        cd = jnp.stack(space.fermion_ops()[1])
        np.testing.assert_allclose(A @ cd @ A.conj().T, jnp.einsum("ji,jab->iab",U,cd),atol=1e-13)
        ps = jnp.array([[.15,.42,.71,.99],[0.,1.,0.,1.]])
        prob = fock.occupation_probabilities(ps,space)
        np.testing.assert_allclose(prob @ space.occupations, ps, atol=1e-14)
        for p,w in zip(ps,prob,strict=True):
            state = ng.vqs.FermionGaussian.from_density((U.conj()*p) @ U.T)
            np.testing.assert_allclose((A*w) @ A.conj().T, fock.density_matrix(state,space), atol=1e-12)


def _random_matrix(key, n):
    return jax.random.normal(key, (n, n), dtype=jnp.complex128) / math.sqrt(n)


def _random_ket(key, dim):
    v = jax.random.normal(key, (dim,), dtype=jnp.complex128)
    return v / jnp.linalg.norm(v)


def _positions(sector, space):
    """Index in `space` of every basis state of `sector`."""
    weights = 1 << np.arange(space.n_modes)
    masks, targets = (np.asarray(s.occupations, dtype=int) @ weights for s in (sector, space))
    order = np.argsort(targets)
    return order[np.searchsorted(targets, masks, sorter=order)]


def test_sparse_orbital_lift_matches_the_dense_one():
    with jax.enable_x64():
        a, b, c = jax.random.split(jax.random.PRNGKey(3), 3)
        blocks = np.zeros((6, 6), dtype=bool)  # orbitals 0, 2, 5 and 1, 4 couple, and 3 is alone
        for block in ([0, 2, 5], [1, 4], [3]):
            blocks[np.ix_(block, block)] = True
        dense, sparse, diagonal = np.ones((6, 6), dtype=bool), blocks, np.eye(6, dtype=bool)
        for space, mask in itertools.product((fock.FermionFock(6), fock.FermionFock(6, 3), fock.FermionFock(6, 0)),
                                             (dense, sparse, diagonal)):
            U, ket = _random_matrix(a, 6) * mask, _random_ket(b, space.dim)
            expected = fock.orbital_lift(U, space) @ ket
            np.testing.assert_allclose(fock.apply_orbital_lift(ket, U, space), expected, atol=1e-13)

        sector, fixed = fock.FermionFock(8, (2, 3)), fock.FermionFock(8, 5)
        U = jax.scipy.linalg.block_diag(_random_matrix(a, 4), _random_matrix(c, 4))
        ket, where = _random_ket(b, sector.dim), _positions(sector, fixed)
        expected = fock.orbital_lift(U, fixed) @ jnp.zeros(fixed.dim, complex).at[where].set(ket)
        lifted = fock.apply_orbital_lift(ket.reshape(sector.local_dims), U, sector)
        np.testing.assert_allclose(lifted.ravel(), expected[where], atol=1e-13)
        with pytest.raises(ValueError, match="definite spin"):
            fock.apply_orbital_lift(ket, _random_matrix(a, 8), sector)

        one = fock.FermionFock(20, 1)  # the whole Fock space of 20 coupled orbitals would not fit in memory
        U, ket = _random_matrix(a, 20), _random_ket(b, 20)
        np.testing.assert_allclose(fock.apply_orbital_lift(ket, U, one) @ one.occupations,
                                   U @ (ket @ one.occupations), atol=1e-13)


def test_exact_ket_pair_correlations():
    with jax.enable_x64():
        n = 4
        sector, full = fock.FermionFock(2 * n, (2, 3)), fock.FermionFock(2 * n)
        ket = _random_ket(jax.random.PRNGKey(5), sector.dim)
        psi = jnp.zeros(full.dim, complex).at[_positions(sector, full)].set(ket)
        c = jnp.stack(full.fermion_ops()[0])
        removed = jnp.einsum("jab,jbc,c->ja", c[:n], c[n:], psi)  # c_down c_up on each site
        state = ExactKet(3.0 * ket.reshape(sector.local_dims), sector.as_spin_sector())
        np.testing.assert_allclose(state.pair_correlations(), removed.conj() @ removed.T, atol=1e-13)
