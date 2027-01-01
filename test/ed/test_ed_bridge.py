"""QuSpin's matrices and the backend for electrons dressed by phonons against the Fock engine."""

from __future__ import annotations

import copy

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.sparse import csr_matrix, diags

from gaussianx import fock
from gaussianx.ed import (
    QuSpinEDBackend,
    QuSpinEDConfig,
    basis_occupations,
    build_quspin_basis,
    operator_sum_to_quspin_spec,
    plan,
    quspin_ground_state,
    to_quspin_hamiltonian,
)
from gaussianx.lattice import Lattice, PeriodicLattice
from gaussianx.operator import (
    Hubbard,
    OperatorWord,
    QuadraticFermion,
    Schwinger1D,
    SpinHamiltonian,
    boson_quadratic_word,
    factor_word,
    fermion_density_density_word,
    fermion_quadratic_word,
    fermion_spin_exchange_word,
    local_spin_word,
)
from gaussianx.vqs.exact_sector import SpinSectorSpace
from gaussianx.vqs.matter_backend import (
    EffectiveHubbardHamiltonian,
    MatterBackend,
)

pytest.importorskip("quspin")


def quspin_matrix(op, **options):
    """Matrix of an operator from QuSpin, with the states in the order and with the signs of `gaussianx.fock`."""
    spec = operator_sum_to_quspin_spec(op, **options)
    basis = build_quspin_basis(spec)
    matrix = to_quspin_hamiltonian(spec, basis=basis, dtype=np.complex128).toarray()
    if spec.kind == "spin":  # QuSpin counts the states of a spin from the lowest projection, `fock` from the highest
        index = basis.Ns - 1 - basis.states.astype(int)
    else:
        occupations = basis_occupations(basis)
        index = occupations @ (1 << np.arange(spec.n_modes))[::-1]
        numbers = [part.sum(axis=1) for part in np.split(occupations, 2 if spec.spinful else 1, axis=1)]
        sign = (-1.0) ** sum(n * (n - 1) // 2 for n in numbers)  # see `basis_occupations`
        matrix = sign[:, None] * matrix * sign
    order = np.argsort(index)
    return matrix[np.ix_(order, order)]


def assert_same_matrix(op, space, **options):
    np.testing.assert_allclose(quspin_matrix(op, **options), fock.to_dense(op, space), rtol=0, atol=1e-13)


def random_matrix(rng, *shape):
    return jnp.asarray(rng.normal(size=shape) + 1j * rng.normal(size=shape))


def test_hubbard_hamiltonians():
    L = 3
    t = PeriodicLattice.chain(L).hopping_matrix(t=1.2, A_vec=jnp.array([0.37]))
    t += jnp.diag(jnp.array([-0.3, 0.25, -0.1]))
    U = jnp.array([2.4, 3.1, 1.7])
    space = fock.FermionFock(2 * L, spinful=True)
    assert_same_matrix(Hubbard(t, U), space)
    H = EffectiveHubbardHamiltonian(
        t_mat=t,
        U=U,
        h_n=jnp.array([0.15, -0.4, 0.22]),
        V_nn=jnp.array([[0.4, -0.25, 0.1], [-0.25, 0.3, 0.2], [0.1, 0.2, -0.15]]),
        const_shift=jnp.asarray(-1.35),
        peierls_omega=jnp.zeros((L, L)),
    )
    assert_same_matrix(H, space)
    omega = jnp.array([[0.0, 0.2, 0.0], [-0.2, 0.0, 0.1], [0.0, -0.1, 0.0]])
    with pytest.raises(NotImplementedError, match="peierls_omega"):
        operator_sum_to_quspin_spec(copy.replace(H, peierls_omega=omega))


def test_quadratic_hamiltonian_with_and_without_spin():
    N, rng = 4, np.random.default_rng(7)
    a, b = random_matrix(rng, N, N), random_matrix(rng, N, N)
    hopping, pairing = (a + a.conj().T) / 2, (b - b.T) / 2
    H = QuadraticFermion(jnp.block([[hopping, pairing], [pairing.conj().T, -hopping.T]]), constant=0.73)
    for spinful in (False, True):
        assert_same_matrix(H, fock.FermionFock(N, spinful=spinful), spinful=spinful)
    assert build_quspin_basis(H, spinful=True, n_particles=(1, 1)).Ns == 4
    with pytest.raises(TypeError, match="n_particles"):
        to_quspin_hamiltonian(H, basis=build_quspin_basis(H), n_particles=2)


def test_sums_of_all_fermionic_words():
    L, rng = 2, np.random.default_rng(19)
    N = 2 * L
    a, b = random_matrix(rng, N, N), random_matrix(rng, N, N)
    H = (
        fermion_quadratic_word((a + a.conj().T) / 2)
        + fermion_quadratic_word(0.3 * (b - b.T), kind="fermion_pairing")
        + fermion_density_density_word(random_matrix(rng, N, N).real, offset=jnp.asarray(rng.normal(size=N)))
        + fermion_density_density_word(jnp.array([[0.6, -0.35], [-0.35, 0.45]]), offset=jnp.array([0.2, -0.5]))
        + OperatorWord(kind="hubbard_onsite", sector="fermion", coeff=jnp.array([1.3, -0.7]))
        + fermion_spin_exchange_word(jnp.array([[0.4, 0.85], [0.85, -0.3]]))
        + OperatorWord(kind="fermion_2body_general", sector="fermion", coeff=random_matrix(rng, N, N, N, N))
        + 0.42
    )
    assert_same_matrix(H, fock.FermionFock(N, spinful=True), spinful=True)
    a = fermion_quadratic_word(a)
    spec = operator_sum_to_quspin_spec(H + factor_word(0, a, sector="fermion"), spinful=True)
    assert spec == operator_sum_to_quspin_spec(H + a, spinful=True)
    chain = Schwinger1D(N=4, eps=jnp.asarray(1.2), mass=jnp.asarray(0.4), g=jnp.asarray(0.9), E0=jnp.asarray(0.35))
    assert_same_matrix(chain, fock.FermionFock(4))


def test_spin_hamiltonians():
    N, rng = 4, np.random.default_rng(31)
    J, h = jnp.asarray(rng.normal(size=(N, N, 3, 3))), jnp.asarray(rng.normal(size=(N, 3)))
    for pauli in (True, False):
        H = SpinHamiltonian((J + J.transpose(1, 0, 3, 2)) / 2, h, pauli=pauli)
        for notation in (None, True, False):  # the operator stays the same, only QuSpin's x, y and z change
            assert_same_matrix(H, fock.SpinFock(N), pauli=notation)
            assert operator_sum_to_quspin_spec(H, pauli=notation).pauli is (pauli if notation is None else notation)
        small = SpinHamiltonian(H.J[:3, :3], h[:3], pauli=pauli)
        assert_same_matrix(small, fock.SpinFock(3, spin=1.0), spin=1.0 + 1e-12)


def test_products_of_spin_matrices():
    rng = np.random.default_rng(5)
    a, b, c, d = random_matrix(rng, 4, 2, 2)
    sites = jnp.array([[2, 0, 2], [1, 3, 0]])  # not in order, and one of them twice
    H = (
        local_spin_word(sites, jnp.array([[a, b, c], [b, d, a]]), jnp.array([0.7 - 0.2j, -0.4 + 0.5j]))
        + local_spin_word(jnp.array([[1]]), jnp.array([[c]]), jnp.array([1.1]))
        + (0.3 - 0.1j)
    )
    assert_same_matrix(H, fock.SpinFock(4), n_sites=4)
    Sz = fock.SpinFock(1, spin=1.0).local_spin_ops(pauli=False)[2]
    with pytest.raises(ValueError, match="all that QuSpin has"):
        operator_sum_to_quspin_spec(local_spin_word(jnp.array([[0]]), (Sz @ Sz)[None, None], jnp.array([0.5])))


def test_operators_that_quspin_does_not_have():
    t = jnp.array([[0.0, -1.0], [-1.0, 0.0]])
    hopping = fermion_quadratic_word(t)
    spin = local_spin_word(jnp.array([[0]]), jnp.diag(jnp.array([1.0, -1.0]))[None, None], jnp.array([1.0]))
    for op, message in (
        (fermion_quadratic_word(t, twist=jnp.array([0.1, -0.2])), "Twisted"),
        (boson_quadratic_word(t), "Unsupported OperatorWord"),
        (hopping + spin, "Mixed"),
    ):
        with pytest.raises(ValueError, match=message):
            operator_sum_to_quspin_spec(op)


def test_sectors_of_a_symmetry_cover_the_space():
    """The levels of all sectors of the translation, reflection or spin inversion are those of the full space."""
    H = SpinHamiltonian.tfim_chain(4, J=1.0, g=0.9)
    levels = np.linalg.eigvalsh(to_quspin_hamiltonian(H).toarray())
    for name, sectors in {"kblock": range(4), "pblock": (1, -1), "zblock": (1, -1)}.items():
        blocks = [np.linalg.eigvalsh(to_quspin_hamiltonian(H, **{name: sector}).toarray()) for sector in sectors]
        assert max(map(len, blocks)) < len(levels), name
        np.testing.assert_allclose(np.sort(np.concatenate(blocks)), levels, rtol=0, atol=1e-12)


def test_live_quspin_backend_matches_fock():
    """`QuSpinEDBackend` matches `gaussianx.fock` on the ground state, its densities, a real-time step and dC/dt."""
    L = 3
    lat = PeriodicLattice.chain(L)
    t_mat = lat.hopping_matrix(t=1.0, A_vec=jnp.array([0.23])) + jnp.diag(
        jnp.array([-0.2, 0.15, 0.05])
    )
    H_eff = EffectiveHubbardHamiltonian(
        t_mat=t_mat,
        U=jnp.array([2.5, 1.8, 3.0]),
        h_n=jnp.array([0.1, -0.3, 0.2]),
        V_nn=jnp.array([[0.3, -0.4, 0.15], [-0.4, 0.2, -0.25], [0.15, -0.25, 0.1]]),
        const_shift=jnp.asarray(-0.75),
    )
    H_quench = copy.replace(H_eff, h_n=jnp.array([-0.5, 0.4, 0.1]))
    # Asymmetric electron counts (n_dn=1, n_up=2) check the order of the spin blocks
    space = SpinSectorSpace.create(L, 1, 2)
    qs_be = QuSpinEDBackend(L, 1, 2, config=QuSpinEDConfig(dense_threshold=4, tol=1e-13))
    assert isinstance(qs_be, MatterBackend)

    def densities(psi):
        p = np.abs(np.asarray(psi).reshape(space.shape)) ** 2
        od, ou = np.asarray(space.occ_dn), np.asarray(space.occ_up)
        p_dn, p_up = p.sum(axis=1), p.sum(axis=0)
        return p_dn @ od + p_up @ ou, ((od * p_dn[:, None]).T @ od, (ou * p_up[:, None]).T @ ou, od.T @ p @ ou)

    def overlap(state, psi):
        ref = qs_be.sector_state(np.asarray(psi).reshape(space.shape), space.occ_dn, space.occ_up).psi
        return abs(np.vdot(ref, state.psi)) / (np.linalg.norm(ref) * np.linalg.norm(state.psi))

    e_fock, psi_fock = fock.ground_state(fock.compile_operator(H_eff, space))
    st_qs, mom_qs = qs_be.solve_ground(H_eff, tol=1e-13)
    np.testing.assert_allclose(mom_qs.energy, e_fock, atol=1e-11)
    np.testing.assert_allclose(overlap(st_qs, psi_fock), 1.0, atol=1e-10)
    n_ref, nn_ref = densities(psi_fock)
    np.testing.assert_allclose(mom_qs.density, n_ref, atol=1e-10)
    for got, ref in zip((mom_qs.nn_dd, mom_qs.nn_uu, mom_qs.nn_du), nn_ref, strict=True):
        np.testing.assert_allclose(got, ref, atol=1e-10)

    # Align the global phase, then quench
    st_ref = qs_be.sector_state(np.asarray(psi_fock).reshape(space.shape), space.occ_dn, space.occ_up)
    H_q = fock.compile_operator(H_quench, space)
    psi_t = fock.expm_step(H_q, psi_fock, 0.35)
    st_qs_t, mom_qs_t = qs_be.step_real_time(st_ref, H_quench, dt=0.35)
    np.testing.assert_allclose(overlap(st_qs_t, psi_t), 1.0, atol=1e-10)
    np.testing.assert_allclose(mom_qs_t.density, densities(psi_t)[0], atol=1e-10)

    # dC/dt against a central difference of the spin-summed <n_i n_j> along the quench
    def nn(psi):
        n_dd, n_uu, n_du = densities(psi)[1]
        return n_dd + n_uu + n_du + n_du.T

    h = 1e-4
    dC_ref = (nn(fock.expm_step(H_q, psi_t, h)) - nn(fock.expm_step(H_q, psi_t, -h))) / (2 * h)
    np.testing.assert_allclose(qs_be.density_density_time_derivative(st_qs_t, H_quench), dC_ref, atol=1e-7)


def test_symmetry_sectors_reproduce_the_full_space():
    """The sectors cover the full space, and the lowest one, here a triplet odd under inversion, has its ground state."""
    N, n = 6, 2
    lat = PeriodicLattice.chain(N)
    q = np.asarray(lat.q_grid)[:, 0]
    wave = np.exp(1j * np.outer(q, lat.coords[:, 0]))
    V = jnp.asarray(np.real(wave.conj().T @ np.diag(1.1 * np.cos(q) - 1.1) @ wave) / N)
    H = EffectiveHubbardHamiltonian(
        t_mat=lat.hopping_matrix(1.0), U=jnp.asarray(5.0), h_n=jnp.full(N, -0.3), V_nn=V, const_shift=jnp.asarray(1.7)
    )
    sectors = plan(H, lattice=lat, n_particles=(n, n))
    by_sector = QuSpinEDBackend(N, n, n, sectors=sectors)
    full = QuSpinEDBackend(N, n, n)

    def spectrum(backend, sector):
        matrix = backend.sector_operators(sector).matrix(H)
        return np.repeat(np.linalg.eigvalsh(matrix.toarray()), sector.multiplicity)

    union = np.sort(np.concatenate([spectrum(by_sector, s) for s in sectors]))
    np.testing.assert_allclose(union, spectrum(full, full.sectors[0]), atol=1e-11)
    np.testing.assert_allclose(by_sector.lowest_levels(H), union[:2] + float(H.const_shift), atol=1e-10)
    # two electrons of one spin and one of the other: the ground states at k and -k are degenerate
    for sectors_3 in (None, plan(H, lattice=lat, n_particles=(1, 2))):
        e0, e1 = QuSpinEDBackend(N, 1, 2, sectors=sectors_3).lowest_levels(H)
        np.testing.assert_allclose(e0, e1, atol=1e-10)

    state, mom = by_sector.solve_ground(H)
    state_full, mom_full = full.solve_ground(H)
    assert state.sector.name == "k=(0)pi p=- S odd" and not state.degenerate
    assert by_sector.total_spin(state) == full.total_spin(state_full) == 1.0
    assert len(state.energies) == len(sectors)
    np.testing.assert_allclose(mom.energy, mom_full.energy, atol=1e-11)
    hops = np.asarray(H.t_mat) != 0  # kinetic energy
    np.testing.assert_allclose(np.asarray(mom.one_rdm)[hops], np.asarray(mom_full.one_rdm)[hops], atol=1e-10)
    for a, b in ((mom.density_density, mom_full.density_density), (mom.spin_spin, mom_full.spin_spin)):
        np.testing.assert_allclose(lat.real_to_momentum_corr(a), lat.real_to_momentum_corr(b), atol=1e-10)
    bonds = [(i, (i + 1) % N) for i in range(N)]
    for a, b in zip(
        by_sector.pair_correlations(state, bonds), full.pair_correlations(state_full, bonds), strict=True
    ):
        np.testing.assert_allclose(a, b, atol=1e-10)

    with pytest.raises(ValueError, match="symmetry that the hopping lacks"):
        by_sector.solve_ground(copy.replace(H, t_mat=lat.hopping_matrix(1.0, A_vec=jnp.array([0.2]))))


def test_heisenberg_dimer_in_a_rotated_field():
    dimer = Lattice.rectangular((2,), pbc=False)
    for field in ((0.5, 0, 0), (0.3, 0.4, 0)):
        H = SpinHamiltonian.from_lattice(
            dimer, J_xy=0.8, J_zz=0.8, h=field, pauli=False
        )
        # Triplet energies -J/4 - m |h| and an unchanged singlet at 3J/4.
        levels = np.linalg.eigvalsh(to_quspin_hamiltonian(H).toarray())
        np.testing.assert_allclose(levels, [-0.7, -0.2, 0.3, 0.6], rtol=0, atol=1e-14)


def test_live_quspin_hubbard_and_spin_match_fock():
    """Live QuSpin integration test (with symmetry blocks) matching `gaussianx.fock` to < 1e-10."""
    H_hub = Hubbard(PeriodicLattice.chain(4).hopping_matrix(t=1.0), U=3.0)
    e_ref, _ = fock.ground_state(
        fock.compile_operator(H_hub, fock.FermionFock(8, (2, 2)))
    )
    # The half-filled four-site ring is an open shell: its ground state has momentum pi (kblock=2).
    sectors = [quspin_ground_state(H_hub, n_particles=(2, 2), kblock=k)[0] for k in range(4)]
    assert int(np.argmin(sectors)) == 2
    np.testing.assert_allclose(sectors[2], e_ref, atol=1e-10)

    H_tfim = SpinHamiltonian.tfim_chain(4, J=1.0, g=0.9)
    e_s_ref, _ = fock.ground_state(fock.compile_operator(H_tfim, fock.SpinFock(4)))
    e_s_qs, _ = quspin_ground_state(H_tfim, kblock=0, pblock=1, zblock=1)
    np.testing.assert_allclose(e_s_qs, e_s_ref, atol=1e-10)
    with jax.enable_x64(False):  # the result does not pass through single precision
        np.testing.assert_allclose(quspin_ground_state(H_tfim)[0], e_s_ref, atol=1e-10)


def test_lowest_states_of_a_degenerate_level_are_orthonormal():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(50, 50)) + 1j * rng.normal(size=(50, 50))
    H = csr_matrix(np.kron(a + a.conj().T, np.eye(2)))  # every level is twofold degenerate
    energies, states = quspin_ground_state(H, k=4)
    np.testing.assert_allclose(states.conj().T @ states, np.eye(4), atol=1e-12)
    np.testing.assert_allclose(H @ states, states * energies, atol=1e-8)


def test_nearly_degenerate_levels_at_zero_energy():
    """ARPACK loses a level of energy zero, and 40 Krylov vectors do not resolve these levels in 3,000 restarts."""
    levels = np.linspace(0.0, 1.0, 600) ** 3.25  # the lowest two differ by 1e-9
    H = diags(levels).tocsr()
    energy, state = quspin_ground_state(H, tol=1e-12)
    np.testing.assert_allclose([energy, state[0] ** 2], [0.0, 1.0], atol=1e-4)
    second, _ = quspin_ground_state(H, tol=1e-12, below=state)
    np.testing.assert_allclose([energy, second], levels[:2], rtol=0, atol=1e-11)


def test_sector_state_keeps_the_energy_of_an_exact_ket():
    """Reordering into the QuSpin basis keeps every relative sign: all-to-all complex hopping gives the same energy."""
    from gaussianx.ed import QuSpinEDBackend
    from gaussianx.vqs import EffectiveHubbardHamiltonian, SpinSectorSpace

    rng = np.random.default_rng(3)
    for n, n_dn, n_up in [(4, 2, 1), (5, 3, 2), (6, 3, 3)]:
        a = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
        v = rng.normal(size=(n, n))
        v = v + v.T - 2 * np.diag(np.diag(v))
        H = EffectiveHubbardHamiltonian(
            t_mat=jnp.asarray(a + a.conj().T),
            U=jnp.asarray(2.3),
            h_n=jnp.asarray(rng.normal(size=n)),
            V_nn=jnp.asarray(v),
            const_shift=jnp.asarray(0.0),
        )
        space = SpinSectorSpace.create(n, n_dn, n_up)
        psi = rng.normal(size=space.shape) + 1j * rng.normal(size=space.shape)
        psi /= np.linalg.norm(psi)
        H_psi = space.hubbard_holstein_matvec(H.t_mat, U=H.U, h_n=H.h_n, V_nn=H.V_nn)(jnp.asarray(psi))
        backend = QuSpinEDBackend(n, n_dn, n_up)
        state = backend.sector_state(psi, space.occ_dn, space.occ_up)
        np.testing.assert_allclose(backend.expect_operator(state, H), np.vdot(psi, H_psi).real, atol=1e-12)

    small = SpinSectorSpace.create(4, 2, 1)
    with pytest.raises(ValueError, match="do not span"):
        QuSpinEDBackend(4, 2, 1).sector_state(np.ones((2, 4)), small.occ_dn[:2], small.occ_up)
