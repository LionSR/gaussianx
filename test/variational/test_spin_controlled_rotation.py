"""Slater determinants in the Fock basis, the spin-controlled rotation, and energies of the Hubbard model."""

import copy
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import unitary_group

from gaussianx import fock, operator, vqs
from gaussianx.gaussian import canonical, fock_slater
from gaussianx.observable.fock_estimators import enumerate_fock_support
from gaussianx.operator import fock_hubbard
from gaussianx.operator.fock_hubbard.sampling import unwrap_fock_state
from gaussianx.transformations import SpinControlledRotation


# ---------------------------------------------------------------------------
# States, Hamiltonians, and exact values in a small sector
# ---------------------------------------------------------------------------


def _sector_grid(n_sites, n_dn, n_up, *, pairs=False):
    """All (down, up) occupied-site tuples of a sector, the down index running slowest, or all pairs of them."""
    return enumerate_fock_support(n_sites, n_dn, n_up, include_labels=pairs)[: 4 if pairs else 2]


@jax.jit
def _density_matrix(state):
    """Elements <s|U rho_0 U^dagger|t> between all configurations of the sector."""
    reference, U, *sector = unwrap_fock_state(state)
    rho = U.collapsed_density_element(reference, *_sector_grid(*sector, pairs=True))
    return rho.reshape(math.isqrt(rho.size), -1)


def _dense_hubbard(H, n_dn, n_up):
    return fock.to_dense(H, fock.FermionFock(2 * len(H.hopping), n_particles=(n_dn, n_up)))


def _dense_energy(H, state):
    """Tr(rho H) from the density matrix and the Hamiltonian of the whole sector."""
    return jnp.trace(_density_matrix(state) @ _dense_hubbard(H, *unwrap_fock_state(state)[3:])).real


def _random_rotation(rng, L=4):
    """Complex linear control with a constant generator and number-dependent phases."""
    B = 0.5 * (rng.normal(size=(L + 1, L, L)) + 1j * rng.normal(size=(L + 1, L, L)))
    return SpinControlledRotation(
        B_k=jnp.asarray(B[:L]),
        B_0=jnp.asarray(B[L]),
        chi_1=jnp.asarray(0.5 * rng.normal(size=L)),
        chi_0=jnp.asarray(0.42),
    )


def _random_thermal(rng, n_dn, n_up):
    return vqs.CanonicalSpinSlater(
        V_dn=jnp.asarray(unitary_group.rvs(4, random_state=rng)),
        V_up=jnp.asarray(unitary_group.rvs(4, random_state=rng)),
        x_dn=jnp.array([-1.3, -0.2, 0.6, 1.4]),
        x_up=jnp.array([-0.9, 0.1, 0.5, 1.7]),
        n_dn=n_dn,
        n_up=n_up,
    )


def _peierls_hubbard(phi):
    """Four-site ring with nearest and diagonal complex hops, so that Jordan-Wigner signs matter."""
    nearest, diagonal = -jnp.exp(1j * phi), -0.5 * jnp.exp(-0.5j * phi)
    h = jnp.diag(jnp.array([0.2, -0.3, 0.5, -0.1], dtype=jnp.complex128))
    ring = [(i, (i + 1) % 4, nearest) for i in range(4)]
    for i, j, t in (*ring, (0, 2, diagonal), (1, 3, diagonal)):
        h = h.at[i, j].add(t).at[j, i].add(jnp.conj(t))
    return operator.Hubbard(h, jnp.array([2.5, 3.0, 1.8, 2.2]))


# ---------------------------------------------------------------------------
# Slater amplitudes in the Fock basis and their sampler
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n_occ", [0, 2, 5])
def test_slater_fock_amplitudes(n_occ):
    """Amplitudes are the minors of the orbital matrix, and the sign-logarithm form agrees with them."""
    W = unitary_group.rvs(5, random_state=1701)[:, :n_occ]
    sites = fock_slater.sector_indices(5, n_occ)
    amplitudes = fock_slater.slater_fock_amplitude(W, sites)
    signs, logabs = fock_slater.slater_fock_log_amplitude(W, sites)
    assert_allclose(amplitudes, np.linalg.det(W[sites]) if n_occ else 1.0, atol=1e-13)
    assert_allclose(signs * jnp.exp(logabs), amplitudes, atol=1e-13)


def test_slater_amplitude_gradient_at_a_node():
    """Where the occupied rows are linearly dependent the amplitude is zero, and its gradient is the cofactor matrix."""
    W = jnp.array([[1.0, 2.0, 0.5], [2.0, 4.0, 1.0], [-0.3, 0.7, 1.1], [0.4, -0.2, 0.9]])
    value, gradient = jax.value_and_grad(fock_slater.slater_fock_amplitude)(W, jnp.array([0, 1, 2]))
    a, b, c = np.asarray(W[:3])
    assert_allclose(value, 0.0, atol=1e-14)
    assert_allclose(gradient[:3], [np.cross(b, c), np.cross(c, a), np.cross(a, b)], atol=1e-12)
    assert_allclose(gradient[3], 0.0, atol=0.0)


def test_slater_fock_sampler():
    """Samples are ascending site tuples drawn with the Born probabilities that the sampler reports."""
    U = jnp.asarray(unitary_group.rvs(5, random_state=1701))
    empty = fock_slater.sample_slater_fock(jax.random.key(0), U[:, :0], n_samples=16)
    assert empty.sorted_indices.shape == (16, 0)
    full = fock_slater.sample_slater_fock(jax.random.key(1), U, n_samples=16)
    assert jnp.all(full.sorted_indices == jnp.arange(5))
    assert_allclose(jnp.stack([empty.log_prob, full.log_prob]), 0.0, atol=1e-12)

    W, n_samples = U[:, :3], 6_000
    draws = jax.jit(lambda key: fock_slater.sample_slater_fock(key, W, n_samples=n_samples))(jax.random.key(20))
    sites = fock_slater.sector_indices(5, 3)
    probabilities = jnp.abs(fock_slater.slater_fock_amplitude(W, sites)) ** 2
    which = jnp.all(draws.sorted_indices[:, None] == sites, axis=-1)
    assert jnp.all(jnp.sum(which, axis=-1) == 1)
    assert_allclose(draws.log_prob, jnp.log(probabilities)[jnp.argmax(which, axis=-1)], atol=1e-12)
    assert_allclose(jnp.mean(which, axis=0), probabilities, atol=0.025)


# ---------------------------------------------------------------------------
# Unitarity, entropy, and solvable limits
# ---------------------------------------------------------------------------


def test_rotation_matrices_are_unitary():
    """Each control configuration selects a unitary."""
    controls = jnp.array([[0, 0, 0, 0], [1, 0, 1, 0], [0, 1, 1, 0], [1, 1, 1, 1]])
    layer = _random_rotation(np.random.default_rng(1702))
    for U in (layer, SpinControlledRotation.conditional_permutation(4)):
        rotations = U.rotation_matrix(controls)
        assert_allclose(rotations.conj().mT @ rotations, np.broadcast_to(np.eye(4), (4, 4, 4)), atol=1e-13)


def test_thermal_density_matrix_keeps_its_spectrum():
    """U maps the 24 eigenstates to an orthonormal set, and the collapsed density matrix is their thermal mixture."""
    rng = np.random.default_rng(1702)
    reference, U = _random_thermal(rng, 2, 1), _random_rotation(rng)
    psi = jax.jit(U.amplitude)(reference, *_sector_grid(4, 2, 1, pairs=True)).reshape(24, 24)
    assert_allclose(psi.conj().T @ psi, jnp.eye(24), atol=1e-13)

    log_p = 0.0
    for sites, x, n in zip(_sector_grid(4, 2, 1), (reference.x_dn, reference.x_up), (2, 1), strict=True):
        log_p += -(fock_slater.indices_to_bits(sites, 4) @ x) - canonical.canonical_log_partition(x, n)
    state = vqs.NonGaussian(reference, U)
    assert_allclose(_density_matrix(state), (psi * jnp.exp(log_p)) @ psi.conj().T, atol=1e-13)
    assert_allclose(state.entropy(), -jnp.sum(jnp.exp(log_p) * log_p), atol=1e-12)


@pytest.mark.parametrize("n_sites, n_dn, n_up", [(1, 0, 1), (11, 6, 8)])
def test_conditional_permutation_solves_the_atomic_limit(n_sites, n_dn, n_up):
    """The conditional permutation gives the exact doublon number on every sample, and the exact free energy."""
    eye = jnp.eye(n_sites)
    U = SpinControlledRotation.conditional_permutation(n_sites)
    doublons = operator.Hubbard(jnp.zeros((n_sites, n_sites)), 1.0)

    @jax.jit
    def evaluate(beta_U):
        x_up = jnp.where(jnp.arange(n_sites) < n_dn, beta_U, 0.0)
        reference = vqs.CanonicalSpinSlater(
            V_dn=eye, V_up=eye, x_dn=jnp.zeros(n_sites), x_up=x_up, n_dn=n_dn, n_up=n_up
        )
        state = vqs.NonGaussian(reference, U)
        draws = U.sample_joint(jax.random.key(1), reference, n_samples=16)
        return fock_hubbard.down_marginal_energy(doublons, state, draws.bits_dn), state.entropy()

    for beta_U in (-3.5, 1.7):
        exact = canonical.atomic_hubbard_canonical(n_sites, n_dn, n_up, beta_U)
        by_sample, entropy = evaluate(beta_U)
        assert_allclose(by_sample, jnp.full(16, exact.doublons), rtol=1e-12, atol=1e-12)
        assert_allclose(entropy, exact.entropy, rtol=1e-12, atol=1e-12)
        assert_allclose(beta_U * exact.doublons - entropy, exact.free_energy_beta, rtol=1e-12, atol=1e-12)


def test_conditional_permutation_with_trainable_rotation():
    """The composed mode applies exp(A(d)) P(d), and the enumerated energy and its derivative are exact."""
    rng = np.random.default_rng(1706)
    L = 4
    controls = jnp.array([[0, 0, 1, 1], [1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0]])
    permutation = SpinControlledRotation.conditional_permutation(L).rotation_matrix(controls)
    zero = SpinControlledRotation.zero(L, mode="conditional_permutation", dtype=jnp.float64)
    assert_allclose(zero.rotation_matrix(controls), permutation, atol=1e-14)

    real = jnp.asarray(0.2 * rng.normal(size=(L + 1, L, L)))
    for B in (real, real + 0.1j * jnp.asarray(rng.normal(size=real.shape))):
        linear, composed = (
            SpinControlledRotation(B_k=B[:L], B_0=B[L], mode=mode).rotation_matrix(controls)
            for mode in ("linear", "conditional_permutation")
        )
        assert_allclose(composed, linear @ permutation, atol=1e-13)
        assert_allclose(composed.conj().mT @ composed, np.broadcast_to(np.eye(L), (4, L, L)), atol=1e-13)

    H, reference = _peierls_hubbard(0.25), _random_thermal(rng, 2, 2)
    direction = jnp.asarray(rng.normal(size=real.shape))

    def state(theta):
        B = real + theta * direction
        return vqs.NonGaussian(
            reference, SpinControlledRotation(B_k=B[:L], B_0=B[L], mode="conditional_permutation")
        )

    value, slope = jax.jit(jax.value_and_grad(lambda theta: fock_hubbard.enumerated_energy(H, state(theta))))(0.0)
    assert_allclose(value, _dense_energy(H, state(0.0)), atol=1e-12)
    step = 1e-4
    difference = (_dense_energy(H, state(step)) - _dense_energy(H, state(-step))) / (2.0 * step)
    assert_allclose(slope, difference, rtol=1e-6)


def test_canonical_spin_slater_atomic_mott_and_free_energy():
    """CanonicalSpinSlater.atomic_mott and fock_hubbard.atomic_mott_reference match dense Fock traces."""
    L = 4
    # Nonzero complex Peierls hopping, site-dependent diagonal potential, and site-dependent U_i.
    base = _peierls_hubbard(0.4)
    onsite = jnp.array([-0.7, 0.3, -0.2, 0.9])
    U_sites = jnp.array([5.0, 7.0, 9.0, 11.0])
    H = operator.Hubbard(base.hopping + jnp.diag(onsite), U_sites)

    for n_dn, n_up in ((2, 2), (2, 1), (0, 2)):
        for T in (0.7, 2.3):
            ref, mott_F = fock_hubbard.atomic_mott_reference(H, n_dn, n_up, T)
            direct = vqs.CanonicalSpinSlater.atomic_mott(
                L, n_dn, n_up, float(jnp.mean(U_sites)) / T, dtype=jnp.float64
            )
            assert_allclose(ref.V_dn, jnp.eye(L), atol=1e-15)
            assert_allclose(ref.V_up, jnp.eye(L), atol=1e-15)
            assert_allclose(jnp.mean(ref.x_dn), 0.0, atol=1e-15)
            assert_allclose(jnp.mean(ref.x_up), 0.0, atol=1e-15)
            assert_allclose(ref.x_up, direct.x_up, atol=1e-14)

            state = vqs.NonGaussian(ref, SpinControlledRotation.conditional_permutation(L))
            energy = _dense_energy(H, state)
            assert_allclose(jax.jit(fock_hubbard.enumerated_energy)(H, state), energy, atol=1e-12)
            assert_allclose(energy - T * state.entropy(), mott_F, atol=1e-12)

    # Attractive interaction and smooth jit/grad w.r.t. temperature T.
    H_attr = operator.Hubbard(base.hopping, -3.5)
    f_of_T = jax.jit(lambda temp: fock_hubbard.atomic_mott_reference(H_attr, 2, 2, temp)[1])
    T0, eps = 1.25, 1e-6
    g_ad = float(jax.grad(f_of_T)(T0))
    g_fd = float((f_of_T(T0 + eps) - f_of_T(T0 - eps)) / (2.0 * eps))
    assert_allclose(g_ad, g_fd, rtol=1e-6, atol=1e-7)


def test_select_spin_controlled_chart():
    """Variational chart selection picks 'linear' at weak coupling and 'conditional_permutation' at strong coupling."""
    T = 1.0
    H_weak = operator.Hubbard.square((2, 2), U=2.0, t=1.0, pbc=False)
    gauss_weak = vqs.CanonicalSpinSlater.thermal_fermi_sea(H_weak.hopping, n_dn=2, n_up=2, beta=1.0 / T)
    sel_weak = fock_hubbard.select_spin_controlled_chart(H_weak, gauss_weak, T, chart="auto")
    assert sel_weak.mode == "linear"
    assert sel_weak.reference is gauss_weak
    assert sel_weak.mott_free_energy is not None
    assert float(sel_weak.gaussian_free_energy) < float(sel_weak.mott_free_energy)

    H_strong = operator.Hubbard.square((2, 2), U=12.0, t=1.0, pbc=False)
    gauss_strong = vqs.CanonicalSpinSlater.thermal_fermi_sea(H_strong.hopping, n_dn=2, n_up=2, beta=1.0 / T)
    sel_strong = fock_hubbard.select_spin_controlled_chart(H_strong, gauss_strong, T, chart="auto")
    assert sel_strong.mode == "conditional_permutation"
    assert sel_strong.mott_free_energy is not None
    assert float(sel_strong.mott_free_energy) < float(sel_strong.gaussian_free_energy)
    mott_state = vqs.NonGaussian(
        sel_strong.reference, SpinControlledRotation.conditional_permutation(4)
    )
    assert_allclose(
        _dense_energy(H_strong, mott_state) - T * mott_state.entropy(),
        sel_strong.mott_free_energy,
        atol=1e-12,
    )

    # Explicit overrides and T = 0 handling.
    assert fock_hubbard.select_spin_controlled_chart(H_strong, gauss_strong, T, chart="linear").mode == "linear"
    assert (
        fock_hubbard.select_spin_controlled_chart(
            H_weak, gauss_weak, T, chart="conditional_permutation"
        ).mode
        == "conditional_permutation"
    )

    _, V0 = jnp.linalg.eigh(H_weak.hopping)
    slater = vqs.SpinSlater(down=V0[:, :2], up=V0[:, :2])
    sel_t0 = fock_hubbard.select_spin_controlled_chart(H_weak, slater, 0.0, chart="auto")
    assert sel_t0.mode == "linear"
    assert sel_t0.reference is slater
    assert sel_t0.mott_free_energy is None
    assert_allclose(sel_t0.gaussian_free_energy, slater.expect(H_weak), atol=1e-13)

    with pytest.raises(ValueError, match="T > 0"):
        fock_hubbard.select_spin_controlled_chart(H_weak, slater, 0.0, chart="conditional_permutation")
    with pytest.raises(ValueError, match="Unknown chart"):
        fock_hubbard.select_spin_controlled_chart(H_weak, gauss_weak, T, chart="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-negative"):
        fock_hubbard.select_spin_controlled_chart(H_weak, gauss_weak, -0.5)


def test_hubbard_dimer():
    """One angle solves the two-site Hubbard model: the local energy is constant, and the thermal limits are exact."""
    t, U, beta = 1.0, 4.0, 1.7
    h = jnp.array([[0.0, -t], [-t, 0.0]])
    H = operator.Hubbard(h, U)
    bonding = jnp.array([[1.0], [1.0]]) / math.sqrt(2.0)
    reference = vqs.SpinSlater(down=bonding, up=bonding)
    downs = jnp.array([[1, 0], [0, 1]])

    @jax.jit
    def energies(alpha):
        state = vqs.NonGaussian(reference, SpinControlledRotation.dimer(alpha))
        marginal = fock_hubbard.down_marginal_energy(H, state, downs).real
        return fock_hubbard.local_energy(H, state, *_sector_grid(2, 1, 1)), marginal

    alpha = 0.5 * math.atan2(4.0 * t, -U)
    ground = 0.5 * (U - math.sqrt(U**2 + 16.0 * t**2))
    for values in energies(alpha):
        assert_allclose(values, jnp.full(values.shape, ground), atol=1e-13)
    slope = jax.jit(jax.grad(lambda a: energies(a)[1][0]))(0.7)
    assert_allclose(slope, -U * math.sin(1.4) - 4.0 * t * math.cos(1.4), atol=1e-13)

    # Free particles (alpha = pi/4) and isolated atoms (alpha = pi/2) at finite temperature
    free = vqs.CanonicalSpinSlater.thermal_fermi_sea(h, n_dn=1, n_up=1, beta=beta)
    hadamard = jnp.array([[1.0, 1.0], [1.0, -1.0]]) / math.sqrt(2.0)
    atoms = vqs.CanonicalSpinSlater(
        V_dn=hadamard, V_up=hadamard, x_dn=jnp.zeros(2), x_up=jnp.array([0.0, beta * U]), n_dn=1, n_up=1
    )
    for hamiltonian, thermal, angle, exact in (
        (operator.Hubbard(h, 0.0), free, 0.25 * math.pi, -2.0 * math.log(2.0 * math.cosh(beta * t))),
        (operator.Hubbard(0.0 * h, U), atoms, 0.5 * math.pi, -math.log(2.0 + 2.0 * math.exp(-beta * U))),
    ):
        state = vqs.NonGaussian(thermal, SpinControlledRotation.dimer(angle))
        energy = fock_hubbard.enumerated_energy(hamiltonian, state)
        assert_allclose(beta * energy - state.entropy(), exact, atol=1e-12)


# ---------------------------------------------------------------------------
# Energies against dense Fock space
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["pure", "dimers", "thermal"])
def test_energies_match_dense_fock(kind):
    """The action of H and the enumerated energy match dense Fock space for complex hops that change the control.

    Two electrons in the bonding orbitals of two dimers never share a dimer, so the energy is needed at zeros of p(d).
    """
    rng = np.random.default_rng(1704)
    H, U, reference = _peierls_hubbard(0.63), _random_rotation(rng), _random_thermal(rng, 2, 2)
    if kind == "pure":
        reference = vqs.SpinSlater(down=reference.V_dn[:, :2], up=reference.V_up[:, :2])
    elif kind == "dimers":
        dimers = jnp.array([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]) / math.sqrt(2.0)
        reference = vqs.SpinSlater(down=dimers, up=dimers)
    state = vqs.NonGaussian(reference, U)

    labels = _sector_grid(4, 2, 2, pairs=kind == "thermal")
    psi, H_psi = (x.reshape(36, -1) for x in jax.jit(fock_hubbard.hamiltonian_action)(H, state, *labels))
    assert_allclose(H_psi, _dense_hubbard(H, 2, 2) @ psi, atol=1e-12)
    assert_allclose(jax.jit(fock_hubbard.enumerated_energy)(H, state), _dense_energy(H, state), atol=1e-12)


@pytest.mark.parametrize(("dtype", "atol"), [(jnp.float64, 1e-12), (jnp.float32, 1e-5)])
def test_thermal_energies_at_low_temperature(dtype, atol):
    """With mode costs of order 10^4 a thermal state has the probabilities and energies of its lowest determinant."""
    rng = np.random.default_rng(1707)
    H, U, thermal = _peierls_hubbard(0.63), _random_rotation(rng), _random_thermal(rng, 2, 2)
    cold = copy.replace(thermal, x_dn=1e4 * thermal.x_dn, x_up=1e4 * thermal.x_up)
    pure = vqs.SpinSlater(down=thermal.V_dn[:, :2], up=thermal.V_up[:, :2])
    downs = fock_slater.indices_to_bits(fock_slater.sector_indices(4, 2), 4)

    @jax.jit
    def densities(reference):
        def convert(x):
            return x.astype(jnp.promote_types(dtype, jnp.complex64) if jnp.iscomplexobj(x) else dtype)

        hamiltonian, state = jax.tree.map(convert, (H, vqs.NonGaussian(reference, U)))
        return fock_hubbard.down_marginal_densities(hamiltonian, state, downs)

    for thermal, exact in zip(densities(cold), densities(pure), strict=True):
        assert thermal.real.dtype == dtype
        assert_allclose(thermal, exact, atol=atol)


def test_relabeling_sites_and_spins():
    """Amplitudes pick up the fermionic permutation sign, and local energies stay unchanged."""
    L = 4
    for occupied, created, removed, sign in (
        ([1, 1, 0, 0], 2, 0, -1), ([1, 0, 0, 1], 2, 0, 1), ([1, 1, 1, 0], 3, 0, 1), ([1, 1, 1, 0], 3, 1, -1)
    ):  # fmt: skip
        assert int(fock_slater.single_hop_sign(jnp.array(occupied), created, removed)) == sign
    # Exchanging the two spin blocks gives (-1)^(n_dn n_up).
    exchange = jnp.roll(jnp.arange(2 * L), L)
    for n_dn, n_up in ((1, 1), (1, 2), (3, 3)):
        occupied = jnp.concatenate([jnp.arange(n_dn), L + jnp.arange(n_up)])
        assert int(fock_slater.relabel_fock_sign(occupied, exchange)) == (-1) ** (n_dn * n_up)

    rng = np.random.default_rng(1705)
    H, U, thermal = _peierls_hubbard(0.63), _random_rotation(rng), _random_thermal(rng, 2, 2)
    down, up = thermal.V_dn[:, :2], thermal.V_up[:, :2]
    new_site = jnp.array([2, 0, 3, 1])
    old = jnp.argsort(new_site)
    H_new = operator.Hubbard(H.hopping[old][:, old], H.U[old])
    U_new = SpinControlledRotation(
        B_k=U.B_k[old][:, old][:, :, old], B_0=U.B_0[old][:, old], chi_1=U.chi_1[old], chi_0=U.chi_0
    )

    @jax.jit
    def evaluate(H, U, down, up, sd, su):
        state = vqs.NonGaussian(vqs.SpinSlater(down=down, up=up), U)
        return U.amplitude(state.reference, sd, su), fock_hubbard.local_energy(H, state, sd, su)

    sd, su = _sector_grid(L, 2, 2)
    amplitude, energy = evaluate(H, U, down, up, sd, su)
    moved = (jnp.sort(new_site[x], axis=-1) for x in (sd, su))
    new_amplitude, new_energy = evaluate(H_new, U_new, down[old], up[old], *moved)
    sign = fock_slater.relabel_fock_sign(sd, new_site) * fock_slater.relabel_fock_sign(su, new_site)
    assert_allclose(new_amplitude, sign * amplitude, atol=1e-13)
    assert_allclose(new_energy, energy, atol=1e-11)


# ---------------------------------------------------------------------------
# Correlations beyond Wick's theorem
# ---------------------------------------------------------------------------


def test_control_and_target_densities_are_correlated():
    """Rotating two up modes when site 0 holds a down electron gives Cov = r (1 - r) (v - u) sin^2(alpha).

    The state has no coherence between these modes, so Wick's theorem would give zero.
    """
    alpha, eye = 0.87, jnp.eye(3)
    B = jnp.zeros((3, 3, 3)).at[0, 2, 1].set(alpha).at[0, 1, 2].set(-alpha)
    U = SpinControlledRotation(B_k=B)
    for n_up in (1, 2):
        reference = vqs.CanonicalSpinSlater(
            V_dn=eye, V_up=eye, x_dn=jnp.array([-0.4, 0.3, 0.9]), x_up=jnp.array([0.2, 1.4, -0.9]), n_dn=1, n_up=n_up
        )
        sd, su = _sector_grid(3, 1, n_up)
        p = jax.jit(U.collapsed_density_element)(reference, sd, su, sd, su).real
        control, target = fock_slater.indices_to_bits(sd, 3)[:, 0], fock_slater.indices_to_bits(su, 3)[:, 1]
        covariance = p @ (control * target) - (p @ control) * (p @ target)
        (r, *_), (_, u, v) = reference.occupations()
        assert covariance > 0.02
        assert_allclose(covariance, r * (1.0 - r) * (v - u) * math.sin(alpha) ** 2, atol=1e-13)


def test_only_the_target_spin_can_bunch():
    """Down densities keep the non-positive covariances of the reference; up electrons can gain Cov = +1/4."""
    rng = np.random.default_rng(1705)
    reference, U = _random_thermal(rng, 2, 2), _random_rotation(rng)
    state = vqs.NonGaussian(reference, U)
    covariance = fock_hubbard.exact_density_correlations_down(state)
    sd, su = _sector_grid(4, 2, 2)
    p = jax.jit(U.collapsed_density_element)(reference, sd, su, sd, su).real
    assert_allclose(covariance, np.cov(fock_slater.indices_to_bits(sd, 4).T, aweights=p, ddof=0), atol=1e-13)
    assert jnp.max(covariance - jnp.diag(jnp.diag(covariance))) <= 1e-15

    # A down electron on site 1 moves the up pair from sites (0, 1) to (2, 3).
    quarter = 0.5 * math.pi * (jnp.eye(4, k=-2) - jnp.eye(4, k=2))
    U = SpinControlledRotation(B_k=jnp.zeros((4, 4, 4)).at[1].set(quarter))
    down = jnp.array([[1.0], [1.0], [0.0], [0.0]]) / math.sqrt(2.0)
    sd, su = _sector_grid(4, 1, 2)
    p = jnp.abs(U.amplitude(vqs.SpinSlater(down=down, up=jnp.eye(4, 2)), sd, su)) ** 2
    up_covariance = np.cov(fock_slater.indices_to_bits(su, 4).T, aweights=p, ddof=0)
    assert_allclose(up_covariance[0, 1], 0.25, atol=1e-13)


@pytest.mark.parametrize("n_dn, n_up", [(2, 0), (0, 2), (0, 0)])
def test_batched_samples_of_an_empty_spin_sector(n_dn, n_up):
    """A batch of samples is evaluated like its rows when one spin species has no particle."""
    rng = np.random.default_rng(11)
    H = _peierls_hubbard(0.4)
    down, up = (jnp.asarray(unitary_group.rvs(4, random_state=rng)[:, :n]) for n in (n_dn, n_up))
    reference = vqs.SpinSlater(down=down, up=up)
    sd, su = _sector_grid(4, n_dn, n_up)
    for evaluate in (fock_hubbard.local_energy, fock_hubbard.hamiltonian_action):
        batched = evaluate(H, reference, sd, su)
        rows = [evaluate(H, reference, sd[i], su[i]) for i in range(len(sd))]
        for got, want in zip(jax.tree.leaves(batched), jax.tree.leaves(jax.tree.map(lambda *x: jnp.stack(x), *rows))):
            assert_allclose(got, want, atol=1e-13)


def test_local_energy_of_a_large_lattice_in_single_precision():
    """An eigenstate of the hopping has one local energy, also where the product of both determinants underflows."""
    L = 256
    with jax.enable_x64(False):
        hopping = jnp.asarray(-np.eye(L, k=1) - np.eye(L, k=-1), dtype=jnp.float32)
        levels, orbitals = jnp.linalg.eigh(hopping)
        filled = orbitals[:, : L // 2]
        state = vqs.SpinSlater(down=filled, up=filled)
        U = SpinControlledRotation(n_sites_static=L)
        s = U.sample_joint(jax.random.key(3), state, 2)
        energy = fock_hubbard.local_energy(operator.Hubbard(hopping, 0.0), state, s.s_dn_idx, s.s_up_idx)
        assert energy.dtype == jnp.float32
        assert_allclose(U.amplitude(state, s.s_dn_idx, s.s_up_idx), 0.0)
        assert_allclose(energy, np.full(2, 2 * levels[: L // 2].sum()), rtol=1e-4)
