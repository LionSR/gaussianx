"""Matrix product operators and observables of `gaussianx.tn` against exact electrons."""

from copy import replace

import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx import fock, tn
from gaussianx.lattice import open_chain_hopping
from gaussianx.vqs import EffectiveHubbardHamiltonian, ExactKet, SpinSectorSpace

pytest.importorskip("quimb")


def _random_hamiltonian(n_sites: int, rng, *, phases: bool) -> EffectiveHubbardHamiltonian:
    """Complex hopping and interactions between all sites, with density-dependent phases if `phases`."""
    t, V, omega = rng.normal(size=(3, n_sites, n_sites))
    t = t + 1j * rng.normal(size=t.shape)
    return EffectiveHubbardHamiltonian(
        t_mat=jnp.asarray(t + t.conj().T),
        U=jnp.asarray(3.1),
        h_n=jnp.asarray(rng.normal(size=n_sites)),
        V_nn=jnp.asarray(V + V.T),
        const_shift=jnp.asarray(0.4),
        peierls_omega=jnp.asarray(0.2 * (omega - omega.T)) if phases else None,
    )


def _random_ket(space: SpinSectorSpace, rng) -> ExactKet:
    psi = rng.normal(size=space.shape) + 1j * rng.normal(size=space.shape)
    return ExactKet(jnp.asarray(psi / np.linalg.norm(psi)), space)


def _act(H: EffectiveHubbardHamiltonian, ket: ExactKet):
    return fock.compile_operator(H, ket.space, mode="matvec").matvec(ket.psi.ravel()).reshape(ket.space.shape)


@pytest.mark.parametrize(
    "shape, sector, snake, phases",
    [((2, 2), (2, 2), False, False), ((2, 2), (2, 2), True, True), ((2, 4), (3, 3), True, False)],
)
def test_operator_and_observables_of_a_random_state(shape, sector, snake, phases):
    """The operator, its penalty, all correlations and their time derivative, with sites in any order."""
    pytest.importorskip("quspin")
    from gaussianx.ed import QuSpinEDBackend

    n_sites = shape[0] * shape[1]
    order = tn.snake_order_2d(*shape) if snake else tuple(range(n_sites))
    rng = np.random.default_rng(314 + n_sites)
    H = _random_hamiltonian(n_sites, rng, phases=phases)
    ket = _random_ket(SpinSectorSpace.create(n_sites, *sector), rng)
    H_psi = _act(H, ket)
    energy = jnp.vdot(ket.psi, H_psi).real

    mps = tn.exact_ket_to_mps(ket, site_order=order, cutoff=1e-14)
    np.testing.assert_allclose(tn.mps_to_exact_ket(mps, ket.space, site_order=order).psi, ket.psi, atol=1e-13)
    image = tn.exact_ket_to_mps(ExactKet(H_psi, ket.space), site_order=order, cutoff=0.0).to_dense()
    for cutoff in (0.0, 1e-16):
        mpo = tn.build_effective_hubbard_mpo(H, site_order=order, penalty=0.0, mpo_cutoff=cutoff)
        np.testing.assert_allclose(mpo.apply(mps).to_dense(), image, atol=1e-12)

    n_dn, n_up = sector
    shifted = tn.build_effective_hubbard_mpo(H, site_order=order, n_dn=n_dn - 1, n_up=n_up + 1, penalty=17.5)
    np.testing.assert_allclose(tn.mps_expect_mpo(mps, shifted), energy + 2.0 * 17.5, atol=1e-11)

    backend = tn.QuimbMPSBackend(n_sites, *sector, config=tn.QuimbMPSConfig(max_bond=256, site_order=order))
    np.testing.assert_allclose(backend.expect_operator(mps, H), energy, atol=1e-11)
    density = ket.space.occ_dn[:, None, :] + ket.space.occ_up[None, :, :]
    dC = jnp.einsum("ab,abi,abj->ij", 2.0 * jnp.imag(jnp.conj(ket.psi) * H_psi), density, density)
    np.testing.assert_allclose(backend.density_density_time_derivative(mps, H), dC, atol=1e-11)

    exact = QuSpinEDBackend(n_sites, *sector)
    state = exact.sector_state(ket.psi, ket.space.occ_dn, ket.space.occ_up)
    moments, reference = backend.moments(mps), exact.moments(state)
    for name in ("one_rdm_dn", "one_rdm_up", "nn_dd", "nn_uu", "nn_du"):
        np.testing.assert_allclose(getattr(moments, name), getattr(reference, name), atol=1e-12, err_msg=name)
    bonds = [(i, i + 1) for i in range(n_sites - 1)] + [(0, n_sites - 1)]
    reference = exact.pair_correlations(state, bonds=bonds)
    for pairs, expected in zip(backend.pair_correlations(mps, bonds=bonds), reference):
        np.testing.assert_allclose(pairs, expected, atol=1e-12)


def test_truncation_keeps_weak_interactions_next_to_the_penalty():
    """The cutoff is relative to the whole operator, which the penalty for the particle number dominates."""
    n_sites = 8
    distance = np.abs(np.subtract.outer(np.arange(n_sites), np.arange(n_sites)))
    H = EffectiveHubbardHamiltonian.from_hopping(open_chain_hopping(n_sites), U=2.0)
    H = replace(H, V_nn=jnp.asarray(1e-3 * np.exp(-0.5 * distance**2)))
    ket = _random_ket(SpinSectorSpace.create(n_sites, 2, 2), np.random.default_rng(1))
    mps = tn.exact_ket_to_mps(ket, cutoff=1e-14)
    mpo = tn.build_effective_hubbard_mpo(H, n_dn=2, n_up=2, penalty=20.0)
    np.testing.assert_allclose(tn.mps_expect_mpo(mps, mpo), jnp.vdot(ket.psi, _act(H, ket)).real, atol=1e-9)


@pytest.mark.parametrize("is_complex", [False, True])
def test_random_mps_is_normalized_on_long_chains(is_complex):
    """Unscaled Gaussian site tensors overflow the norm past about 500 sites; the state must stay finite and unit."""
    mps = tn.random_mps([2, 3] * 600, bond_dim=16, is_complex=is_complex, seed=5)
    assert all(np.isfinite(t.data).all() for t in mps)
    assert abs(mps.norm() - 1.0) < 1e-12
