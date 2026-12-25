"""Electrons and phonons with matrix product states: ground states and evolution against exact electrons."""

from copy import replace

import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx import fock, tn
from gaussianx.ed import QuSpinEDBackend
from gaussianx.lattice import PeriodicLattice, rectangular_hopping
from gaussianx.models.ngsed import (
    evolve_td_ngsed,
    ngsed_observables,
    solve_ngsed_ground,
    solve_ngsmps_realspace_ground,
)
from gaussianx.vqs import EffectiveHubbardHamiltonian, ExactKet, SpinSectorSpace

pytest.importorskip("quimb")
pytest.importorskip("quspin")


def test_ground_state_with_a_flux():
    """The momentum-space solver finds the same state with both backends for a complex hopping."""
    lat = PeriodicLattice.square(2, 2)
    model = dict(U=2.5, omega=2.0, g=1.2, A_vec=jnp.array([0.23, -0.17]))
    config = tn.QuimbMPSConfig(max_bond=32, cutoff=1e-13, max_sweeps=14, dmrg_tol=1e-12, local_eig_tol=1e-11)
    observables = {}
    for backend in (QuSpinEDBackend(4, 2, 2), tn.QuimbMPSBackend(4, 2, 2, config=config)):
        state = solve_ngsed_ground(lat, 2, 2, tol=1e-11, backend=backend, **model).checked().value
        observables[type(backend)] = ngsed_observables(lat, state, backend=backend, **model)
    exact, mps = observables.values()
    np.testing.assert_allclose(mps["E"], exact["E"], atol=1e-10)
    for key in ("N_pi", "S_pi", "n_d", "m_z2", "n_ph", "P_s", "P_d", "E_kin"):
        np.testing.assert_allclose(mps[key], exact[key], atol=1e-8, err_msg=key)
    var_dn, var_up = backend.number_variance(state.matter_state)
    assert var_dn + var_up < 1e-12


def test_inhomogeneous_ladder():
    """The real-space solver finds the same state with both backends on an open ladder with a potential gradient."""
    shape, n_sites = (4, 2), 8
    hopping = rectangular_hopping(shape) + jnp.diag(jnp.linspace(-0.15, 0.15, n_sites))
    config = tn.QuimbMPSConfig(max_bond=144, dmrg_tol=1e-10, local_eig_tol=1e-8, site_order=tn.snake_order_2d(*shape))
    exact, mps = (
        solve_ngsmps_realspace_ground(hopping, 3.0, 1.3, 2.0, backend, init_W_x=0.3 * jnp.eye(n_sites)).checked().value
        for backend in (QuSpinEDBackend(n_sites, 3, 3), tn.QuimbMPSBackend(n_sites, 3, 3, config=config))
    )
    np.testing.assert_allclose(mps.energy, exact.energy, atol=1e-8)
    np.testing.assert_allclose(mps.moments.density, exact.moments.density, atol=1e-6)
    np.testing.assert_allclose(mps.moments.density_density, exact.moments.density_density, atol=1e-6)
    np.testing.assert_allclose(mps.weyl.W_x, exact.weyl.W_x, atol=1e-6)
    np.testing.assert_allclose(mps.bosons.Delta_R, exact.bosons.Delta_R, atol=1e-6)
    assert np.ptp(mps.moments.density) > 0.01


def test_time_steps_match_fock():
    """One step in real and in imaginary time with a flux and interactions between all sites."""
    rng = np.random.default_rng(8)
    space = SpinSectorSpace.create(4, 2, 2)
    V = rng.normal(size=(4, 4))
    H = EffectiveHubbardHamiltonian.from_hopping(
        PeriodicLattice.square(2, 2).hopping_matrix(A_vec=jnp.array([0.3, -0.2])), U=4.0
    )
    H = replace(H, V_nn=jnp.asarray(V + V.T))
    psi = rng.normal(size=space.shape) + 1j * rng.normal(size=space.shape)
    ket = ExactKet(jnp.asarray(psi / np.linalg.norm(psi)), space)
    backend = tn.QuimbMPSBackend(4, 2, 2, config=tn.QuimbMPSConfig(max_bond=32, tdvp_cutoff=1e-13, tdvp_krylov_m=20))
    start = tn.exact_ket_to_mps(ket, cutoff=1e-14)
    for step, imag in ((backend.step_real_time, True), (backend.step_imag_time, False)):
        exact = fock.expm_step(fock.compile_operator(H, space), ket.psi.ravel(), 0.05, imag=imag)
        moved, moments = step(start, H, 0.05)
        np.testing.assert_allclose(
            tn.mps_to_exact_ket(moved, space).psi.ravel(), exact / jnp.linalg.norm(exact), atol=1e-11
        )
        np.testing.assert_allclose(jnp.trace(moments.one_rdm), 4.0, atol=1e-11)


def test_quench_with_both_backends():
    """After a quench of the coupling, both backends follow the same time steps."""

    class Stepped(QuSpinEDBackend):
        """Without `sector_matrices`, `evolve_td_ngsed` steps this backend from Python too."""

        @property
        def sector_matrices(self):
            raise AttributeError("sector_matrices")

    lat, model = PeriodicLattice.square(2, 2), dict(U=4.0, omega=2.0, g=1.2)
    exact = Stepped(4, 2, 2)
    config = tn.QuimbMPSConfig(max_bond=32, cutoff=1e-13, tdvp_cutoff=1e-13, tdvp_krylov_m=20, penalty=60.0)
    start = solve_ngsed_ground(lat, 2, 2, U=4.0, omega=2.0, g=0.0, backend=exact).checked().value
    hubbard = EffectiveHubbardHamiltonian.from_hopping(lat.hopping_matrix(), U=4.0)
    space = SpinSectorSpace.create(4, 2, 2)
    _, psi = fock.ground_state(fock.compile_operator(hubbard, space))
    mps = tn.exact_ket_to_mps(ExactKet(psi.reshape(space.shape), space), cutoff=1e-14)

    def evolve(backend, start):
        def observe(_, state):
            values = ngsed_observables(lat, state, backend=backend, **model)
            return jnp.stack([values[key] for key in ("E", "N_pi", "S_pi", "P_d", "n_ph")])

        final, _, values = evolve_td_ngsed(
            lat, start, backend=backend, dt=0.05, n_steps=8, stride=2, observe=observe, **model
        )
        return final, values

    final, values = evolve(tn.QuimbMPSBackend(4, 2, 2, config=config), replace(start, matter_state=mps))
    reference, expected = evolve(exact, start)
    np.testing.assert_allclose(values, expected, atol=1e-9)
    for name in ("u_q", "v_q", "Gamma_q", "Delta_R0"):
        np.testing.assert_allclose(getattr(final, name), getattr(reference, name), atol=1e-9, err_msg=name)
    np.testing.assert_allclose(jnp.linalg.det(final.Gamma_q), 1.0, atol=1e-12)
    assert jnp.max(jnp.abs(final.u_q)) > 0.05
