"""Thermal Gaussian sampling of the Fermi-Hubbard model against dense Fock-space references."""

import jax
import jax.numpy as jnp
import numpy as np
import scipy.linalg as sla

from gaussianx.lattice import PeriodicLattice
from gaussianx.models import hubbard_beyond_mf as hbm
from gaussianx.models.hubbard_beyond_mf import (
    HubbardThermalSpec,
    hubbard_energy_and_mf,
    hubbard_spin_correlations,
    igasampling_hubbard,
    minimal_image_distance_sq,
    product_state_1rdm,
    subspace_sample,
    subspace_sampling_hubbard,
    tdvp_imag_time_hubbard,
)


def _fock(spec):
    """Dense annihilators (down block first), Hamiltonian and spin correlators by Jordan-Wigner."""
    L = spec.n_sites
    Z, a = np.diag([1.0, -1.0]), np.array([[0.0, 1.0], [0.0, 0.0]])
    c = []
    for k in range(2 * L):
        m = np.eye(1)
        for q in range(2 * L):
            m = np.kron(m, Z if q < k else (a if q == k else np.eye(2)))
        c.append(m)
    n = [x.T @ x for x in c]
    T = np.asarray(spec.hopping)
    H = sum(T[i, j] * c[i + s].T @ c[j + s] for i in range(L) for j in range(L) for s in (0, L))
    H = H + spec.U * sum(n[i] @ n[i + L] for i in range(L))

    def spin(i):
        sp = c[i + L].T @ c[i]
        return (sp + sp.T) / 2, (sp - sp.T) / 2j, (n[i + L] - n[i]) / 2

    SS = {(i, j): sum(x @ y for x, y in zip(spin(i), spin(j))) for i in range(L) for j in range(L) if i != j}
    return c, H, SS


def _state(c, orbitals):
    psi = np.zeros(c[0].shape[0], dtype=complex)
    psi[0] = 1.0
    for k in range(orbitals.shape[1]):
        psi = sum(orbitals[m, k] * c[m].T for m in range(orbitals.shape[0])) @ psi
    return psi


def _config(L):
    rng = np.random.default_rng(1)
    v = rng.normal(size=(L, 3))
    return jnp.array([1, 2, 0, 1]), jnp.asarray(v / np.linalg.norm(v, axis=1, keepdims=True))


def test_minimal_image_distance_shells():
    assert set(np.unique(minimal_image_distance_sq(PeriodicLattice.square(4, 4)))) == {0, 1, 2, 4, 5, 8}
    assert set(np.unique(minimal_image_distance_sq(PeriodicLattice.tilted_8()))) == {0, 1, 2, 4}


def test_wick_and_tdvp_match_fock_space():
    """Product-state 1-RDM, energy, spin correlations and short-time log-norm against dense Fock space."""
    with jax.enable_x64():
        spec = HubbardThermalSpec(PeriodicLattice.chain(4), U=6.5, n_particles=4)
        hop = jnp.asarray(spec.hopping)
        c, H, SS = _fock(spec)
        occ, spin = _config(4)
        P0 = product_state_1rdm(occ, spin)
        psi0 = _state(c, np.asarray(hbm._orbitals(P0, 4)))
        P_ref = np.array([[psi0.conj() @ c[b].T @ c[a] @ psi0 for b in range(8)] for a in range(8)])
        assert np.abs(np.asarray(P0) - P_ref).max() < 1e-12

        P, log_w = tdvp_imag_time_hubbard(P0, hop, spec.U, tau_final=0.3, n_steps=30)
        P = P[-1]
        assert float(jnp.abs(P @ P - P).max()) < 1e-12
        psi = _state(c, np.asarray(hbm._orbitals(P, 4)))
        E, _ = hubbard_energy_and_mf(P, hop, spec.U)
        assert abs(float(E) - (psi.conj() @ H @ psi).real) < 1e-11
        ss = np.asarray(hubbard_spin_correlations(P))
        assert max(abs(ss[i, j] - (psi.conj() @ SS[i, j] @ psi).real) for i, j in SS) < 1e-12

        # The log-norm agrees with exp(-tau H) through second order in tau, which tests the Fock matrix
        _, log_w = tdvp_imag_time_hubbard(P0, hop, spec.U, tau_final=0.01, n_steps=10)
        phi = sla.expm(-0.01 * H) @ psi0
        assert abs(float(log_w[-1]) - np.log((phi.conj() @ phi).real)) < 1e-7


def test_noninteracting_log_norm_is_exact():
    with jax.enable_x64():
        spec = HubbardThermalSpec(PeriodicLattice.chain(4), U=0.0, n_particles=4)
        occ, spin = _config(4)
        P0 = product_state_1rdm(occ, spin)
        _, log_w = tdvp_imag_time_hubbard(P0, jnp.asarray(spec.hopping), 0.0, tau_final=0.8, n_steps=64)
        orb = np.asarray(hbm._orbitals(P0, 4))
        T2 = np.kron(np.eye(2), np.asarray(spec.hopping))
        exact = np.log(np.linalg.det(orb.conj().T @ sla.expm(-1.6 * T2) @ orb).real)
        assert abs(float(log_w[-1]) - exact) < 1e-7


def test_subspace_sample_matches_projected_fock_space():
    """Weight and observables in exp(-beta H~/2)|Psi> against the Hamiltonian projected in dense Fock space."""
    with jax.enable_x64():
        spec = HubbardThermalSpec(PeriodicLattice.chain(4), U=6.5, n_particles=4)
        c, H, SS = _fock(spec)
        occ, spin = _config(4)
        beta = 2.0
        out = subspace_sample(spec, occ, spin, beta, n_it_steps=10, n_traj=3)
        basis = hbm._subspace_basis(
            occ, spin, jnp.asarray(spec.edges), jnp.asarray(spec.hopping), spec.U, 0.5 * beta, 4, 10, 3
        )
        vecs = np.array([_state(c, np.asarray(b)) for b in basis]).T
        u, s, _ = np.linalg.svd(vecs, full_matrices=False)
        Q = u[:, s > 1e-4 * s[0]]
        assert int(out["dim"]) == Q.shape[1]
        phi = Q @ sla.expm(-0.5 * beta * (Q.conj().T @ H @ Q)) @ (Q.conj().T @ vecs[:, 0])
        norm = (phi.conj() @ phi).real
        assert abs(float(out["log_weight"]) - np.log(norm)) < 1e-7
        assert abs(float(out["energy"]) - (phi.conj() @ H @ phi).real / norm / 4) < 1e-7
        for k, r2 in enumerate(spec.shells):
            ref = np.mean([(phi.conj() @ SS[p] @ phi).real / norm for p in SS if spec.distance_sq[p] == r2])
            assert abs(float(out["spin_corr"][k]) - ref) < 1e-7


def test_samplers_reproduce_exact_ensemble_without_interaction():
    """At U = 0 the Gaussian flow is exact, so both samplers converge to the canonical ensemble."""
    with jax.enable_x64():
        spec = HubbardThermalSpec(PeriodicLattice.chain(4), U=0.0, n_particles=4)
        c, H, SS = _fock(spec)
        number = sum(x.T @ x for x in c)
        sector = np.isclose(np.diag(number), 4.0)
        beta = 1.0
        rho = sla.expm(-beta * H)[np.ix_(sector, sector)]
        rho /= np.trace(rho)
        E_ref = np.trace(rho @ H[np.ix_(sector, sector)]).real / 4
        ss_ref = np.mean([np.trace(rho @ SS[p][np.ix_(sector, sector)]).real for p in SS if spec.distance_sq[p] == 1])

        r = igasampling_hubbard(spec, beta, n_chains=64, n_burnin=100, n_samples=1500, seed=0)
        assert abs(r["energy"] - E_ref) < 5 * r["energy_err"] + 2e-3
        assert abs(r["spin_corr"][0] - ss_ref) < 5 * r["spin_corr_err"][0] + 2e-3
        assert 0.05 < r["accept_rate"] < 0.99

        r = subspace_sampling_hubbard(spec, beta, n_chains=16, n_burnin=50, n_samples=400, seed=0)
        assert abs(r["energy"] - E_ref) < 5 * r["energy_err"] + 2e-3
        assert r["dim"] >= 1.0
