"""Spin and space-group projection of determinants, and greedy sums of them for the Hubbard model (arXiv:1408.2567)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from numpy.testing import assert_allclose
import pytest

from gaussianx import fock
from gaussianx.lattice import PeriodicLattice, space_group_irrep
from gaussianx.models import hubbard_fed
from gaussianx.models.hubbard_fed import (
    HubbardFEDSpec,
    fed_intrinsic_densities,
    fed_projected_observables,
    greedy_fed_hubbard,
)
from gaussianx.operator import contraction, fermion_quadratic_word, fermion_spin_exchange_word
from gaussianx.quadrature import exact_su2_grid
from gaussianx.vqs import (
    GaussianSum,
    SlaterKet,
    SpinSlater,
    SymmetryProjectedState,
    SymmetryProjector,
    project_su2_spin,
)

SPIN = 0.5 * np.array([[[0, 1], [1, 0]], [[0, 1j], [-1j, 0]], [[-1, 0], [0, 1]]])  # x, y, z in the order down, up


def _total_spin_squared(projected):
    r"""$\langle \mathbf{S}^2 \rangle = \sum_{ij} \mathbf{S}_i \cdot \mathbf{S}_j$ of a projected $2N$-mode determinant."""
    n_sites = projected.reference.n_modes // 2
    return float(contraction.evaluate(fermion_spin_exchange_word(2.0 * jnp.ones((n_sites, n_sites))), projected))


def _dense(matrix, space, kind="fermion_hopping"):
    return np.asarray(fock.to_dense(fermion_quadratic_word(jnp.asarray(matrix, dtype=complex), kind=kind), space))


@pytest.mark.parametrize("reference", ["uhf", "uhf_space_group", "ghf"])
def test_projected_determinants_have_exact_total_spin(reference):
    """Singlet and triplet projections of broken-symmetry determinants have <S^2> = S (S + 1)."""
    with jax.enable_x64():
        rng = np.random.default_rng(7)
        N, quadrature = 4, {"n_beta": 6}
        if reference == "ghf":
            orbitals, _ = np.linalg.qr(rng.normal(size=(2 * N, 4)) + 1j * rng.normal(size=(2 * N, 4)))
            state = SlaterKet(orbitals=jnp.asarray(orbitals))
            quadrature |= {"n_alpha": 6, "n_gamma": 6}
        else:
            down, up = (jnp.asarray(np.linalg.qr(rng.normal(size=(N, 2)))[0]) for _ in range(2))
            state = SpinSlater(down=down, up=up)
        if reference == "uhf_space_group":
            quadrature["perms"], quadrature["perm_weights"] = space_group_irrep(2, 2, irrep="A1")
        for S in (0.0, 1.0):
            projected = project_su2_spin(state, S=S, M=0.0, **quadrature)
            assert_allclose(_total_spin_squared(projected), S * (S + 1.0), atol=1e-12)


def test_spin_projector_components_match_exact_diagonalization():
    r"""$\hat P^S_{MK}$ takes the $S^z = K$ component of a spinor determinant to $S^z = M$, with its phase."""
    with jax.enable_x64():
        space = fock.FermionFock(4, 2)  # two sites, two electrons, down orbitals first
        Sx, Sy, Sz = (_dense(np.kron(s, np.eye(2)), space) for s in SPIN)
        lower = Sx - 1j * Sy
        w, v = np.linalg.eigh(Sx @ Sx + Sy @ Sy + Sz @ Sz + 10.0 * Sz)
        triplet_up = v[:, np.isclose(w, 12.0)]  # S = 1, S^z = 1
        P_11 = triplet_up @ triplet_up.conj().T

        rng = np.random.default_rng(3)
        U, _ = np.linalg.qr(rng.normal(size=(4, 2)) + 1j * rng.normal(size=(4, 2)))
        ket = SlaterKet(orbitals=jnp.asarray(U))
        psi = np.asarray(fock.state_vector(ket, space))
        for M, exact in ((1.0, P_11 @ psi), (0.0, lower @ P_11 @ psi / np.sqrt(2.0))):
            proj = project_su2_spin(ket, S=1.0, M=M, K=1.0, n_beta=4)
            image = fock.state_vector(proj, space, normalize=False)
            assert np.linalg.norm(exact) > 0.1
            assert_allclose(image, exact, atol=1e-13)


def test_exact_su2_grid_projects_ghf_onto_singlet():
    """The exact grid, also the default, gives <S^2> = 0 for a GHF singlet projection; one alpha point fewer does not."""
    with jax.enable_x64():
        rng = np.random.default_rng(3)
        Z = rng.normal(size=(8, 4)) + 1j * rng.normal(size=(8, 4))
        ghf = SlaterKet(orbitals=jnp.asarray(np.linalg.qr(Z)[0]))
        n_alpha, n_beta = exact_su2_grid(4, 4)
        assert (n_alpha, n_beta) == (3, 2)
        for n, ok in ((n_alpha, True), (n_alpha - 1, False)):
            s2 = _total_spin_squared(project_su2_spin(ghf, S=0.0, M=0.0, n_beta=n_beta, n_alpha=n, n_gamma=n))
            assert (abs(s2) < 1e-12) == ok
        assert abs(_total_spin_squared(project_su2_spin(ghf, S=0.0, M=0.0))) < 1e-12


@pytest.mark.parametrize("ansatz, irrep", [("ghf", "A1"), ("uhf", "B1")])
def test_projected_observables_match_fock_space(ansatz, irrep):
    """Momentum distribution, spin, charge and pair correlations of two random projected determinants on 2 x 2 sites."""
    with jax.enable_x64():
        rng = np.random.default_rng(1)
        spec, N, Ne = HubbardFEDSpec(2, 2, 4), 4, 4
        if ansatz == "ghf":
            orbitals = np.linalg.qr(rng.normal(size=(2, 2 * N, Ne)) + 1j * rng.normal(size=(2, 2 * N, Ne)))[0]
        else:
            blocks = np.linalg.qr(rng.normal(size=(2, 2, N, Ne // 2)))[0]
            orbitals = np.stack([jax.scipy.linalg.block_diag(*pair) for pair in blocks]).astype(complex)
        state = GaussianSum(jnp.asarray(rng.normal(size=2) + 1j * rng.normal(size=2)), SlaterKet(jnp.asarray(orbitals)))
        perms, characters = space_group_irrep(2, 2, irrep=irrep)
        n_alpha, n_beta = exact_su2_grid(N, Ne)

        def projector(n):
            return SymmetryProjector.su2(N, n_beta=n_beta, n_alpha=n, n_gamma=n, perms=perms, perm_weights=characters)

        observables = fed_projected_observables(spec, state, projector(n_alpha if ansatz == "ghf" else 1), chunk_size=7)

        space, full = fock.FermionFock(2 * N), projector(n_alpha)
        psi = sum(
            c * np.asarray(fock.state_vector(SymmetryProjectedState(ket, full.images(ket), full.weights), space))
            for c, ket in zip(np.asarray(state.coeffs), map(state.branch, range(2)))
        )
        psi /= np.linalg.norm(psi)
        rho = np.array([[np.vdot(psi, _dense(np.outer(a, b), space) @ psi) for b in np.eye(8)] for a in np.eye(8)])
        two_more = np.asarray(space.occupations).sum(axis=1) == Ne + 2
        for m in np.ndindex(2, 2):
            wave = np.exp(1j * np.pi * (np.stack(np.divmod(np.arange(N), 2), axis=1) @ m))
            density, *spins = (_dense(np.kron(s, np.diag(wave)), space) @ psi for s in (np.eye(2), *SPIN))
            plane = np.kron(np.eye(2), np.outer(wave, wave.conj()))
            assert_allclose(observables["nk"][m], np.sum(plane * rho).real / N, atol=1e-12)
            assert_allclose(observables["S_q"][m], 4 / 3 * np.linalg.norm(spins) ** 2 / N, atol=1e-12)
            background = Ne**2 / N if m == (0, 0) else 0.0
            assert_allclose(observables["D_q"][m], np.linalg.norm(density) ** 2 / N - background, atol=1e-12)
            for name, signs in (("M2s", [1, 1, 1, 1]), ("M2d", [1, 1, -1, -1])):
                # sum_i e^{iqr_i} Delta_i^dag = sum_{ij} (e^{iqr_i} + e^{iqr_j}) A_ij c_{j,dn}^dag c_{i,up}^dag
                A = -np.asarray(spec.lattice.hopping_matrix(jnp.array(signs)))
                pairs = np.kron([[0, 1], [0, 0]], (wave[:, None] + wave) * A)
                pairs = pairs - pairs.T
                total = np.linalg.norm((_dense(pairs, space, "fermion_pairing") @ psi)[two_more]) ** 2 / N
                hole = np.eye(2 * N) - rho.T
                wick = 0.5 * np.sum(pairs.conj() * (hole @ pairs @ hole.T)).real / N
                assert_allclose(observables[f"{name}_q"][m], total, atol=1e-11)
                assert_allclose(observables[f"{name}_vc_q"][m], total - wick, atol=1e-11)


def test_intrinsic_densities_of_a_spinor_determinant():
    """Two electrons with spins along x and z on two of three sites."""
    U = np.zeros((6, 2), dtype=complex)
    U[[0, 3], 0], U[4, 1] = np.sqrt(0.5), 1.0  # (down, up) = (1, 1) / sqrt(2) on site 0, up on site 1
    spin, charge = fed_intrinsic_densities(U)
    assert_allclose(spin, [0.25, 0.0, 0.0], atol=1e-15)
    assert_allclose(charge, [0.0, 0.0, 1.0], atol=1e-15)


def test_lattice_of_width_one_is_a_ring():
    with jax.enable_x64():
        ring = PeriodicLattice.chain(4).hopping_matrix()
        assert_allclose(HubbardFEDSpec(Lx=4, Ly=1, n_electrons=2).hopping_matrix(), ring, atol=0)


@pytest.mark.parametrize("ansatz", ["uhf", "ghf"])
def test_projected_determinants_solve_the_hubbard_plaquette(ansatz):
    """Two projected determinants in the B1 singlet sector reach the exact energy."""
    with jax.enable_x64():
        spec = HubbardFEDSpec(Lx=2, Ly=2, n_electrons=4, U=8.0)
        exact, _ = fock.ground_state(fock.compile_operator(spec.hamiltonian(), fock.FermionFock(8, (2, 2))))
        result = greedy_fed_hubbard(spec, n_det=2, ansatz=ansatz, irrep="B1", max_opt_iter=60, seed=1)
        assert -1e-10 <= result.energies[-1] - float(exact) < 1e-6


def test_greedy_fed_refuses_a_vanishing_projection():
    """Two electrons with parallel spins on 2 x 2 sites cannot have momentum zero."""
    with jax.enable_x64(), pytest.raises(FloatingPointError):
        greedy_fed_hubbard(HubbardFEDSpec(Lx=2, Ly=2, n_electrons=2), n_det=1, S=1.0, M=1.0, irrep="B1")


def test_greedy_fed_resumes_from_fixed_determinants(monkeypatch):
    """Resuming from the first saved determinant reproduces the energies; each step reports convergence and monotonicity."""
    with jax.enable_x64():
        spec = HubbardFEDSpec(Lx=2, Ly=2, n_electrons=4)
        options = dict(n_det=2, irrep="B1", max_opt_iter=20, seed=5)
        saved = []
        full = greedy_fed_hubbard(spec, **options, on_step=saved.append)
        assert full.converged.all() and full.monotone.all() and (full.iterations < 20).all() and len(saved) == 2
        first = saved[0].state.branches.orbitals
        resumed = greedy_fed_hubbard(spec, **options, fixed=first)
        assert_allclose(resumed.energies, full.energies, rtol=0, atol=1e-12)
        assert resumed.iterations[0] == -1 and list(resumed.converged) == [False, True]
        assert resumed.monotone.all()

        # When a coarse overlap cut raises the energy and no tighter cut is available, `monotone` flags the step.
        monkeypatch.setattr(hubbard_fed, "_CUT", 0.9999)
        monkeypatch.setattr(hubbard_fed, "_TIGHTER_CUTS", ())
        blocks = np.linalg.qr(np.random.default_rng(11).normal(size=(2, 4, 2)))[0]
        fixed = np.concatenate([first, jax.scipy.linalg.block_diag(*blocks)[None]])
        coarse = greedy_fed_hubbard(spec, **options, fixed=fixed)
        assert coarse.energies[1] > coarse.energies[0] + 1e-6
        assert list(coarse.monotone) == [True, False]
