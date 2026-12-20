"""Tests for continuous SU(2) spin projection and greedy UHF-FED / GHF-FED (arXiv:1408.2567)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx import fock
from gaussianx.lattice import space_group_irrep
from gaussianx.models.hubbard_fed import HubbardFEDSpec, fed_projected_observables, greedy_fed_hubbard
from gaussianx.operator import contraction, fermion_quadratic_word, fermion_spin_exchange_word
from gaussianx.quadrature import exact_su2_grid
from gaussianx.vqs import SlaterKet, SpinSlater, project_su2_spin
import pytest


def _total_spin_squared(projected):
    r"""$\langle \mathbf{S}^2 \rangle = \sum_{ij} \mathbf{S}_i \cdot \mathbf{S}_j$ of a projected $2N$-mode determinant."""
    n_sites = projected.reference.n_modes // 2
    return float(contraction.evaluate(fermion_spin_exchange_word(2.0 * jnp.ones((n_sites, n_sites))), projected))


def _exact_2x2_hubbard_ed(U: float, n_electrons: int = 4) -> float:
    """Exact ground-state energy of 2x2 periodic Hubbard (t=1) in S_z = 0 sector."""
    from itertools import combinations

    N = 4
    k = n_electrons // 2
    spin_states = [sum(1 << i for i in c) for c in combinations(range(N), k)]
    n_sp = len(spin_states)
    idx_map = {s: i for i, s in enumerate(spin_states)}

    # 2x2 periodic square lattice: each nearest-neighbor bond appears twice in sum_{x,y} (since +1 and -1 wrap to same site),
    # matching HubbardFEDSpec.hopping_matrix() where h[i, j] = -2t!
    spec = HubbardFEDSpec(Lx=2, Ly=2, n_electrons=n_electrons, t=1.0, U=U)
    h1 = np.asarray(spec.hopping_matrix())
    H_sp = np.zeros((n_sp, n_sp), dtype=np.float64)
    for col, st in enumerate(spin_states):
        for i in range(N):
            for j in range(N):
                if abs(h1[i, j]) < 1e-14 or i == j:
                    continue
                if ((st >> j) & 1) and not ((st >> i) & 1):
                    lo, hi = min(i, j), max(i, j)
                    between = bin(st & (((1 << hi) - 1) ^ ((1 << (lo + 1)) - 1))).count("1")
                    sgn = -1.0 if (between % 2) else 1.0
                    dst = st ^ (1 << i) ^ (1 << j)
                    H_sp[idx_map[dst], col] += sgn * h1[i, j]

    H_tot = np.kron(H_sp, np.eye(n_sp)) + np.kron(np.eye(n_sp), H_sp)
    # Double occupancy U sum_i n_{i,dn} n_{i,up}
    diag_U = np.zeros(n_sp * n_sp, dtype=np.float64)
    for a, s_dn in enumerate(spin_states):
        for b, s_up in enumerate(spin_states):
            diag_U[a * n_sp + b] = U * bin(s_dn & s_up).count("1")
    H_tot += np.diag(diag_U)
    return float(np.linalg.eigvalsh(H_tot)[0])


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
            np.testing.assert_allclose(_total_spin_squared(projected), S * (S + 1.0), atol=1e-12)


def test_spin_projector_components_match_exact_diagonalization():
    r"""$\hat P^S_{MK}$ takes the $S^z = K$ component of a spinor determinant to $S^z = M$, with its phase."""
    with jax.enable_x64():
        space = fock.FermionFock(4, 2)  # two sites, two electrons, down orbitals first
        one = np.eye(2)

        def dense(h_spin):
            return np.asarray(fock.to_dense(fermion_quadratic_word(jnp.asarray(np.kron(h_spin, one))), space))

        Sz = dense(np.diag([-0.5, 0.5]))
        Sx = dense(np.array([[0.0, 0.5], [0.5, 0.0]]))
        Sy = dense(np.array([[0.0, 0.5j], [-0.5j, 0.0]]))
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
            np.testing.assert_allclose(image, exact, atol=1e-13)


@pytest.mark.parametrize("ansatz", ["uhf", "ghf"])
def test_projected_determinants_solve_the_hubbard_plaquette(ansatz):
    """Two projected determinants in the B1 singlet sector reach the exact energy, and their structure factors obey sum rules."""
    with jax.enable_x64():
        spec = HubbardFEDSpec(Lx=2, Ly=2, n_electrons=4, t=1.0, U=8.0)
        exact = _exact_2x2_hubbard_ed(U=8.0, n_electrons=4)
        quadrature = {"n_beta": 6} if ansatz == "uhf" else {"n_beta": 5, "n_alpha": 5, "n_gamma": 5}
        result = greedy_fed_hubbard(
            spec, n_det=2, ansatz=ansatz, S=0.0, M=0.0, irrep="B1", max_opt_iter=60, seed=1, **quadrature
        )
        assert -1e-10 <= result["energies"][-1] - exact < 1e-6
        if ansatz == "ghf":
            observables = fed_projected_observables(
                result["orbitals"], result["coeffs"], result["projector"], 2, 2, compute_pairing=True
            )
            np.testing.assert_allclose(np.sum(observables["nk"]), 4.0, atol=1e-10)
            np.testing.assert_allclose(observables["S_q"][0, 0], 0.0, atol=1e-10)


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


def test_greedy_fed_resumes_from_fixed_determinants(monkeypatch):
    """Resuming from the first saved determinant reproduces the energies; each step reports convergence and monotonicity."""
    from gaussianx.models import hubbard_fed

    with jax.enable_x64():
        spec = HubbardFEDSpec(Lx=2, Ly=2, n_electrons=4, t=1.0, U=4.0)
        kwargs = dict(n_det=2, ansatz="uhf", irrep="B1", max_opt_iter=20, seed=5)
        saved = []
        full = greedy_fed_hubbard(spec, **kwargs, on_step=lambda U, E, its, ok: saved.append(U))
        assert full["converged"].all() and full["monotone"].all() and (full["iterations"] < 20).all() and len(saved) == 2
        resumed = greedy_fed_hubbard(spec, **kwargs, fixed=saved[0])
        np.testing.assert_allclose(resumed["energies"], full["energies"], rtol=0, atol=1e-12)
        assert resumed["iterations"][0] == -1 and not resumed["converged"][0] and resumed["converged"][1]
        assert resumed["monotone"].all()

        # When a coarse overlap cut raises the energy and no tighter cut is available, `monotone` flags the step False.
        monkeypatch.setattr(hubbard_fed, "_GEP_RTOL", 0.9999)
        monkeypatch.setattr(hubbard_fed, "_GEP_RTOL_TIGHTER", ())
        rng = np.random.default_rng(11)
        u_hi_dn, _ = np.linalg.qr(rng.normal(size=(4, 2)))
        u_hi_up, _ = np.linalg.qr(rng.normal(size=(4, 2)))
        u_hi = np.zeros((8, 4), dtype=np.complex128)
        u_hi[:4, :2], u_hi[4:, 2:] = u_hi_dn, u_hi_up
        fixed_pair = np.stack([np.asarray(full["orbitals"][0]), u_hi], axis=0)
        non_mono = greedy_fed_hubbard(spec, n_det=2, ansatz="uhf", irrep="B1", fixed=fixed_pair)
        assert non_mono["energies"][1] > non_mono["energies"][0] + 1e-6
        assert list(non_mono["monotone"]) == [True, False]
