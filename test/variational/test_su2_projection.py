"""Tests for continuous SU(2) spin projection and greedy UHF-FED / GHF-FED (arXiv:1408.2567)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx.models.hubbard_fed import (
    HubbardFEDSpec,
    exact_su2_grid,
    fed_projected_observables,
    greedy_fed_hubbard,
    slater_s2_expectation,
)
from gaussianx.operator.contraction import evaluate
from gaussianx.vqs import SlaterKet, SpinSlater, project_su2_spin, space_group_irrep
import pytest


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


def test_exact_su2_grid_projects_ghf_onto_singlet():
    """The default grid gives <S^2> = 0 for a GHF singlet projection; one alpha point fewer does not."""
    with jax.enable_x64():
        rng = np.random.default_rng(3)
        n_sites, n_el = 4, 4
        Z = rng.normal(size=(2 * n_sites, n_el)) + 1j * rng.normal(size=(2 * n_sites, n_el))
        ghf = SlaterKet(orbitals=jnp.asarray(np.linalg.qr(Z)[0]))
        n_alpha, n_beta = exact_su2_grid(n_sites, n_el)
        assert (n_alpha, n_beta) == (3, 2)
        exact = project_su2_spin(ghf, S=0.0, M=0.0, n_beta=n_beta, n_alpha=n_alpha, n_gamma=n_alpha)
        coarse = project_su2_spin(ghf, S=0.0, M=0.0, n_beta=n_beta, n_alpha=n_alpha - 1, n_gamma=n_alpha - 1)
        assert abs(slater_s2_expectation(exact)) < 1e-12
        assert abs(slater_s2_expectation(coarse)) > 1e-3


def test_greedy_fed_resumes_from_fixed_determinants():
    """Resuming from the first determinant of a run reproduces its energies and checkpoints every step."""
    with jax.enable_x64():
        spec = HubbardFEDSpec(Lx=2, Ly=2, n_electrons=4, t=1.0, U=4.0)
        kwargs = dict(n_det=2, ansatz="uhf", irrep="B1", max_opt_iter=20, seed=5)
        saved = []
        full = greedy_fed_hubbard(spec, **kwargs, on_step=lambda U, E, its, ok: saved.append((U, E)))
        assert [len(E) for _, E in saved] == [1, 2]
        assert full["converged"].all() and (full["iterations"] < 20).all()
        resumed = greedy_fed_hubbard(spec, **kwargs, fixed=saved[0][0])
        np.testing.assert_allclose(resumed["energies"], full["energies"], rtol=0, atol=1e-12)
        assert resumed["iterations"][0] == -1 and resumed["iterations"][1] == full["iterations"][1]
        assert not resumed["converged"][0] and resumed["converged"][1]


@pytest.mark.slow
def test_su2_projection_exact_s2_on_uhf_and_ghf():
    """Verify continuous SU(2) spin projection gives <S^2> = S(S+1) to machine precision."""
    with jax.enable_x64():
        rng = np.random.default_rng(7)
        N = 4
        # Spin-broken UHF determinant (N=4, 2 dn + 2 up -> M=0)
        Ud, _ = np.linalg.qr(rng.normal(size=(N, 2)))
        Uu, _ = np.linalg.qr(rng.normal(size=(N, 2)))
        uhf = SpinSlater(down=jnp.asarray(Ud), up=jnp.asarray(Uu))

        # S=0 singlet and S=1 triplet projections
        proj_s0 = project_su2_spin(uhf, S=0.0, M=0.0, n_beta=6)
        proj_s1 = project_su2_spin(uhf, S=1.0, M=0.0, n_beta=6)
        assert abs(slater_s2_expectation(proj_s0) - 0.0) < 1e-12
        assert abs(slater_s2_expectation(proj_s1) - 2.0) < 1e-12

        # General non-collinear complex GHF determinant (2N=8, Ne=4)
        Z = rng.normal(size=(2 * N, 4)) + 1j * rng.normal(size=(2 * N, 4))
        Ug, _ = np.linalg.qr(Z)
        ghf = SlaterKet(orbitals=jnp.asarray(Ug))
        proj_ghf_s0 = project_su2_spin(ghf, S=0.0, M=0.0, n_beta=6, n_alpha=6, n_gamma=6)
        proj_ghf_s1 = project_su2_spin(ghf, S=1.0, M=0.0, n_beta=6, n_alpha=6, n_gamma=6)
        assert abs(slater_s2_expectation(proj_ghf_s0) - 0.0) < 1e-12
        assert abs(slater_s2_expectation(proj_ghf_s1) - 2.0) < 1e-12

        # Also compose with 2x2 space-group A1 irrep
        perms, pw = space_group_irrep(2, 2, irrep="A1")
        proj_comb = project_su2_spin(uhf, S=0.0, M=0.0, n_beta=6, perms=perms, perm_weights=pw)
        assert abs(slater_s2_expectation(proj_comb) - 0.0) < 1e-12
        # Verify evaluate(H, proj_comb) works cleanly
        spec = HubbardFEDSpec(Lx=2, Ly=2, n_electrons=4, t=1.0, U=4.0)
        e_val = float(jnp.real(evaluate(spec.as_spinorbital_operator(), proj_comb)))
        assert np.isfinite(e_val)


@pytest.mark.slow
def test_greedy_fed_matches_exact_2x2_hubbard_ed():
    """Verify greedy SU(2)-projected UHF-FED and GHF-FED match exact 2x2 Hubbard ED."""
    with jax.enable_x64():
        spec = HubbardFEDSpec(Lx=2, Ly=2, n_electrons=4, t=1.0, U=8.0)
        e_ed = _exact_2x2_hubbard_ed(U=8.0, n_electrons=4)

        # On half-filled 2x2 periodic Hubbard (N=4, Ne=4), the ground state is a ^1B_1 singlet (d_{x^2-y^2})!
        res_uhf = greedy_fed_hubbard(
            spec, n_det=3, ansatz="uhf", S=0.0, M=0.0, irrep="B1", n_beta=6, max_opt_iter=60, seed=0
        )
        # Variational principle + tight accuracy
        assert res_uhf["energies"][-1] >= e_ed - 1e-10
        assert res_uhf["energies"][-1] - e_ed < 1e-3

        res_ghf = greedy_fed_hubbard(
            spec,
            n_det=2,
            ansatz="ghf",
            S=0.0,
            M=0.0,
            irrep="B1",
            n_beta=5,
            n_alpha=5,
            n_gamma=5,
            max_opt_iter=60,
            seed=1,
        )
        assert res_ghf["energies"][-1] >= e_ed - 1e-10
        assert res_ghf["energies"][-1] - e_ed < 1e-4

        # Check projected observables sum rules: sum n(k) = Ne, S(q=0) = 0 for singlet!
        obs = fed_projected_observables(
            res_ghf["orbitals"], res_ghf["coeffs"], res_ghf["table"], 2, 2, compute_pairing=True
        )
        assert abs(float(np.sum(obs["nk"])) - 4.0) < 1e-10
        assert abs(float(obs["S_q"][0, 0])) < 1e-6
