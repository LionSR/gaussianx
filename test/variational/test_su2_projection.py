"""Tests for continuous SU(2) spin projection and greedy UHF-FED / GHF-FED (arXiv:1408.2567)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from gaussianx.models.hubbard_fed import (
    HubbardFEDSpec,
    fed_projected_observables,
    greedy_fed_hubbard,
    slater_s2_expectation,
)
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
    # matching HubbardFEDSpec.hopping_matrix_np() where h[i, j] = -2t!
    spec = HubbardFEDSpec(Lx=2, Ly=2, n_electrons=n_electrons, t=1.0, U=U)
    h1 = spec.hopping_matrix_np()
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
            np.testing.assert_allclose(slater_s2_expectation(projected), S * (S + 1.0), atol=1e-12)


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
        print("FED", ansatz, np.asarray(result["energies"]) - exact)
        assert -1e-10 <= result["energies"][-1] - exact < 1e-6
        if ansatz == "ghf":
            observables = fed_projected_observables(
                result["orbitals"], result["coeffs"], result["table"], 2, 2, compute_pairing=True
            )
            np.testing.assert_allclose(np.sum(observables["nk"]), 4.0, atol=1e-10)
            np.testing.assert_allclose(observables["S_q"][0, 0], 0.0, atol=1e-10)
