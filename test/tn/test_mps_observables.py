"""`MPSTransfer` correlators on two-dimensional sites against dense state vectors."""

from __future__ import annotations

from functools import reduce

import jax
import numpy as np
import pytest


def _embed(ops: dict[int, np.ndarray], n_sites: int) -> np.ndarray:
    return reduce(np.kron, [ops.get(k, np.eye(2)) for k in range(n_sites)])


def test_spinless_and_spin_half_correlations_match_dense_vector():
    qtn = pytest.importorskip("quimb.tensor")
    from gaussianx.tn import (
        SpinSite,
        SpinlessFermionSite,
        mps_fermion_correlations,
        mps_spin_correlations,
    )

    N = 6
    order = [3, 0, 5, 1, 4, 2]
    with jax.enable_x64():
        mps = qtn.MPS_rand_state(N, 4, phys_dim=2, dtype="complex128", seed=7)
        psi = np.asarray(mps.to_dense()).ravel()
        psi /= np.linalg.norm(psi)
        pos = np.argsort(order)  # MPS position of each physical site

        # Jordan–Wigner annihilators in MPS order, labelled by physical site.
        c = np.array([[0.0, 1.0], [0.0, 0.0]])
        F = np.diag([1.0, -1.0])
        n = c.T @ c
        ann = [_embed({**{k: F for k in range(pos[i])}, pos[i]: c}, N) for i in range(N)]
        num = [_embed({pos[i]: n}, N) for i in range(N)]
        rdm_ref = np.array([[psi.conj() @ a.conj().T @ b @ psi for b in ann] for a in ann])
        nn_ref = np.array([[psi.conj() @ a @ b @ psi for b in num] for a in num])
        rdm, nn = mps_fermion_correlations(mps, site=SpinlessFermionSite(), site_order=order)
        np.testing.assert_allclose(np.asarray(rdm)[0], rdm_ref, atol=1e-12)
        np.testing.assert_allclose(np.asarray(nn)[0, 0], nn_ref.real, atol=1e-12)

        sx = np.array([[0.0, 0.5], [0.5, 0.0]])
        sy = np.array([[0.0, -0.5j], [0.5j, 0.0]])
        sz = np.diag([0.5, -0.5])
        ss_ref = np.array(
            [
                [
                    sum(psi.conj() @ _embed({i: s}, N) @ _embed({j: s}, N) @ psi for s in (sx, sy, sz))
                    for j in range(N)
                ]
                for i in range(N)
            ]
        )
        ss = mps_spin_correlations(mps, site=SpinSite())
        np.testing.assert_allclose(np.asarray(ss), ss_ref.real, atol=1e-12)
