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


def test_mps_transfer_step_left_right_and_sparse_weights():
    """Public `step_left` / `step_right` (batched, diagonal, different bra/ket bonds) and sparse-weight `pairs`."""
    qtn = pytest.importorskip("quimb.tensor")
    from gaussianx.tn import MPSTransfer

    N = 6
    rng = np.random.default_rng(19)
    bra = qtn.MPS_rand_state(N, 3, phys_dim=2, dtype="complex128", seed=11)
    ket = qtn.MPS_rand_state(N, 5, phys_dim=2, dtype="complex128", seed=23)
    v_bra = np.asarray(bra.to_dense()).ravel()
    v_ket = np.asarray(ket.to_dense()).ravel()

    T = MPSTransfer.from_mps(bra, ket=ket)
    ops = [rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2)) for _ in range(N)]
    diag = np.array([1.0, -1.0])
    ops[2] = np.diag(diag)  # test 1D diagonal handling at site 2
    ops[4] = np.eye(2)  # test op=None (identity) at site 4

    exact = v_bra.conj() @ _embed(dict(enumerate(ops)), N) @ v_ket

    # Sweep left-to-right to cut=3 and right-to-left to cut=3, contracting at bond 3.
    E = T.left[0]
    for k, op in ((0, ops[0]), (1, ops[1]), (2, diag)):
        E = T.step_left(E, k, op)
    R = T.right[N]
    for k, op in ((5, ops[5]), (4, None), (3, ops[3])):
        R = T.step_right(R, k, op)
    np.testing.assert_allclose(np.sum(E * R), exact, atol=1e-12)

    # Batched step_left and step_right (leading batch shape (2, 3)) match unbatched calls.
    batch_L = np.stack([T.step_left(T.left[0], 0, op) for op in (ops[0], None, diag)]).reshape(1, 3, *T.left[1].shape)
    batch_L = np.concatenate([batch_L, 2.0 * batch_L], axis=0)
    stepped_L = T.step_left(batch_L, 1, ops[1])
    for i in range(2):
        for j in range(3):
            np.testing.assert_allclose(stepped_L[i, j], T.step_left(batch_L[i, j], 1, ops[1]), atol=1e-13)

    batch_R = np.stack([T.step_right(T.right[N], N - 1, op) for op in (ops[5], None, diag)]).reshape(
        1, 3, *T.right[N - 1].shape
    )
    batch_R = np.concatenate([batch_R, 2.0 * batch_R], axis=0)
    stepped_R = T.step_right(batch_R, N - 2, ops[4])
    for i in range(2):
        for j in range(3):
            np.testing.assert_allclose(stepped_R[i, j], T.step_right(batch_R[i, j], N - 2, ops[4]), atol=1e-13)

    # Sparse weights in `pairs` (zeros before site 2 and after site 3) match full `pairs`.
    n_op = np.diag([0.0, 1.0])
    W = np.zeros((3, N), dtype=np.float64)
    W[0, 2] = 1.0
    W[1, 3] = 1.0  # row 2 stays identically zero
    weighted = T.pairs([n_op], [n_op], weights=W)[:, 0, 0]
    full = T.pairs([n_op], [n_op])[0, 0]
    np.testing.assert_allclose(weighted[0], full[2], atol=1e-12)
    np.testing.assert_allclose(weighted[1], full[3], atol=1e-12)
    np.testing.assert_array_equal(weighted[2], np.zeros(N))
