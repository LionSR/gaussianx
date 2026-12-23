"""Exact fixed-spin sectors."""

import jax
import numpy as np

import gaussianx as ng
from gaussianx.vqs.exact_sector import SpinSectorSpace


def test_sparse_and_gathered_hubbard_actions_agree():
    with jax.enable_x64():
        H = ng.operator.Hubbard.square((2, 3), U=5.0)
        space = SpinSectorSpace.create(6, 2, 3)
        psi = np.random.default_rng(0).normal(size=space.shape)
        gathered = space.hubbard_holstein_matvec(H.hopping, U=H.U)(psi)
        sparse = space.hubbard_sparse_matvec(np.asarray(H.hopping).real, 5.0)(psi.ravel())
        np.testing.assert_allclose(sparse, np.ravel(gathered), atol=1e-12)
