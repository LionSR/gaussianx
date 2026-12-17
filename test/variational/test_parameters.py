"""State contracts independent of the Hamiltonian or optimizer."""

from copy import replace
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from vargaussx import cdw, holstein, operator, sublattice, vqs


@pytest.fixture(
    params=["coherent", "squeezed", "paired", "pure", "thermal", "cdw", "dense"]
)
def state(request):
    H = holstein.nearest_neighbor((2,), omega_b=2.0, g=0.4)
    match request.param:
        case "coherent":
            return vqs.Coherent(jnp.zeros(4))
        case "squeezed":
            return vqs.BosonGaussian.vacuum(2)
        case "paired":
            return vqs.FermionGaussian(jnp.eye(4, dtype=complex) / 2)
        case "pure" | "thermal":
            return holstein.initial_state(H, T=0.0 if request.param == "pure" else 0.5)
        case "cdw":
            return cdw.State(*(jnp.full(2, x) for x in [1.0, -0.1, 2.0, 0.4]))
        case "dense":
            return sublattice.initial_state(H, -1.0)


def test_parameter_tree(state):
    leaves, structure = jax.tree.flatten_with_path(state)
    names = [path[0].name for path, _ in leaves]
    assert list(state.parameters) == names
    assert state.n_parameters == sum(x.size for _, x in leaves)
    assert jax.tree.structure(jax.jit(lambda y: y)(state)) == structure
    assert "sector" not in state.parameters
    if isinstance(state, vqs.LangFirsov):
        assert ("D_b" in names) == (state.D_b is not None)
    with pytest.raises(AttributeError):
        setattr(state, names[0], None)


def test_update_reuses_unchanged_leaves(state):
    key = next(iter(state.parameters))
    new = getattr(state, key) + 0.1
    with jax.transfer_guard("disallow_explicit"):
        params = state.parameters
        updated = replace(state, **{key: new})
        for name, value in params.items():
            assert getattr(state, name) is value
            assert getattr(updated, name) is (new if name == key else value)
    # Editing the dictionary cannot mutate the initial state.
    del params[key]
    assert key in state.parameters


def test_grad_and_vmap():
    H = operator.Harmonic(jnp.diag(jnp.array([2.0, 1.0])))
    psi = vqs.Coherent(jnp.array([0.25, -0.5]))

    def loss(params):
        return replace(psi, **params).expect(H)

    grad = jax.jit(jax.grad(loss))(psi.parameters)
    np.testing.assert_allclose(grad["Delta_R"], [0.25, -0.25])
    batch = jax.tree.map(lambda x: jnp.stack([x, -x]), psi)
    values = jax.jit(jax.vmap(lambda s: s.expect(H)))(batch)
    np.testing.assert_allclose(values, [0.84375, 0.84375])


def test_static_metadata():
    @jax.tree_util.register_dataclass
    @dataclass(frozen=True, slots=True, eq=False)
    class Trial(vqs.VariationalState):
        theta: jax.Array
        symmetry: str = field(metadata={"static": True})

    trial = Trial(jnp.ones(3), "even")
    assert list(trial.parameters) == ["theta"]
    assert trial.n_parameters == 3
    assert jax.jit(lambda y: y)(trial).symmetry == "even"


def test_public_names_share_classes_and_charts():
    import vargaussx as ng
    from vargaussx.models.holstein import two_sublattice
    from vargaussx.operator.hubbard import Hubbard
    from vargaussx.vqs.slater import SpinSlater

    assert ng.operator.Hubbard is Hubbard
    assert ng.vqs.SpinSlater is SpinSlater
    assert ng.operator.Holstein is ng.holstein.Model
    assert ng.vqs.LangFirsov is ng.holstein.uniform.State
    assert ng.two_sublattice is two_sublattice
    assert ng.holstein is ng.models.holstein
    assert ng.fermions is ng.gaussian.fermions
    assert ng.response is ng.observable.response
    assert ng.spectra is ng.observable.spectra
