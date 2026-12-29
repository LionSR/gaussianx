"""State contracts independent of the Hamiltonian or optimizer."""

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import pytest

from gaussianx import holstein, sublattice, vqs
from gaussianx.models.holstein import flow


@pytest.fixture(
    params=["coherent", "squeezed", "paired", "thermal", "dense"]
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
        case "thermal":
            return flow.initial_state(H, 0.5, 0.5, pairing=0.5)
        case "dense":
            return sublattice.initial_state(H, -1.0)


def test_parameter_tree(state):
    leaves, structure = jax.tree.flatten_with_path(state)
    names = [path[0].name for path, _ in leaves]
    assert list(state.parameters) == names
    assert state.n_parameters == sum(x.size for _, x in leaves)
    assert jax.tree.structure(jax.jit(lambda y: y)(state)) == structure
    assert "sector" not in state.parameters
    with pytest.raises(AttributeError):
        setattr(state, names[0], None)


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
