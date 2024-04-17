from functools import partial

import jax
from netket.sampler.base import Sampler, SamplerState
from netket.hilbert import ContinuousHilbert
from netket.utils.types import DType


class NormalizingFlowSampler(Sampler):
    """
    This sampler generates i.i.d. samples from a trained normalizing flow model.
    """

    def __init__(
        self,
        hilbert: ContinuousHilbert,
        n_chains: int,
        dtype: DType = float,
    ):
        super().__init__(
            hilbert=hilbert,
            dtype=dtype,
        )
        self.n_chains = n_chains

    def _init_state(self, machine, parameters, key):
        rng, init_rng = jax.random.split(key)
        init_state = machine.init_state(parameters, init_rng)
        return SamplerState(rng=rng, init_state=init_state)

    def _reset(self, machine, parameters, state):
        rng, init_rng = jax.random.split(state.rng)
        init_state = machine.init_state(parameters, init_rng)
        return state.replace(rng=rng, init_state=init_state)

    @partial(jax.jit, static_argnums=(1, 4))
    def _sample_chain(self, machine, parameters, state, chain_length):
        rng, new_rng = jax.random.split(state.rng)
        samples = machine.apply(
            parameters, state.init_state, rng, chain_length * self.n_chains
        )
        samples = samples.reshape(self.n_chains, chain_length, -1)
        return samples, state.replace(rng=new_rng)
