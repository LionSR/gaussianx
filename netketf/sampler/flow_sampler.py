import jax
from netket.sampler import Sampler, SamplerState
from typing import Any


class FlowSamplerState(SamplerState):
    rng: Any

    def __init__(self, rng):
        self.rng = rng
        super().__init__()


class FlowSampler(Sampler):
    def __init__(self, hilbert, model, n_chains=1):
        super().__init__(hilbert)
        self.model = model
        self.n_chains = n_chains

    @property
    def n_chains(self):
        return self._n_chains

    @n_chains.setter
    def n_chains(self, value):
        self._n_chains = value

    def _init_state(self, machine, params, seed):
        return FlowSamplerState(rng=seed)

    def _reset(self, machine, params, state):
        return state

    def _sample_chain(self, machine, params, state, chain_length):
        samples = machine.sample(rng=state.rng, sample_shape=(chain_length, self.n_chains, self.hilbert.size))
        new_rng, _ = jax.random.split(state.rng)
        new_state = state.replace(rng=new_rng)
        return samples, new_state
