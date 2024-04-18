import jax
from netket.sampler import Sampler, SamplerState
from typing import Any
from netket.utils.types import DType
import jax.numpy as jnp


class GaussianSamplerState(SamplerState):
    rng: Any

    def __init__(self, rng):
        self.rng = rng
        super().__init__()

    def __repr__(self):
        return f"GaussianSamplerState(rng={self.rng})"


class GaussianSampler(Sampler):
    def __init__(self, hilbert, machine_pow: int = 2, dtype: DType = float):
        super().__init__(hilbert, machine_pow=machine_pow, dtype=dtype)

    def _init_state(sampler, machine, params, seed):
        return GaussianSamplerState(rng=seed)

    def _reset(sampler, machine, params, state):
        return state

    def _sample_chain(sampler, machine, params, state, chain_length):
        mean = params["params"]["mean"]
        scale_diag = params["params"]["scale_diag"]

        samples = jax.random.multivariate_normal(state.rng, mean=mean, cov=jnp.diag(scale_diag), shape=(sampler.n_batches, chain_length))

        new_rng, _ = jax.random.split(state.rng)
        new_state = state.replace(rng=new_rng)
        return samples, new_state
