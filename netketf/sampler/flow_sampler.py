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
    diag: bool

    def __init__(self, hilbert, diag: bool = True, machine_pow: int = 2, dtype: DType = float):
        self.diag = diag
        super().__init__(hilbert, machine_pow=machine_pow, dtype=dtype)

    def _init_state(sampler, machine, params, seed):
        return GaussianSamplerState(rng=seed)

    def _reset(sampler, machine, params, state):
        return state

    def _sample_chain(sampler, machine, params, state, chain_length):
        mean = params["params"]["mean"]

        if sampler.diag:
            scale_diag = params["params"]["scale_diag"]
            cov = jnp.diag(scale_diag)
        else:
            cov = params["params"]["cov"] + jnp.eye(sampler.hilbert.size)

        samples = jax.random.multivariate_normal(state.rng, mean=mean, cov=cov, shape=(sampler.n_batches, chain_length))

        new_rng, _ = jax.random.split(state.rng)
        new_state = state.replace(rng=new_rng)
        return samples, new_state


class NormalizingFlowSamplerState(SamplerState):
    rng: Any

    def __init__(self, rng):
        self.rng = rng
        super().__init__()

    def __repr__(self):
        return f"FlowSamplerState(rng={self.rng})"


class NormalizingFlowSampler(Sampler):
    diag: bool

    def __init__(self, hilbert, diag: bool = True, machine_pow: int = 2, dtype: DType = float):
        self.diag = diag
        super().__init__(hilbert, machine_pow=machine_pow, dtype=dtype)

    def _init_state(sampler, machine, params, seed):
        return NormalizingFlowSamplerState(rng=seed)

    def _reset(sampler, machine, params, state):
        return state

    def _sample_chain(sampler, machine, params, state, chain_length):
        mean = params["params"]["mean"]

        if sampler.diag:
            scale_diag = params["params"]["scale_diag"]
            cov = jnp.diag(scale_diag)
        else:
            cov = params["params"]["cov"] + jnp.eye(sampler.hilbert.size)

        base_samples = jax.random.multivariate_normal(state.rng, mean=mean, cov=cov, shape=(sampler.n_batches, chain_length))
        samples, _ = machine.bijection(base_samples)

        new_rng, _ = jax.random.split(state.rng)
        new_state = state.replace(rng=new_rng)
        return samples, new_state


class U1FlowSamplerState(SamplerState):
    rng: Any

    def __init__(self, rng):
        self.rng = rng
        super().__init__()

    def __repr__(self):
        return f"U1FlowSamplerState(rng={self.rng})"


class U1FlowSampler(Sampler):
    def __init__(self, hilbert, machine_pow: int = 2, dtype: DType = float):
        super().__init__(hilbert, machine_pow=machine_pow, dtype=dtype)

    def _init_state(sampler, machine, params, seed):
        return U1FlowSamplerState(rng=seed)

    def _reset(sampler, machine, params, state):
        return state

    def _sample_chain(sampler, machine, params, state, chain_length):
        sample_shape = (chain_length, sampler.n_batches)
        # samples = machine.sample(state.rng, sample_shape)

        base_samples = jax.random.uniform(state.rng, shape=sample_shape, minval=-jnp.pi, maxval=jnp.pi)
        # samples, _ = machine.bijector.forward_and_log_det(base_samples)

        scale = params["params"]["scale"]
        samples = 2 * jnp.arctan(jnp.exp(scale) * jnp.tan(base_samples / 2))
        
        new_rng, _ = jax.random.split(state.rng)
        new_state = state.replace(rng=new_rng)
        return samples, new_state
