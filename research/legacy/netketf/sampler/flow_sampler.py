import jax
from netket.sampler import Sampler, SamplerState
from typing import Any
from netket.utils.types import DType
import jax.numpy as jnp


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


class U1FlowSamplerAlphaState(SamplerState):
    rng: Any

    def __init__(self, rng):
        self.rng = rng
        super().__init__()

    def __repr__(self):
        return f"U1FlowSamplerAlphaState(rng={self.rng})"


class U1FlowSamplerAlpha(Sampler):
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

        alpha = params["params"]["alpha"]
        samples = 2 * jnp.arctan(alpha * jnp.tan(base_samples / 2))

        new_rng, _ = jax.random.split(state.rng)
        new_state = state.replace(rng=new_rng)
        return samples, new_state


class U1FlowSamplerAlphaBetaState(SamplerState):
    rng: Any

    def __init__(self, rng):
        self.rng = rng
        super().__init__()

    def __repr__(self):
        return f"U1FlowSamplerAlphaBetaState(rng={self.rng})"


class U1FlowSamplerAlphaBeta(Sampler):
    def __init__(self, hilbert, machine_pow: int = 2, dtype: DType = float):
        super().__init__(hilbert, machine_pow=machine_pow, dtype=dtype)

    def _init_state(sampler, machine, params, seed):
        return U1FlowSamplerAlphaBetaState(rng=seed)

    def _reset(sampler, machine, params, state):
        return state

    def _sample_chain(sampler, machine, params, state, chain_length):
        sample_shape = (chain_length, sampler.n_batches)
        base_samples = jax.random.uniform(state.rng, shape=sample_shape, minval=-jnp.pi, maxval=jnp.pi)
        alpha = params["params"]["alpha"]
        beta = params["params"]["beta"]
        samples = 2 * jnp.arctan(alpha * jnp.tan(base_samples / 2) + beta)

        new_rng, _ = jax.random.split(state.rng)
        new_state = state.replace(rng=new_rng)
        return samples, new_state


class U1FlowSamplerAlphaDeepState(SamplerState):
    rng: Any

    def __init__(self, rng):
        self.rng = rng
        super().__init__()

    def __repr__(self):
        return f"U1FlowSamplerAlphaDeepState(rng={self.rng})"


class U1FlowSamplerAlphaDeep(Sampler):
    def __init__(self, hilbert, machine_pow: int = 2, dtype: DType = float):
        super().__init__(hilbert, machine_pow=machine_pow, dtype=dtype)

    def _init_state(sampler, machine, params, seed):
        return U1FlowSamplerAlphaDeepState(rng=seed)

    def _reset(sampler, machine, params, state):
        return state

    def _sample_chain(sampler, machine, params, state, chain_length):
        sample_shape = (chain_length, sampler.n_batches)
        base_samples = jax.random.uniform(state.rng, shape=sample_shape, minval=-jnp.pi, maxval=jnp.pi)

        samples = base_samples
        for i in range(machine.num_layers):
            alpha = params["params"][f"alpha_{i}"]
            samples = 2 * jnp.arctan(alpha * jnp.tan(samples / 2))

        new_rng, _ = jax.random.split(state.rng)
        new_state = state.replace(rng=new_rng)
        return samples, new_state
