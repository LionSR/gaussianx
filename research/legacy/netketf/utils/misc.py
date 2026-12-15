import numpy as np
import jax.numpy as jnp


def get_filename(ham_name, task_name, ma_name, sa_name, op_name):
    return f"Ham{ham_name}_Mode{task_name}_Model{ma_name}_Sampler{sa_name}_Optimizer{op_name}"


def get_dtype(dtype):
    dtype_mapping = {
        "complex64": jnp.complex64,
        "complex128": jnp.complex128,
        "float64": jnp.float64,
        "float32": jnp.float32,
        "float": jnp.float64,
        "complex": jnp.complex128,
    }
    return dtype_mapping.get(dtype)


def get_dtype_reverse(dtype):
    dtype_mapping_reverse = {
        jnp.complex64: "complex64",
        jnp.complex128: "complex128",
        jnp.float64: "float64",
        jnp.float32: "float32",
        np.complex64: "complex64",
        np.complex128: "complex128",
        np.float64: "float64",
        np.float32: "float32",
    }
    return dtype_mapping_reverse.get(dtype)
