"""High precision for scientific references, scoped to each pytest case."""

import gc

import jax
import pytest


@pytest.fixture(autouse=True)
def _full_precision():
    """Double precision, and no TF32 products in the tests of single precision on newer GPUs."""
    with jax.enable_x64(), jax.default_matmul_precision("highest"):
        yield


@pytest.fixture(scope="module", autouse=True)
def _release_jax_memory_after_module():
    """Keep per-worker RSS bounded across large pytest-xdist suites on 7 GB CI runners."""
    yield
    jax.clear_caches()
    gc.collect()
