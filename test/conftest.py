"""High precision for scientific references, scoped to each pytest case."""

import jax
import pytest


@pytest.fixture(autouse=True)
def _x64():
    with jax.enable_x64():
        yield
