"""JAX variational states. One sector per state; vmap over independent states."""

from .._state import VariationalState
from ..models.holstein import State as LangFirsov
from ..transformations import Unitary as Unitary
from ._base import boson_fields, fermion_field
from .composite import DensityMoments as DensityMoments
from .composite import NonGaussian, ProductGaussian
from .gaussian import BosonGaussian, BosonKet, Coherent, FermionGaussian
from .slater import SpinSlater

__all__ = [
    "BosonGaussian",
    "BosonKet",
    "Coherent",
    "FermionGaussian",
    "LangFirsov",
    "NonGaussian",
    "ProductGaussian",
    "SpinSlater",
    "VariationalState",
    "boson_fields",
    "fermion_field",
]
