"""JAX variational states. One sector per state; `vmap` over independent states."""

from .._state import VariationalState
from ..transformations import Unitary as Unitary
from ._base import boson_fields, fermion_field
from .bloch_boson import BlochBosonGaussian
from .coherent import ClusterState, SpinCoherent, SUnCoherent, ThermalSpinCoherent
from .composite import DensityMoments as DensityMoments
from .composite import NonGaussian, ProductGaussian, ProductState, TransformedState
from .exact_sector import ExactKet, SpinSectorSpace
from .gaussian import BosonGaussian, BosonKet, Coherent, FermionGaussian
from .slater import SpinSlater

__all__ = [
    "BlochBosonGaussian",
    "BosonGaussian",
    "BosonKet",
    "ClusterState",
    "Coherent",
    "ExactKet",
    "FermionGaussian",
    "LangFirsov",
    "NonGaussian",
    "ProductGaussian",
    "ProductState",
    "SUnCoherent",
    "SpinCoherent",
    "SpinSectorSpace",
    "SpinSlater",
    "ThermalSpinCoherent",
    "TransformedState",
    "VariationalState",
    "boson_fields",
    "fermion_field",
]


def __getattr__(name: str):
    # Defer models.holstein import to avoid the vqs <-> models cycle when
    # driver or geometry imports vqs before models has been initialized.
    if name == "LangFirsov":
        from ..models.holstein import State as LangFirsov

        return LangFirsov
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
