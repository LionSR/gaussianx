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
from .gaussian_sum import (
    GaussianMixture,
    GaussianSum,
    HFBKet,
    SlaterKet,
    SymmetryProjectedState,
    branch_overlap,
    project_parity,
    project_su2_spin,
    project_symmetry,
    project_translation,
    project_u1_number,
    space_group_irrep,
    space_group_perms,
    square_d4_perms,
    translation_perms,
    wigner_small_d,
)
from .matter_backend import (
    EffectiveHubbardHamiltonian,
    ExactMatterBackend,
    MatterBackend,
    MatterMoments,
    PairCorrelations,
)
from .quartet import QuartetGaussian
from .slater import CanonicalSpinSlater, SpinSlater
from .wigner_sum import WignerGaussianSum

__all__ = [
    "BlochBosonGaussian",
    "BosonGaussian",
    "BosonKet",
    "CanonicalSpinSlater",
    "ClusterState",
    "Coherent",
    "EffectiveHubbardHamiltonian",
    "ExactKet",
    "ExactMatterBackend",
    "FermionGaussian",
    "GaussianMixture",
    "GaussianSum",
    "HFBKet",
    "LangFirsov",
    "MatterBackend",
    "MatterMoments",
    "NonGaussian",
    "PairCorrelations",
    "ProductGaussian",
    "ProductState",
    "QuartetGaussian",
    "SUnCoherent",
    "SlaterKet",
    "SpinCoherent",
    "SpinSectorSpace",
    "SpinSlater",
    "SymmetryProjectedState",
    "ThermalSpinCoherent",
    "TransformedState",
    "VariationalState",
    "WignerGaussianSum",
    "boson_fields",
    "branch_overlap",
    "fermion_field",
    "project_parity",
    "project_su2_spin",
    "project_symmetry",
    "project_translation",
    "project_u1_number",
    "space_group_irrep",
    "space_group_perms",
    "square_d4_perms",
    "translation_perms",
    "wigner_small_d",
]


def __getattr__(name: str):
    # Defer models.holstein import to avoid the vqs <-> models cycle when
    # driver or geometry imports vqs before models has been initialized.
    if name == "LangFirsov":
        from ..models.holstein import State as LangFirsov

        return LangFirsov
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
