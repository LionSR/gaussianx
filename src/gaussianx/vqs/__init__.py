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
from .gaussian_peps import (
    GaussianFPEPS,
    bdg_to_majorana_hamiltonian_k,
    boundary_column_cm,
    boundary_hamiltonian_spectrum,
    canonical_majorana_vacuum,
    concat_boundary_columns,
    dirac_to_majorana_hamiltonian_k,
    fhs_chern_number,
    fiducial_cm_from_generator,
    fiducial_cm_from_orthogonal,
    quaternion_to_complex_matrix,
    quaternion_to_real_matrix,
    symmetrized_boundary_cm,
    virtual_bond_covariance_k,
)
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
    "GaussianFPEPS",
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
    "boundary_column_cm",
    "boundary_hamiltonian_spectrum",
    "branch_overlap",
    "canonical_majorana_vacuum",
    "concat_boundary_columns",
    "dirac_to_majorana_hamiltonian_k",
    "fermion_field",
    "fhs_chern_number",
    "fiducial_cm_from_generator",
    "fiducial_cm_from_orthogonal",
    "bdg_to_majorana_hamiltonian_k",
    "project_parity",
    "project_su2_spin",
    "project_symmetry",
    "project_translation",
    "project_u1_number",
    "quaternion_to_complex_matrix",
    "quaternion_to_real_matrix",
    "space_group_irrep",
    "space_group_perms",
    "square_d4_perms",
    "symmetrized_boundary_cm",
    "translation_perms",
    "virtual_bond_covariance_k",
    "wigner_small_d",
]


def __getattr__(name: str):
    # Defer models.holstein import to avoid the vqs <-> models cycle when
    # driver or geometry imports vqs before models has been initialized.
    if name == "LangFirsov":
        from ..models.holstein import State as LangFirsov

        return LangFirsov
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
