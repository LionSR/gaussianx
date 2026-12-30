"""JAX variational states. One sector per state; `vmap` over independent states."""

from .._state import VariationalState
from ..transformations import Unitary as Unitary
from ._base import (
    EnergyState,
    ProjectedFlow,
    PureState,
    boson_fields,
    fermion_field,
    state_gradient,
)
from .bargmann import boson_ket_from_branch
from .bloch_boson import BlochBosonGaussian
from .coherent import ClusterState, SpinCoherent, SUnCoherent, ThermalSpinCoherent
from .composite import NonGaussian, ProductGaussian, ProductState, TransformedState
from .exact_sector import ExactKet, SpinSectorSpace
from .gaussian import BosonGaussian, BosonKet, Coherent, FermionGaussian
from .gaussian_peps import (
    GaussianFPEPS,
    bdg_to_majorana_hamiltonian_k,
    bloch_energy,
    bloch_entropy,
    bloch_momenta,
    dirac_to_majorana_hamiltonian_k,
    fhs_chern_number,
)
from .gaussian_sum import (
    FermionMoments,
    GaussianMixture,
    GaussianSum,
    HFBKet,
    SlaterKet,
    SymmetryProjectedState,
    SymmetryProjector,
    branch_overlap,
    project_parity,
    project_su2_spin,
    project_symmetry,
    project_translation,
    project_u1_number,
)
from .matter_backend import (
    EffectiveHubbardHamiltonian,
    MatterBackend,
    MatterMoments,
    PairCorrelations,
)
from .quartet import CollinearGeminals, QuartetGaussian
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
    "EnergyState",
    "ExactKet",
    "FermionGaussian",
    "FermionMoments",
    "GaussianFPEPS",
    "GaussianMixture",
    "GaussianSum",
    "HFBKet",
    "MatterBackend",
    "MatterMoments",
    "NonGaussian",
    "PairCorrelations",
    "ProductGaussian",
    "ProductState",
    "CollinearGeminals",
    "ProjectedFlow",
    "PureState",
    "QuartetGaussian",
    "SUnCoherent",
    "SlaterKet",
    "SpinCoherent",
    "SpinSectorSpace",
    "SpinSlater",
    "SymmetryProjectedState",
    "SymmetryProjector",
    "ThermalSpinCoherent",
    "TransformedState",
    "VariationalState",
    "WignerGaussianSum",
    "boson_fields",
    "boson_ket_from_branch",
    "branch_overlap",
    "dirac_to_majorana_hamiltonian_k",
    "fermion_field",
    "fhs_chern_number",
    "bdg_to_majorana_hamiltonian_k",
    "bloch_energy",
    "bloch_entropy",
    "bloch_momenta",
    "project_parity",
    "project_su2_spin",
    "project_symmetry",
    "project_translation",
    "project_u1_number",
    "state_gradient",
]
