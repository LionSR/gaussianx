"""Deterministic Gaussian and non-Gaussian calculations in the Shi–Demler–Cirac basis."""

from . import (
    driver,
    dynamics,
    experiment,
    fock,
    gaussian,
    geometry,
    group,
    lattice,
    minimizers,
    models,
    observable,
    operator,
    plotting,
    quadrature,
    solvers,
    transformations,
    vqs,
)
from .gaussian import (
    boson_twist,
    bosons,
    fermion_overlap,
    fermion_twist,
    fermions,
    metaplectic,
    overlap,
    pfaffian,
    strings,
    wick,
)
from .models.holstein import branch, cdw, filling, sublattice, two_sublattice
from .vqs import GaussianFPEPS
from .observable import (
    coexistence,
    entanglement,
    linear_response,
    low_rank,
    response,
    spectra,
    tangent,
)

_CORE = [
    "GaussianFPEPS",
    "boson_twist",
    "bosons",
    "branch",
    "cdw",
    "coexistence",
    "driver",
    "dynamics",
    "entanglement",
    "experiment",
    "fermion_overlap",
    "fermion_twist",
    "fermions",
    "filling",
    "fock",
    "gaussian",
    "geometry",
    "group",
    "lattice",
    "linear_response",
    "low_rank",
    "metaplectic",
    "minimizers",
    "models",
    "observable",
    "operator",
    "overlap",
    "pfaffian",
    "plotting",
    "quadrature",
    "response",
    "solvers",
    "spectra",
    "strings",
    "sublattice",
    "tangent",
    "transformations",
    "two_sublattice",
    "vqs",
    "wick",
]

# Each model is also reachable as ``gaussianx.<model>``. The names come from the
# ``models`` directory, so a new model needs no entry here. A core name wins.
for _name in models.__all__:
    globals().setdefault(_name, getattr(models, _name))

__all__ = sorted({*_CORE, *models.__all__})
