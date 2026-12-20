r"""Fock-basis Hubbard local energy, Rao–Blackwellized down-marginal energy, and pre-layer pullback contractions.

Evaluates `Hubbard` matrix elements and exact conditional traces on both:
- `NonGaussian(ref, SpinControlledRotation)` (directed spin-$\downarrow$-controlled
  unitary with Rao–Blackwellized down-marginal energy and exact down-spin
  density covariance), and
- `NonGaussian(ref, SpinSymmetricControlLayer)` (disjoint occupation-controlled
  spin-symmetric unitary with exact pre-layer pullback contractions,
  conditional-vs-independent comparators, post-layer 1-RDMs, density
  covariances, and exact total spin $\langle S^2 \rangle$).

Supports both pure `SpinSlater` and thermal `CanonicalSpinSlater` reference states.
"""

from .prelayer import (
    ContractionComparison,
    PrelayerHubbardBreakdown,
    SpinBalanceDiagnostics,
    _extract_hubbard_parts,
    _unwrap_fock_state,
    compare_conditional_vs_independent,
    down_marginal_energy,
    exact_density_correlations_down,
    hamiltonian_action,
    local_energy,
    prelayer_density_correlations,
    prelayer_hubbard_expectation,
    prelayer_one_body_density,
    spin_balance_diagnostics,
    total_spin_squared,
)
