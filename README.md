# FlowNGS

Deterministic Gaussian and non-Gaussian variational physics in JAX. The starting point is a Gaussian reference with known correlations and entropy. A unitary transformation changes its physical observables while preserving its entropy.

[Notation](NOTATION.md) · [BCS figure](benchmarks/shi_bcs/fig2.pdf) · [Coupled Holstein flow](benchmarks/holstein/README.md) · [Ising cross-benchmark](benchmarks/ising/README.md)

## Start here

From the repository root, using Python 3.14:

~~~sh
uv venv --python 3.14
uv pip install -e .
.venv/bin/python benchmarks/ising/gaussian.py
.venv/bin/python benchmarks/holstein/bond.py
.venv/bin/python benchmarks/holstein/flow.py
~~~

The library requires JAX only. To regenerate the [Shi–Demler–Cirac comparison](benchmarks/shi_bcs/README.md), install the plotting and reference-solver dependencies:

~~~sh
uv pip install -e '.[figures]'
.venv/bin/python benchmarks/shi_bcs/bcs.py
~~~

## What runs today

| Problem | Calculation | Result |
|---|---|---|
| Critical open Ising chain, eight sites | Majorana ground-state covariance from an $8\times8$ polar factor | $E_0/L=-1.2297439309$; compare to independent neural tensor-network VMC |
| Spinful Holstein model at half filling | Jointly relax the polaron displacement and both Gaussian sectors | [Stationary points](benchmarks/holstein/stationary.csv) on two sites through $50\times50$, at zero and finite temperature |
| One-electron Holstein bond | Conditional displacement and dressed hopping in two coordinate conventions | The two frames give the same energy and dressing at fixed parameters |
| Half-filled attractive Hubbard model, $50\times50$ | Integrate the Gaussian covariance at fixed temperature and compare to the BCS gap equation and imaginary-time cooling | Pairing scale $T_c/t=0.20558759$ in the Gaussian approximation |

FlowNGS does not enumerate a many-body basis. The [fermion](src/flowngs/fermions.py), [boson](src/flowngs/bosons.py) and [transformation](src/flowngs/transformations.py) functions take arrays with trailing mode axes. They do not select a device or change JAX precision at import. Use `with jax.enable_x64():` for the numerical references. The benchmarks are examples, not additional public APIs.

## Gaussian operations

The [side-by-side API](NOTATION.md#same-operation-same-name) follows the paper notation for both sectors. `thermal_covariance` takes a dimensionless quadratic generator, `entropy` and `log_purity` take the corresponding covariance, and `imaginary_time_rhs` and `real_time_rhs` take a covariance and its projected field. These functions support leading batch axes. For example:

~~~python
import jax
import jax.numpy as jnp
from flowngs import bosons, fermions

with jax.enable_x64():
    Omega_b = 2.0 * jnp.eye(2)
    Omega_f = jnp.diag(jnp.array([2.0, -2.0]))
    Gamma_b = bosons.thermal_covariance(Omega_b)
    Gamma_f = fermions.thermal_covariance(Omega_f)
    S_b = bosons.entropy(Gamma_b)
    S_f = fermions.entropy(Gamma_f)
    print(S_b + S_f)  # Product Gaussian reference, in nats.
~~~

Use `fermions.majorana_covariance` and `fermions.nambu_covariance` for basis changes, and `bosons.harmonic_modes` for separate position and momentum blocks. Use mode entropies directly when the spectrum is already available. Differentiating eigenvectors at degeneracies and differentiating entropy at pure occupations require care; the coupled solver uses regular coordinates instead.

## Scientific scope

The conventions follow [Shi, Demler & Cirac on non-Gaussian states](https://arxiv.org/abs/1707.05902), [their finite-temperature method](https://arxiv.org/abs/1912.11907), and [Knörzer et al. on spin–Holstein systems](https://arxiv.org/abs/2108.13730). The [Holstein implementation](src/flowngs/holstein.py) is restricted to the homogeneous real singlet branch. It does not choose between superconductivity, charge order and phase separation.

Neural tensor networks and Rényi VMC live in a separate project. Comparisons use matching Hamiltonians, boundaries, units and observables, not a runtime dependency. A thermal Gibbs state and a Rényi optimum are not generally the same state at the same inverse temperature.

**Migration:** the distribution built here is `FlowNGS`, imported as `flowngs`. The historical `netketf/` prototype and previous examples remain in the repository but are not part of this wheel. For the old NetKetF packaging see [the pre-migration revision](https://github.com/LionSR/FlowNGS/tree/b67cf4d84ca4d8cf3057dcce5c961f8e06af968f).
