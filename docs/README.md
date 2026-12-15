# FlowNGS guide

- [Start with an example](../examples/README.md) or browse the [package map](../README.md#package-map).
- [Notation](../NOTATION.md) defines the SDC basis, covariance signs, mode ordering and thermal units.
- [Coordinate wavefunctions and mixed kernels](coordinates.md) connects the [original note](notes/README.md) to the current implementation.
- [Numerical methods](../benchmarks/methods/SOLVERS.md) distinguishes stationarity, evolution, minimization and branch checks.
- [Reproducible calculations](../benchmarks/README.md) lists measured results and known limitations.
- [Historical work](../research/legacy/README.md) records the source material and what has not been ported.

## Import guide

The package re-exports short names as the same objects, not wrappers.
For example `ng.bosons is ng.gaussian.bosons` and
`ng.holstein is ng.models.holstein`. No arrays are copied by these aliases.
Direct dotted module paths changed during development:

| Previous direct module | Current direct module |
|---|---|
| `flowngs.bosons`, `fermions`, `wick`, `overlap`, `fermion_overlap` | under `flowngs.gaussian` |
| `flowngs.holstein`, `polaron`, `impurity`, `ions` | under `flowngs.models` |
| `flowngs.response`, `spectra`, `coexistence` | under `flowngs.observable` |
| `flowngs.transformations` | Public functions and frame classes keep their names in this package. |

Use `from flowngs.models.holstein import two_sublattice` for the Bloch
calculation. Older scripts using `from flowngs import two_sublattice`
work unchanged. Loading pickles tied to earlier module paths is not guaranteed.

## Adding physics

For a new Hamiltonian, implement its energy functional on the required
state sector. For a new variational manifold, supply its parameter PyTree
and the projected equations of motion. Only implement methods defined on
that manifold. In particular a time-dependent unitary needs its connection;
differentiating the energy alone does not provide it. See [the worked
comparison](../benchmarks/methods/compare.py). Keep problem-specific run
grids and plots in `benchmarks/` and small teaching examples in `examples/`.
