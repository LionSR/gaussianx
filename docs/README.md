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
| `flowngs.bosons`, `fermions`, `wick`, `overlap`, `fermion_overlap`, `boson_twist`, `fermion_twist` | under `flowngs.gaussian` |
| `flowngs.holstein`, `bose_hubbard`, `qsk`, `lgt`, `kondo_parity`, `bose_polaron`, `boson_kondo`, `fermi_polaron`, `ngsed`, `polaron`, `impurity`, `ions` | under `flowngs.models` |
| `flowngs.response`, `low_rank`, `entanglement`, `spectra`, `coexistence`, `tangent` | under `flowngs.observable` (`linear_response` is a compatibility alias of `response`) |
| `flowngs.geometry`, `flowngs.group` | Decoupled non-Kähler geometry engine (`real_chart`, `TangentGeometry`, `project_flow`, `krylov`, `spin_cartan`) and compact Lie-group helpers (`su2`, `sun`) |
| `flowngs.transformations` | Public functions and frame classes keep their names in this package. |

## Automatic API documentation

API reference pages are generated automatically from `src/flowngs/` docstrings via `mkdocs` + `mkdocs-gen-files` + `mkdocstrings` ([`mkdocs.yml`](../mkdocs.yml), [`docs/gen_ref_pages.py`](gen_ref_pages.py), and CI workflow [`.github/workflows/docs.yml`](../.github/workflows/docs.yml)):

~~~sh
uv pip install -e '.[docs]'
.venv/bin/mkdocs serve
~~~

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
