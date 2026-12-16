# FlowNGS

Deterministic Gaussian and non-Gaussian variational physics in JAX. The starting point is a Gaussian reference with known correlations and entropy. A unitary transformation changes its physical observables while preserving its entropy.

[Paper reproduction guide](benchmarks/README.md) · [Notation](NOTATION.md) · [BCS figure](benchmarks/shi_bcs/fig2.pdf) · [Coupled Holstein flow](benchmarks/holstein/README.md) · [Ising cross-benchmark](benchmarks/ising/README.md) · [Reuse suite](benchmarks/reuse/README.md)

[Bose–Hubbard TDVP](benchmarks/bose_hubbard/README.md) · [Non-Kähler geometry](benchmarks/geometry/README.md) · [QSK & GCS](benchmarks/qsk/README.md) · [1+1D LGT](benchmarks/lgt/README.md) · [Parity impurities](benchmarks/parity_impurity/README.md) · [Bose/Fermi polarons](benchmarks/bose_polaron/README.md) · [NGSED](benchmarks/ngsed/README.md) · [Foundations & two-impurity](benchmarks/foundations/README.md)

[Charge response vs coexistence](benchmarks/response/CHARGE.md) · [LLP minimizers](benchmarks/polaron/MINIMIZE.md) · [Numerical methods](benchmarks/methods/SOLVERS.md) · [Adaptive evolution](benchmarks/methods/adaptive.py) · [Differentiable continuation](benchmarks/response/continuation.py)

[Examples](examples/README.md) · [Quickstart](docs/user_guide/quickstart.md) · [Architecture](docs/user_guide/architecture.md) · [Documentation](docs/README.md) · [Coordinates and mixed kernels](docs/coordinates.md) · [Research archive](research/legacy/README.md)

## Start here

From the repository root, using Python 3.12+:

~~~sh
uv venv --python 3.12
uv pip install -e .
.venv/bin/python examples/oscillator.py
.venv/bin/python examples/hubbard.py
.venv/bin/python examples/moving_frame.py
~~~

The core requires JAX with Equinox, Optimistix, Lineax and Optax. Add `uv pip install -e '.[pfaffian]'` for general paired overlaps (Fermix); long fermion strings use the built-in [Pfaffian](src/flowngs/gaussian/pfaffian.py); `.[reference]` adds PFAPACK for independent CPU checks. To regenerate the [Shi–Demler–Cirac comparison](benchmarks/shi_bcs/README.md), install the plotting and reference-solver dependencies:

~~~sh
uv pip install -e '.[benchmarks]'
.venv/bin/python benchmarks/shi_bcs/bcs.py
~~~

## Package map

Use the short public names, e.g. `ng.operator.Hubbard`, `ng.vqs.SpinSlater`, and `ng.driver.GroundState`. The files below separate implementations; there is no forwarding layer in the JAX computation.

| Package | Where a new calculation belongs |
|---|---|
| [`lattice`](src/flowngs/lattice.py) / [`quadrature`](src/flowngs/quadrature.py) | Layer-0 periodic/tilted/hypercubic/open/folded lattices (`PeriodicLattice`, Peierls hopping, dispersions) and Gaussian/log-mapped quadrature grids (`QuadratureGrid`). |
| [`operator`](src/flowngs/operator/) | Energy, universal `OperatorSum` contraction & analytic fields: [operator IR](src/flowngs/operator/terms.py), [contraction engine](src/flowngs/operator/contraction.py), [quadratic](src/flowngs/operator/quadratic.py), [Hubbard](src/flowngs/operator/hubbard.py), [Bose–Hubbard & recoil](src/flowngs/operator/bose_hubbard.py), [spin Hamiltonians](src/flowngs/operator/spin.py), [1+1D U(1)/SU(2) LGT](src/flowngs/operator/schwinger.py), [coupled systems and fixed frames](src/flowngs/operator/coupled.py). |
| [`vqs`](src/flowngs/vqs/) | Immutable parameter PyTrees and projected tangents: [Gaussian states and phased kets](src/flowngs/vqs/gaussian.py), [Bloch bosons](src/flowngs/vqs/bloch_boson.py), [spin Slaters](src/flowngs/vqs/slater.py), [SU(2)/SU(d) coherent & cluster states](src/flowngs/vqs/coherent.py), [spin-factorized exact sectors](src/flowngs/vqs/exact_sector.py), [product and transformed states](src/flowngs/vqs/composite.py). |
| [`geometry`](src/flowngs/geometry/) | Decoupled non-Kähler engine (zero `vqs`/`models` imports): [tangent geometry, `real_chart`, safe SVD & Daleckii–Krein](src/flowngs/geometry/tangent.py), [Lagrangian/McLachlan/Kählerized/conserved flows](src/flowngs/geometry/projection.py), [horizontal lifts](src/flowngs/geometry/horizontal.py), [Berry phase](src/flowngs/geometry/phase.py), [Krylov/Lanczos](src/flowngs/geometry/krylov.py), [Chart B Schur QSK](src/flowngs/geometry/spin_cartan.py). |
| [`group`](src/flowngs/group/) | Compact Lie-group primitives: [SU(2) quaternions & twisted moments](src/flowngs/group/su2.py), [SU(d) coherent states](src/flowngs/group/sun.py). |
| [`driver`](src/flowngs/driver/) | [Public evolution and relaxation methods](src/flowngs/driver/evolution.py) (`RealTime`, `ImaginaryTime`, `GroundState` with `method="flow"|"cayley_bb"`, `FreeEnergy`, `integrator="rk4"|"midpoint"|"gl4"`, optional non-Kähler `principle`, `conserve`, `track_phase`, and `diffeqsolve` via Diffrax) sharing [compiled loops](src/flowngs/driver/_loops.py). |
| [`gaussian`](src/flowngs/gaussian/) | Bosonic and fermionic covariances, ordered Wick contractions, [Bargmann–Husimi bosonic twists](src/flowngs/gaussian/boson_twist.py), [root-free fermionic twists](src/flowngs/gaussian/fermion_twist.py), $O(n^2)$-memory differentiable [Pfaffian](src/flowngs/gaussian/pfaffian.py), [Kähler Schmidt & exact `Mp(2N)`/`Spin(2N)` lifts](src/flowngs/gaussian/metaplectic.py), [Jordan–Wigner strings](src/flowngs/gaussian/strings.py), overlaps and [position kernels](src/flowngs/gaussian/position.py). |
| [`transformations`](src/flowngs/transformations/) | Unitary/filter contract, [Cartan entanglers & parity filters](src/flowngs/transformations/cartan.py), [parity decoupling (spin, SC, Anderson, boson)](src/flowngs/transformations/parity.py), [1+1D Gauss-law elimination](src/flowngs/transformations/gauge_1d.py), Lang–Firsov / Weyl displacements, conditional Weyl shifts, [composition](src/flowngs/transformations/composition.py), [Jacobian pullbacks](src/flowngs/transformations/coordinates.py) and [rotor maps](src/flowngs/transformations/rotor.py). |
| [`observable`](src/flowngs/observable/) | [Unified branch & dynamical linear response](src/flowngs/observable/response.py), [O(N) Woodbury & Krylov spectra](src/flowngs/observable/low_rank.py), [exact & spin-1 MC Rényi-2 entanglement](src/flowngs/observable/entanglement.py), [spectra](src/flowngs/observable/spectra.py), [common tangents](src/flowngs/observable/coexistence.py) and [tangent-space excitations](src/flowngs/observable/tangent.py). |
| [`models`](src/flowngs/models/) | Specialized reductions & solvers: [Holstein](src/flowngs/models/holstein/), [Bose–Hubbard](src/flowngs/models/bose_hubbard.py), [QSK](src/flowngs/models/qsk.py), [1+1D LGT](src/flowngs/models/lgt.py), [parity Kondo/SC/Anderson](src/flowngs/models/kondo_parity.py), [Anderson–Holstein moving polaron](src/flowngs/models/anderson_holstein.py), [Bose polaron & beyond-Bogoliubov](src/flowngs/models/bose_polaron.py), [bosonic Kondo / Rydberg](src/flowngs/models/boson_kondo.py), [1D/2D Fermi polaron](src/flowngs/models/fermi_polaron.py), [Hubbard–Holstein NGSED / TD-NGSED](src/flowngs/models/ngsed.py), [LLP polaron](src/flowngs/models/polaron.py), [impurity](src/flowngs/models/impurity.py), [ions](src/flowngs/models/ions.py), [helium pairs](src/flowngs/models/helium.py). |
| [`minimizers`](src/flowngs/minimizers.py) / [`solvers`](src/flowngs/solvers.py) | Pure-JAX (`jit`+`vmap`) L-BFGS (`optax`), Riemannian Cayley–BB (`fermion_cayley_bb`), Grassmann RCG (`grassmann_rcg`), and line-searched Newton / root finding (`optimistix`/`lineax`). |

Use `from flowngs.models.holstein import two_sublattice` to study competing orders. The short form `from flowngs import two_sublattice` returns the same module. Solver adapters and plotting remain small standalone modules.

## One Hamiltonian, several variational methods

Use [`flowngs.operator`](src/flowngs/operator/) to specify the Hamiltonian, [`flowngs.vqs`](src/flowngs/vqs/) to choose the variational state and [`flowngs.driver`](src/flowngs/driver/) to evolve it. These are independent choices within a compatible physical sector. The interface borrows NetKet's organization, not its sampling machinery. A driver returns a **new state**. By default the initial state can be reused. `state.expect(H)` is the total energy, not the energy per site.

~~~python
import jax
import jax.numpy as jnp
import flowngs as ng

with jax.enable_x64():
    H = ng.operator.Harmonic(jnp.diag(jnp.array([2.0, 1.0])))
    initial = ng.vqs.BosonGaussian.vacuum(1)
    for state in (ng.vqs.Coherent(initial.Delta_R), initial):
        ground = ng.driver.ImaginaryTime(H, state, dt=0.01).run(600)
        print(ground.expect(H))  # 0.75 vs sqrt(2)/2 when squeezing is allowed
    evolved = ng.driver.RealTime(H, initial, dt=0.01).run(100)
    mixed = ng.vqs.BosonGaussian(jnp.zeros(2), 2.0 * jnp.eye(2))
    thermal = ng.driver.FreeEnergy(H, mixed, dt=0.01, T=0.8).run(1800)
~~~

| Hamiltonian | Variational state | Available drivers |
|---|---|---|
| `Harmonic`, including linear forcing | `Coherent` or `BosonGaussian` | Real and imaginary time; free energy with a strictly mixed Gaussian |
| `SpinBoson`; `Polaron` with Holstein or SSH coupling | `Coherent` or pure `BosonGaussian` in the parity or LLP frame | Real and imaginary time |
| `QuadraticFermion` or `Hubbard`, with user-supplied hopping matrix | `FermionGaussian` | Real and imaginary time; free energy with a strictly mixed Gaussian |
| `Hubbard.square` or explicit hopping | `SpinSlater(down, up)` | Pure imaginary or real time at fixed counts; [external Hubbard comparison](benchmarks/hubbard/README.md) |
| `Holstein.nearest_neighbor`, spinful | `holstein.initial_state(H, T)` returns the `vqs.LangFirsov` chart | Pure imaginary time or thermal free energy, homogeneous real singlets at half filling |

The same spinful `Holstein` object also works with `holstein.relax`, `filling.solve`, `cdw.solve`, `sublattice.solve` and `two_sublattice.solve`. These specialized routines have different constraints: a fixed-point iteration at fixed mean density is not imaginary-time evolution. Do not feed a doped solution into the half-filled flow. The [ion chain](benchmarks/ions/README.md) is optimized by its own benchmark scripts over dressed Slater and paired states, not by these drivers.

**Adding a model.** Define a JAX PyTree with a `sector` matching the state and a scalar `energy(state)` in the selected Gaussian coordinates. JAX derives the fields unless the operator supplies its own. A new manifold supplies its projected equations, not a new loop for every Hamiltonian. See the [external driven oscillator and cross-method comparisons](benchmarks/methods/compare.py). Run `.venv/bin/python benchmarks/methods/compare.py`. The RK4 loop is compiled once per compatible shape and dtype; couplings are dynamic. Fixed steps do not prove convergence or preserve constraints exactly. Refine the step and monitor purity and energy. Use pure inputs for ground-state flow and strictly mixed inputs for the entropy derivative.

## Composing states and operators

The [two-site example](benchmarks/moving_frame/bond.py) uses a product reference and a variational conditional displacement. Here is a strictly mixed starting point:

~~~python
import jax
import jax.numpy as jnp
import flowngs as ng

with jax.enable_x64():
    I = jnp.eye(2)
    H = ng.operator.DensityPhonon(
        jnp.array([[0.0, -1.0], [-1.0, 0.0]]),
        1.25 * I,
        1.25 * I,
        0.63 * I,
        constant=-1.25,
    )
    b = ng.vqs.BosonGaussian(jnp.zeros(4), 1.2 * jnp.eye(4))
    f = ng.vqs.FermionGaussian(0.5 * jnp.eye(4))
    reference = ng.vqs.ProductGaussian(b, f)
    U = ng.transformations.LangFirsov(0.2 * I)
    state = ng.vqs.NonGaussian(reference, U)
    point = ng.driver.FreeEnergy(H, state, dt=0.02, T=0.5).solve(
        tol=1e-8, max_steps=5000
    )
    print(point.state.expect(H), point.residual)
    fixed = ng.operator.InFrame(H, point.state.transformation)
    evolved = ng.driver.RealTime(fixed, point.state.reference, dt=0.01).run(10)
~~~

Use `ImaginaryTime(...).run(n)` for a prescribed imaginary-time interval or `GroundState(...).solve(tol=..., max_steps=...)` for pure-state stationarity. A moving gate changes the projected equations; a fixed gate belongs to `InFrame`. The latter is not a fallback for moving real-time dynamics. See [the projection and its limitations](benchmarks/moving_frame/README.md). The optimized `vqs.LangFirsov` singlet chart above is distinct from `transformations.LangFirsov`, which contains only the gate.

For a pure boson Gaussian, `vqs.BosonKet(state, phase)` carries the scalar phase through `RealTime`; `bra.overlap(ket)` returns the complex amplitude. For `BosonKet(Coherent(d))` the state stores only displacement and phase; its overlap is linear in mode count. See [phase-resolved injection](benchmarks/overlap/README.md) and [finite-time spectra](benchmarks/overlap/SPECTRUM.md). `spectra.retarded` transforms a batch of complex return amplitudes without discarding signs or renormalizing. [Fermionic overlaps](src/flowngs/gaussian/fermion_overlap.py) use oriented Slater orbitals, bipartite pair blocks or full skew Thouless matrices. No routine infers a global phase from covariance. [Ordered Wick moments](src/flowngs/gaussian/wick.py) apply to the Gaussian reference, after transforming the observable.

### Following a moving frame

[ConditionalWeyl](benchmarks/moving_frame/README.md#two-quadratures-one-control) gives one fluctuating occupation its own displacement in both quadratures. This unitary preserves entropy and supports Hamiltonian real time. It does not silently add missing conjugate coordinates to the momentum-only gate.

~~~python
# Continue the ProductGaussian example above in the same precision scope.
with jax.enable_x64():
    gate = ng.transformations.ConditionalWeyl(jnp.zeros(4), orbital=0)
    y = ng.vqs.NonGaussian(reference, gate)
    dynamics = ng.driver.RealTime(H, y, dt=0.01)
    last, energy = dynamics.trajectory(
        200, lambda state, op, initial: state.expect(op), stride=10
    )
~~~

Use `trajectory` for a [quench](benchmarks/moving_frame/quench.pdf) or an [injection amplitude](benchmarks/overlap/injection.py): the compiled scan stores the selected observables, not the entire covariance trajectory. For thermodynamics [coexistence.crossing](src/flowngs/observable/coexistence.py) accepts two traceable stationary branches; [the example](benchmarks/coexistence/tangent.py) compiles the whole crossing search through `solvers.zero`. [`coexistence.endpoint`](src/flowngs/observable/coexistence.py) instead varies a coupling or temperature until the tangent ends at a prescribed filling, and `coexistence.responses` checks either result against reoptimized neighbors. For the checkerboard Holstein chart, [`holstein.branch`](src/flowngs/models/holstein/branch.py) provides checked roots at fixed filling, staggered density or chemical potential, order labels, and adaptive continuation in coupling and temperature; [the boundary scan](benchmarks/coexistence/boundaries/README.md) combines them.

### Figures

Use `with ng.plotting.style():` when creating and saving a figure. The context restores the caller's Matplotlib settings. `ng.plotting.signed_colors()` centers a diverging map at zero. `ng.plotting.savepdf(fig, path)` omits timestamps. See the [gap comparison](benchmarks/shi_bcs/fig2.pdf), [branch profile](benchmarks/coexistence/profile.pdf), [impurity](benchmarks/impurity/equilibrium.pdf), [polarons](benchmarks/polaron/ground.pdf) and [ion modes](benchmarks/ions/free.pdf).

### Stationary response

Given a verified branch root $F(x,p)=0$, `response.implicit_jvp(F, x, p, dp)` returns the tangent, the linear residual and a convergence flag. It linearizes the stationary equation once and uses JAX GMRES on the original PyTrees. Check the flag: a small residual does not bound the derivative error near a singular root. This is not a derivative of a minimizer selected across a phase transition. See the [finite-temperature branch comparison](benchmarks/response/README.md) for positive-temperature matrix derivatives at repeated eigenvalues.

## Parameters, differentiation and memory

A state **is** an immutable JAX PyTree. Work with named fields, not flat offsets or tuple positions. The Hamiltonian, integration step and sector are not variational leaves. For an optimizer that takes a dictionary, `state.parameters` gives the same arrays in a new shallow mapping. `n_parameters` counts stored scalar entries, not independent tangent directions. A complex entry counts once. On the pure Lang–Firsov chart `D_b=None` contributes no leaf.

~~~python
from copy import replace

import jax
import jax.numpy as jnp
from flowngs import operator, vqs

state = vqs.BosonGaussian.vacuum(2)
shifted = replace(state, Delta_R=jnp.ones(4))
assert shifted.Gamma_b is state.Gamma_b
H = operator.Harmonic(jnp.eye(4))
grad = jax.grad(H.energy)(shifted)
print(grad.Delta_R)  # Raw derivative, not the projected velocity.
~~~

Use `copy.replace(state, **params)` to install named updates without copying unchanged buffers. For new state classes, use `@jax.tree_util.register_dataclass` on a frozen dataclass and mark static configuration with `field(metadata={"static": True})`. The [state contracts](test/variational/test_parameters.py) exercise this with `jit`, `grad` and `vmap`. The pure and mixed charts have different tree structures.

**Device memory.** For a one-shot update on an exclusively owned state, `result = solver.run(100, donate=True)` permits XLA to reuse its input buffers. Treat the old state and driver as consumed, including any references in the parameter dictionary. Never donate leaves shared with another live state or Hamiltonian. This is opt-in; allocation reuse depends on the backend, dtype and layout. Real imaginary-time trajectories stay real for real fermionic inputs and couplings. Complex dynamics can require promotion. Initialization checks and the high-level stationary solvers read scalar diagnostics on the host, not a full covariance per iteration.

~~~sh
uv pip install -e '.[test]'
.venv/bin/python -m pytest -q
.venv/bin/python benchmarks/methods/memory.py
# NVIDIA host with a CUDA-enabled JAX installation; fail if CUDA is unavailable:
JAX_PLATFORMS=cuda .venv/bin/python benchmarks/methods/memory.py
~~~

The [memory probe](benchmarks/methods/memory.py) stages inputs once, forbids JAX transfers during compiled execution and compares donated and ordinary output. Compiler byte counts are not allocator peaks or a trace of vendor-library internals. Use a hardware profiler for those. The tests exercise library behavior without downloading paper data or importing benchmark scripts.

## What runs today

| Problem | Calculation | Result |
|---|---|---|
| Critical open Ising chain, eight sites | Majorana ground-state covariance from an $8\times8$ polar factor | $E_0/L=-1.2297439309$; compare to independent neural tensor-network VMC |
| Spinful Holstein model at half filling | Jointly relax the polaron displacement and both Gaussian sectors | [Stationary points](benchmarks/holstein/stationary.csv) on two sites through $50\times50$, at zero and finite temperature |
| One-electron Holstein bond | Conditional displacement and dressed hopping in two coordinate conventions | The two frames give the same energy and dressing at fixed parameters |
| $50\times50$ spinful Holstein at fixed mean filling 0.60 per spin | Follow stationary solutions and re-solve nearby densities independently | [363 temperature points](benchmarks/temperature/README.md) and [Fig. 3(a,b) comparison](benchmarks/temperature/comparison.pdf) distinguish a finite chemical potential increment from a local slope |
| Half-filled attractive Hubbard model, $50\times50$ | Integrate the Gaussian covariance at fixed temperature and compare to the BCS gap equation and imaginary-time cooling | Pairing scale $T_c/t=0.20558759$ in the Gaussian approximation |

FlowNGS does not enumerate a many-body basis. The [fermion](src/flowngs/gaussian/fermions.py), [boson](src/flowngs/gaussian/bosons.py) and [transformation](src/flowngs/transformations/) functions take arrays with trailing mode axes. They do not select a device or change JAX precision at import. Use `with jax.enable_x64():` for the numerical references. The benchmarks are examples, not additional public APIs.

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

## Scientific scope & API documentation

The conventions follow [Shi, Demler & Cirac on non-Gaussian states](https://arxiv.org/abs/1707.05902), [their finite-temperature method](https://arxiv.org/abs/1912.11907), [Hackl et al. on variational geometry](https://arxiv.org/abs/2004.01015), and the deterministic Gaussian/non-Gaussian literature indexed in [benchmarks/README.md](benchmarks/README.md) (Bose–Hubbard, QSK & GCS, 1+1D U(1)/SU(2) LGT, normal & superconducting parity-decoupled impurities, continuum Bose/Fermi polarons, bosonic Kondo / Rydberg central spins, and Hubbard–Holstein NGSED / TD-NGSED).

Build the auto-generated API documentation site locally with MkDocs (`mkdocs-gen-files` + `mkdocstrings`):

~~~sh
uv pip install -e '.[docs]'
.venv/bin/mkdocs build
~~~

Neural tensor networks and Rényi VMC live in a separate project. Comparisons use matching Hamiltonians, boundaries, units and observables, not a runtime dependency. A thermal Gibbs state and a Rényi optimum are not generally the same state at the same inverse temperature.

**Migration:** the distribution built here is `FlowNGS`, imported as `flowngs`. The [archived NetKetF prototype and experiments](research/legacy/README.md) and [original note](docs/notes/README.md) are not part of the wheel. See the [direct import changes](docs/README.md#import-guide). For the old NetKetF packaging see [the pre-migration revision](https://github.com/LionSR/FlowNGS/tree/b67cf4d84ca4d8cf3057dcce5c961f8e06af968f).
