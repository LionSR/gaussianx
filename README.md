# gaussianx

**gaussianx** is a JAX library for deterministic Gaussian and non-Gaussian variational methods in quantum many-body physics.

Analytic contractions and deterministic quadrature provide the main energy and free-energy calculations.

[Quickstart](docs/user_guide/quickstart.md) · [Architecture](docs/user_guide/architecture.md) · [Writing a New Model](docs/user_guide/new_model.md) · [LCGS](docs/user_guide/lcgs.md) · [NGSMPS](docs/user_guide/ngsmps.md) · [Experiments](docs/user_guide/experiments.md) · [Notation](NOTATION.md) · [Benchmarks](benchmarks/README.md) · [Examples](examples/README.md) · [Documentation](docs/README.md) · [Contributor & Agent Guide](AGENTS.md)

## Variational formulation

The library organizes bosonic, fermionic, spin, lattice gauge, polaron, and quantum impurity calculations around families of pure states and density operators of the form

$$
|\Psi(\xi)\rangle = U(\xi_u)\,|\Psi_{\mathrm{ref}}(\xi_g)\rangle,
\qquad
\rho(\xi) = U(\xi_u)\,\rho_{\mathrm{ref}}(\xi_g)\,U(\xi_u)^\dagger.
$$

Here the reference pure state $|\Psi_{\mathrm{ref}}\rangle$ (or thermal reference density operator $\rho_{\mathrm{ref}} = Z^{-1}e^{-K}$) belongs to an analytically tractable variational manifold—bosonic or fermionic Gaussian states, canonical fixed-count fermionic states (`CanonicalSpinSlater`), $\mathrm{SU}(2)/\mathrm{SU}(d)$ generalized coherent states, Bloch-diagonal Gaussian states, or exact small-sector kets—and the operator $U(\xi_u)$ is a parameterized unitary transformation (Lang–Firsov or Weyl displacement, two-quadrature conditional Weyl gate, Cartan phase entangler, Fock-space spin-controlled rotation, parity decoupling, or $(1+1)\mathrm{D}$ Gauss-law elimination) or a parity filter. Energy expectation functionals are contracted analytically through Wick's theorem, Bargmann–Husimi or root-free fermionic twists, `fermix`-backed $O(n^2)$-memory differentiable Pfaffians and determinants, or exact $\mathrm{SU}(2)/\mathrm{SU}(d)$ moments, without many-body basis enumeration or Monte Carlo sign problems.

Four classes of calculations are supported across compatible sectors through a unified architecture combining the Layer-1 Riemannian `Manifold` protocol on `VariationalState`, pluggable compiled solvers in `minimizers/` (`LBFGS`, `RiemannianBB`, `RiemannianArmijo`, `RiemannianCG`, `VarPro`, `GreedyFED`, `BoutinBauer`), and time-evolution and relaxation drivers in `driver/` (`GroundState`, `FreeEnergy`, `RealTime`, `ImaginaryTime`):

1. Ground-state optimization: imaginary-time variational flows and compiled Riemannian minimizers (`RiemannianBB`, `RiemannianArmijo`, `RiemannianCG`, `LBFGS`) over pure Gaussian, Slater, spin, and composite manifolds, connected Cayley geodesics on pure fermionic manifolds ($\Gamma_f^2 = \Gamma_f$), variable-projection and rank-growth linear-combination solvers (`VarPro`, `GreedyFED`, `BoutinBauer`), and pole-free Chart B Schur natural-gradient solvers.
2. Finite-temperature thermodynamics: minimization of the variational free energy $F(\rho) = \operatorname{tr}(\rho H) - T S(\rho)$ via `driver.FreeEnergy` on strictly mixed Gaussian references and canonical fixed-count references (`CanonicalSpinSlater`), using the unitary invariance $S(U\rho_{\mathrm{ref}}U^\dagger) = S(\rho_{\mathrm{ref}})$, alongside the exact $O(L^3)$ open transverse-field Ising finite-$T$ reference (`models.ising`).
3. Real-time dynamics and non-Kähler geometry: time-dependent variational principle (TDVP) for autonomous Hamiltonians $H$ and time-dependent Hamiltonians $H(t)$ in `driver.RealTime` under the Lagrangian, McLachlan, Kählerized, and conserved-quantity projections built from the tangent metric and symplectic form $2\langle V_\mu | V_\nu \rangle = g_{\mu\nu} + i\omega_{\mu\nu}$, integrated with RK4, symplectic implicit midpoint, 4th-order Gauss–Legendre, or adaptive Diffrax solvers.
4. Excitations, linear response, entanglement, and exact cross-checks: linearized tangent-space Bogoliubov–de Gennes spectra, $O(N)$ Woodbury and Krylov dynamical response functions, implicit-function branch derivatives, common-tangent phase coexistence, exact or unbiased spin-1 Monte Carlo Rényi-2 subsystem entanglement, pure-JAX exact Fock-space diagonalization (`gaussianx.fock`), and optional external sparse-ED (`gaussianx.ed`) and MPS (`gaussianx.tn`) backends.

All variational states, operators, and transformations are immutable JAX PyTrees compatible with `jax.jit`, `jax.vmap`, and automatic differentiation on CPU, CUDA, and ROCm backends.

## Installation

gaussianx requires Python 3.12 or newer. The core package depends on `jax`, `equinox`, `numpy`, `optimistix`, `lineax`, `optax`, `fermix`, and `msgspec`:

```sh
uv venv --python 3.12
uv pip install -e .
```

Optional extras:

| Extra | Packages | Purpose |
|---|---|---|
| `.[solvers]` | `diffrax` | Adaptive ODE integration via `driver.diffeqsolve` |
| `.[reference]` | `pfapack` | Independent CPU Pfaffian cross-checks |
| `.[tn]` | `quimb`, `cotengra` | Non-Gaussian MPS (`gaussianx.tn.QuimbMPSBackend`, DMRG2, and 2-site TDVP) |
| `.[ed]` | `netket` | External sparse Lanczos ED bridge (`gaussianx.ed.NetKetEDBackend`, `netket_lanczos_ground_state`) |
| `.[quspin]` | `quspin` | Symmetry-sector sparse ED bridge (`gaussianx.ed.QuSpinEDBackend`, `quspin_ground_state`) |
| `.[figures]` | `matplotlib` | Publication figure styling (`gaussianx.plotting`) |
| `.[benchmarks]` | `figures`, `solvers`, `pandas`, `tyro` | Reproduction scripts under `benchmarks/` |
| `.[docs]` | `mkdocs`, `mkdocs-material`, `mkdocstrings`, `mkdocs-gen-files` | Local API documentation site |
| `.[test]` | `pytest`, `diffrax` | Unit and contract test suite |

Short introductory scripts are located in [`examples/`](examples/README.md):

```sh
.venv/bin/python examples/oscillator.py
.venv/bin/python examples/hubbard.py
.venv/bin/python examples/moving_frame.py
```

## Minimal examples

Enable 64-bit precision with `with jax.enable_x64():` for variational optimization, symplectic time evolution, and spectral calculations.

### Interacting fermions: Riemannian ground state, symplectic quench, and excitations

```python
import jax
import gaussianx as ng

with jax.enable_x64():
    lat = ng.lattice.PeriodicLattice.chain(8)
    t_mat = lat.hopping_matrix(t=1.0)
    H = (
        ng.operator.fermion_quadratic_word(t_mat)
        + ng.operator.fermion_density_density_word(1.5 * lat.adjacency_matrix())
    )

    init = ng.vqs.FermionGaussian.fermi_sea(t_mat, n_occ=4)
    gs = ng.driver.GroundState(
        H, init, dt=0.25, solver="riemannian_bb", normal_only=True
    ).solve(tol=1e-10, max_steps=400)
    print(f"E0 = {float(gs.state.expect(H)):.8f}, steps = {gs.steps}")

    H_quench = ng.operator.fermion_quadratic_word(t_mat)
    final, energies = ng.driver.RealTime(
        H_quench, gs.state, dt=0.05, integrator="gl4"
    ).trajectory(100, lambda st, op, _: st.expect(op), stride=5)

    modes = ng.observable.tangent.linearize(H, gs.state).modes()
    print("Lowest excitation frequencies:", modes.frequencies[:4])
```

### Non-Gaussian state: finite-temperature free energy and moving-frame dynamics

```python
import jax
import jax.numpy as jnp
import gaussianx as ng

with jax.enable_x64():
    I = jnp.eye(2)
    H = ng.operator.DensityPhonon(
        jnp.array([[0.0, -1.0], [-1.0, 0.0]]),
        1.25 * I, 1.25 * I, 0.63 * I, constant=-1.25,
    )
    reference = ng.vqs.ProductGaussian(
        ng.vqs.BosonGaussian(jnp.zeros(4), 1.2 * jnp.eye(4)),
        ng.vqs.FermionGaussian(0.5 * jnp.eye(4)),
    )

    state = ng.vqs.NonGaussian(reference, ng.transformations.LangFirsov(0.2 * I))
    thermal = ng.driver.FreeEnergy(H, state, dt=0.02, T=0.5).solve(
        tol=1e-8, max_steps=5000
    )
    print(f"E = {float(thermal.state.expect(H)):.6f}, residual = {float(thermal.residual):.2e}")

    moving = ng.vqs.NonGaussian(reference, ng.transformations.ConditionalWeyl(jnp.zeros(4), orbital=0))
    last, energy_trace = ng.driver.RealTime(H, moving, dt=0.01).trajectory(
        200, lambda st, op, _: st.expect(op), stride=10
    )
```

For custom Hamiltonians, non-Kähler manifolds (`tangent_geometry()`), conserved-quantity projection, Berry phases, Gaussian superpositions, Non-Gaussian MPS, and content-addressed sweeps, see [Quickstart](docs/user_guide/quickstart.md), [Writing a New Model](docs/user_guide/new_model.md), [Gaussian Superpositions (LCGS)](docs/user_guide/lcgs.md), [Non-Gaussian MPS (`[tn]`)](docs/user_guide/ngsmps.md), and [Reproducible Experiments](docs/user_guide/experiments.md).

## Package map

Short public aliases (such as `ng.operator.Hubbard`, `ng.vqs.SpinSlater`, `ng.driver.GroundState`, and `ng.minimizers.RiemannianBB`) re-export the underlying modules directly without a forwarding wrapper. Packages form a five-layer directed acyclic graph documented in [Architecture](docs/user_guide/architecture.md).

| Package | Contents |
|---|---|
| [`dynamics`](src/gaussianx/dynamics.py), [`lattice`](src/gaussianx/lattice.py), [`quadrature`](src/gaussianx/quadrature.py) | Retraction-aware PyTree steppers (`rk4_step`, `rk4_step_t`, `midpoint_step`, `gl4_step`, `gl4_step_t`, `fixed_point`); periodic, tilted, hypercubic, open, and folded lattices (`PeriodicLattice`, Peierls hopping, dispersions); Gauss–Legendre, log-mapped, composite, and Gauss–Hermite quadrature grids. |
| [`operator`](src/gaussianx/operator/) | Algebraic `OperatorWord`/`OperatorSum` [IR](src/gaussianx/operator/terms.py), [contraction engine](src/gaussianx/operator/contraction.py) (including zero-Fock-basis `energy_variance` and off-diagonal `matrix_element`), and specialized Hamiltonians ([quadratic](src/gaussianx/operator/quadratic.py), [Hubbard](src/gaussianx/operator/hubbard.py), [Fock-space Hubbard](src/gaussianx/operator/fock_hubbard.py), [Bose–Hubbard and recoil](src/gaussianx/operator/bose_hubbard.py), [spin](src/gaussianx/operator/spin.py), [1+1D gauge models](src/gaussianx/operator/schwinger.py), [coupled systems and `InFrame`](src/gaussianx/operator/coupled.py)). |
| [`vqs`](src/gaussianx/vqs/) | Variational PyTrees implementing the universal Riemannian manifold protocol: [Gaussian states and phased kets](src/gaussianx/vqs/gaussian.py), [Bloch bosons](src/gaussianx/vqs/bloch_boson.py), [spin and canonical fixed-count Slaters](src/gaussianx/vqs/slater.py) (`SpinSlater`, `CanonicalSpinSlater`), [linear combinations, mixtures, and symmetry projections](src/gaussianx/vqs/gaussian_sum.py) (`SlaterKet`, `HFBKet`, `GaussianSum`, `GaussianMixture`, `SymmetryProjectedState`), [$\mathrm{SU}(2)/\mathrm{SU}(d)$ coherent and cluster states](src/gaussianx/vqs/coherent.py), [exact factorized sectors](src/gaussianx/vqs/exact_sector.py), [matter-backend protocol](src/gaussianx/vqs/matter_backend.py) (`MatterBackend`, `ExactMatterBackend`), [product and transformed states](src/gaussianx/vqs/composite.py). |
| [`transformations`](src/gaussianx/transformations/) | Unitary and filter pullbacks: [Cartan entanglers and parity filters](src/gaussianx/transformations/cartan.py), [parity decoupling](src/gaussianx/transformations/parity.py), [1+1D Gauss-law elimination](src/gaussianx/transformations/gauge_1d.py), [Fock-space spin-controlled rotations](src/gaussianx/transformations/fock_unitary.py) (`SpinControlledRotation`), Lang–Firsov / Weyl / conditional Weyl displacements, [composition](src/gaussianx/transformations/composition.py), [coordinate maps](src/gaussianx/transformations/coordinates.py), and [rotor maps](src/gaussianx/transformations/rotor.py). |
| [`geometry`](src/gaussianx/geometry/) | Riemannian and non-Kähler variational geometry: [Layer-0 manifold protocols and retractions](src/gaussianx/geometry/manifolds.py) (`Manifold`, `EuclideanManifold`, `GrassmannManifold`, `retract_orthonormal`, `retract_hfb_uv`, `retract_bloch`), [tangent $(g, \omega)$, `real_chart`, `safe_svd`, Daleckii–Krein](src/gaussianx/geometry/tangent.py), [Lagrangian, McLachlan, Kählerized, and conserved flows](src/gaussianx/geometry/projection.py), [horizontal lifts](src/gaussianx/geometry/horizontal.py), [Berry phase](src/gaussianx/geometry/phase.py), [Krylov/Lanczos](src/gaussianx/geometry/krylov.py), and [Chart B Schur QSK](src/gaussianx/geometry/spin_cartan.py). |
| [`group`](src/gaussianx/group/) | Compact Lie-group primitives: [$\mathrm{SU}(2)$ quaternions and twisted moments](src/gaussianx/group/su2.py) and [$\mathrm{SU}(d)$ coherent states](src/gaussianx/group/sun.py). |
| [`gaussian`](src/gaussianx/gaussian/) | Bosonic and fermionic covariances, [canonical fixed-count fermionic DP and atomic Hubbard oracle](src/gaussianx/gaussian/canonical.py), [Fock-basis Slater amplitudes and hop combinatorics](src/gaussianx/gaussian/fock_slater.py), ordered Wick contractions, [bi-Gaussian transition moments and Löwdin/Robledo cofactors](src/gaussianx/gaussian/transition.py), [Bargmann–Husimi bosonic twists](src/gaussianx/gaussian/boson_twist.py), [root-free fermionic twists](src/gaussianx/gaussian/fermion_twist.py), `fermix`-backed $O(n^2)$-AD [Pfaffians and determinants](src/gaussianx/gaussian/pfaffian.py), [Kähler Schmidt and $\mathrm{Mp}(2N)/\mathrm{Spin}(2N)$ lifts](src/gaussianx/gaussian/metaplectic.py), [Jordan–Wigner strings](src/gaussianx/gaussian/strings.py), overlaps, and [position kernels](src/gaussianx/gaussian/position.py). |
| [`driver`](src/gaussianx/driver/) | [Evolution and relaxation drivers](src/gaussianx/driver/evolution.py) (`RealTime` for autonomous $H$ and time-dependent $H(t)$, `ImaginaryTime`, `GroundState`, `FreeEnergy`, `diffeqsolve`) with flow (`rk4`, `midpoint`, `gl4`) or pluggable `minimizers/` backends over [compiled scans](src/gaussianx/driver/_loops.py). |
| [`fock`](src/gaussianx/fock/) | Pure-JAX exact Fock-space reference engine: [canonical Hilbert spaces](src/gaussianx/fock/spaces.py) (`FermionFock`, `BosonFock`, `SpinFock`, `ProductSpace`), [dense and matrix-free operator compiler](src/gaussianx/fock/compile.py), [state lifting and transformation application](src/gaussianx/fock/lift.py) (`to_fock`, `state_vector`, `density_matrix`, `apply_transformation`), and [exact/Krylov eigensolvers, time evolution, and fermionic partial traces](src/gaussianx/fock/solve.py). |
| [`minimizers`](src/gaussianx/minimizers/), [`solvers`](src/gaussianx/solvers.py) | Unified `minimize()` over `ManifoldProblem` / `AbstractMinimizer` -> `SolveResult`: compiled [L-BFGS](src/gaussianx/minimizers/lbfgs.py) (`LBFGS`, `lbfgs`), [Riemannian solvers](src/gaussianx/minimizers/riemannian.py) (`RiemannianBB`, `RiemannianArmijo`, `RiemannianCG`, `fermion_cayley_bb`, `grassmann_rcg`), [LCGS solvers](src/gaussianx/minimizers/lcgs.py) (`VarPro`, `GreedyFED`, `BoutinBauer`, `minimize_gaussian_sum`, `minimize_projected_gaussian_sum`, `minimize_gaussian_mixture`), and line-searched Newton / root finding (`optimistix`/`lineax`). |
| [`observable`](src/gaussianx/observable/) | [Implicit and dynamical linear response](src/gaussianx/observable/response.py) (with [`linear_response`](src/gaussianx/observable/linear_response.py) alias), [$O(N)$ Woodbury and Krylov spectra](src/gaussianx/observable/low_rank.py), [exact and spin-1 MC Rényi-2 entanglement](src/gaussianx/observable/entanglement.py), [retarded spectra](src/gaussianx/observable/spectra.py), [coexistence tangents](src/gaussianx/observable/coexistence.py), and [tangent-space excitations](src/gaussianx/observable/tangent.py). |
| [`models`](src/gaussianx/models/) | Specialized reductions and solvers: [Holstein](src/gaussianx/models/holstein/), [Bose–Hubbard](src/gaussianx/models/bose_hubbard.py), [open transverse-field Ising](src/gaussianx/models/ising.py), [QSK](src/gaussianx/models/qsk.py), [1+1D LGT](src/gaussianx/models/lgt.py), [parity Kondo, SC, and Anderson](src/gaussianx/models/kondo_parity.py), [Anderson–Holstein moving polaron](src/gaussianx/models/anderson_holstein.py), [Bose polaron](src/gaussianx/models/bose_polaron/), [bosonic Kondo](src/gaussianx/models/boson_kondo.py), [1D/2D Fermi polaron](src/gaussianx/models/fermi_polaron.py), [Hubbard–Holstein NGSED](src/gaussianx/models/ngsed.py), [LLP polaron](src/gaussianx/models/polaron.py), [impurity](src/gaussianx/models/impurity.py), [ions](src/gaussianx/models/ions.py), [helium](src/gaussianx/models/helium.py). |
| [`experiment`](src/gaussianx/experiment/) | Content-addressed experiment store (`Config`, `Choice`, `Resources`, deterministic parameter-hash `Run` directories, atomic `metrics`/`arrays`/Equinox checkpoints, `cache_or_run`, `records`/`table`, and lazy `tyro` TOML/JSON CLI). |
| [`tn`](src/gaussianx/tn/), [`ed`](src/gaussianx/ed/) | Optional leaf adapters: `quimb` Non-Gaussian MPS (`gaussianx[tn]`: `QuimbMPSBackend`, compressed Hubbard–Holstein MPO, DMRG2, 2-site TDVP) and external sparse ED bridges (`gaussianx[ed]` `NetKetEDBackend`, `gaussianx[quspin]` `QuSpinEDBackend`, operator IR builders). |
| [`plotting`](src/gaussianx/plotting.py) | Matplotlib style context (`style()`), zero-centered diverging colormap (`signed_colors()`), and deterministic timestamp-free PDF export (`savepdf()`). |

## Benchmarks and literature reproductions

The `benchmarks/` directory contains reproducible calculations against published Gaussian and non-Gaussian studies, exact diagonalization, Bethe ansatz, and perturbation theory. See [benchmarks/README.md](benchmarks/README.md) for datasets, parameter regimes, and quantitative comparison limits.

| Physical domain | Reproduced calculations | Directory |
|---|---|---|
| Electron–phonon and BCS | $50\times 50$ half-filled and doped spinful Holstein phase diagram, finite-$T$ coexistence boundaries, and $50\times 50$ attractive Hubbard BCS ($T_c/t = 0.20558759$) | [holstein](benchmarks/holstein/README.md), [shi_bcs](benchmarks/shi_bcs/README.md), [coexistence](benchmarks/coexistence/boundaries/README.md) |
| Bose–Hubbard TDVP | Bloch bosonic Gaussian ground states, tangent-space Higgs and Goldstone dispersions up to $41^3$ sites, and Beliaev damping (Guaita et al. 1907.04837) | [bose_hubbard](benchmarks/bose_hubbard/README.md) |
| Non-Kähler geometry and $U_3$ | Lagrangian, McLachlan, and Kählerized TDVP, Berry phase, Kähler Schmidt bipartitions, and $\mathrm{Mp}(2N)/\mathrm{Spin}(2N)$ superpositions (Hackl et al. 2004.01015, Guaita et al. 2409.11628) | [geometry](benchmarks/geometry/README.md), [foundations](benchmarks/foundations/README.md) |
| Quantum Sherrington–Kirkpatrick | Chart B generalized coherent states, spin-glass susceptibility $\chi_{\mathrm{sg}}$, volume-law Rényi-2 entanglement up to $N = 200$, and finite-$T$ thermal Chart B (Schindler et al. 2204.02923) | [qsk](benchmarks/qsk/README.md) |
| 1+1D lattice gauge theories | Gauss-law-eliminated $\mathrm{U}(1)$ Schwinger and $\mathrm{SU}(2)$ ground states, string tension, and string-breaking dynamics (Sala et al. 1805.05190) | [lgt](benchmarks/lgt/README.md) |
| Parity-decoupled impurities | 1D Kondo QPT ($L = 200$), Kondo quench ($L = 151$), 1D ($N = 151$) and 2D ($41\times 41$) SC-Kondo YSR and $\pi$-shift, Anderson–Holstein THz-STM junction ($L_{\mathrm{lead}} = 80$), and two-lead DC/AC Josephson transport ($L_{\mathrm{lead}} = 100$) | [parity_impurity](benchmarks/parity_impurity/README.md) |
| Polarons and bosonic Kondo | 3D LLP and beyond-Bogoliubov Bose polaron, 1D and 2D Fermi polaron, and Rydberg / bosonic Kondo impurity ($N_b = 80$) | [bose_polaron](benchmarks/bose_polaron/README.md), [fermi_polaron](benchmarks/fermi_polaron/README.md), [boson_kondo](benchmarks/boson_kondo/README.md) |
| Hubbard–Holstein NGSED & NGSMPS | Ground-state phase diagram and pump-probe dynamics on 8- and 10-site tilted clusters ($D = 63{,}504$; Wang et al. 1910.01792, 2101.03495) and beyond-ED $2 \times 6$ cylinders via `gaussianx[tn]` × `quimb` ($D = 8.5 \times 10^5$) | [ngsed](benchmarks/ngsed/README.md), [ngsmps](benchmarks/ngsmps/README.md) |
| Linear combinations of Gaussian states | Fermionic `GaussianSum`/`GaussianMixture` (1D $t\text{--}V$ exact variance, $4\times 4$ repulsive Hubbard $T_{\mathbf{r}}\times D_4\times\mathbb{Z}_2$ VAP to $92.65\%$), Boutin–Bauer SIAM & 2CK impurity Rényi-2/sign reversal, and bosonic multi-Gaussian AD-TDVP | [lcgs_fermion](benchmarks/lcgs_fermion/README.md), [lcgs_impurity](benchmarks/lcgs_impurity/README.md), [lcgs_boson](benchmarks/lcgs_boson/README.md) |

## Documentation, testing, and conventions

Build and preview the API reference and benchmark documentation locally:

```sh
uv pip install -e '.[docs]'
.venv/bin/mkdocs serve --watch src
```

Run the unit and contract test suite:

```sh
uv pip install -e '.[test]'
.venv/bin/python -m pytest -q
```

Canonical basis definitions, mode orderings, covariance signs, and entropy units are specified in [NOTATION.md](NOTATION.md). Package-layering constraints, PyTree contracts, smooth-differentiation guidelines, and verification commands for contributors and coding agents are documented in [AGENTS.md](AGENTS.md).

## Theoretical references

- T. Shi, E. Demler, and J. I. Cirac, *Variational study of fermionic and bosonic systems with non-Gaussian states: Theory and applications*, Ann. Phys. **390**, 245 (2018), [arXiv:1707.05902](https://arxiv.org/abs/1707.05902).
- T. Shi, E. Demler, and J. I. Cirac, *Variational approach for many-body systems at finite temperature*, Phys. Rev. Lett. **125**, 180602 (2020), [arXiv:1912.11907](https://arxiv.org/abs/1912.11907).
- Y. Ashida, T. Shi, M. C. Bañuls, J. I. Cirac, and E. Demler, *Solving quantum impurity problems in and out of equilibrium with the variational approach*, Phys. Rev. Lett. **121**, 026805 (2018), [arXiv:1801.05825](https://arxiv.org/abs/1801.05825).
- P. Sala, T. Shi, S. Kühn, M. C. Bañuls, E. Demler, and J. I. Cirac, *Variational study of U(1) and SU(2) lattice gauge theories with Gaussian states in 1+1 dimensions*, Phys. Rev. D **98**, 034505 (2018), [arXiv:1805.05190](https://arxiv.org/abs/1805.05190).
- T. Guaita, L. Hackl, T. Shi, C. Hubig, E. Demler, and J. I. Cirac, *Gaussian time-dependent variational principle for the Bose–Hubbard model*, Phys. Rev. B **100**, 094529 (2019), [arXiv:1907.04837](https://arxiv.org/abs/1907.04837).
- Y. Wang, I. Esterlis, T. Shi, J. I. Cirac, and E. Demler, *Zero-temperature phases of the two-dimensional Hubbard–Holstein model: A non-Gaussian exact diagonalization study*, Phys. Rev. Research **2**, 043258 (2020), [arXiv:1910.01792](https://arxiv.org/abs/1910.01792).
- L. Hackl, T. Guaita, T. Shi, J. Haegeman, E. Demler, and J. I. Cirac, *Geometry of variational methods: dynamics of closed quantum systems*, SciPost Phys. **9**, 048 (2020), [arXiv:2004.01015](https://arxiv.org/abs/2004.01015).
- P. M. Schindler, T. Guaita, T. Shi, E. Demler, and J. I. Cirac, *Variational ansatz for the ground state of the quantum Sherrington–Kirkpatrick model*, Phys. Rev. Lett. **129**, 220401 (2022), [arXiv:2204.02923](https://arxiv.org/abs/2204.02923).
- R. Rodríguez-Guzmán, C. A. Jiménez-Hoyos, and G. E. Scuseria, *Multireference symmetry-projected variational approaches for ground state properties of the one-dimensional and two-dimensional Hubbard model*, Phys. Rev. B **90**, 195110 (2014), [arXiv:1408.2567](https://arxiv.org/abs/1408.2567).
- J. Tosca, F. Carnazza, L. Giacomelli, and C. Ciuti, *Variational multi-Gaussian phase-space bosonic dynamics via automatic differentiation*, [arXiv:2507.14076](https://arxiv.org/abs/2507.14076).
- E. Cruz, J. I. Cirac, and D. S. Wild, *Probing equilibrium properties with Gaussian states beyond mean-field*, [arXiv:2611.19313](https://arxiv.org/abs/2611.19313).

## Citation

If you use gaussianx in your research, use GitHub's **Cite this repository** button (backed by [`CITATION.cff`](CITATION.cff)) and cite the original variational-method papers reproduced under [`benchmarks/`](benchmarks/README.md).

## License

gaussianx is released under the [Apache License 2.0](LICENSE).
