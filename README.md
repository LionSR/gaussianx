# gaussianx

**gaussianx** is a JAX library for deterministic Gaussian and non-Gaussian variational physics. It computes ground states, finite-temperature free energies, real-time dynamics, excitations, and entanglement using analytic contractions and deterministic quadrature on CPU, CUDA, and ROCm.

[Documentation](https://sirui-lu.com/gaussianx/) · [Introduction](docs/user_guide/introduction.md) · [Quickstart](docs/user_guide/quickstart.ipynb) · [Architecture](docs/user_guide/architecture.md) · [Writing a New Model](docs/user_guide/new_model.ipynb) · [LCGS](docs/user_guide/lcgs.ipynb) · [NGSMPS](docs/user_guide/ngsmps.ipynb) · [Experiments](docs/user_guide/experiments.ipynb) · [Notation](NOTATION.md) · [Benchmarks](https://sirui-lu.com/gaussianx/benchmarks/) · [Examples](examples/README.md) · [Contributor Guide](AGENTS.md)

## Quick install

Core calculations run in pure JAX on Python 3.12+ with no SciPy, C++ compiler, or MPI:

```sh
uv venv --python 3.12
uv pip install -e .
```

## Representative benchmarks

Every paper benchmark compares published figures one-to-one with reproducible gaussianx runs. Follow any link below for full parameters, tables, and documented errata on the [documentation site](https://sirui-lu.com/gaussianx/benchmarks/).

| | |
|---|---|
| [![2D Hubbard-Holstein NGSED phase diagram](docs/assets/benchmarks/wang_2020_ngsed/repro_fig2_hh_phase_diagram.webp)](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/wang_2020_ngsed/)<br>**2D Hubbard–Holstein NGSED:** CDW–AFM phase diagram, pairing peak, and screening on a 10-site cluster ($D_e = 63{,}504$). [View benchmark](https://sirui-lu.com/gaussianx/benchmarks/electron_phonon/wang_2020_ngsed/) | [![Multi-Gaussian bosonic AD-TDVP](docs/assets/benchmarks/lcgs/repro_fig1_boson_tdvp.webp)](https://sirui-lu.com/gaussianx/benchmarks/lcgs/gaussian_superpositions/)<br>**Multi-Gaussian bosonic AD-TDVP:** Kerr cat revivals and Bose–Hubbard dimer fidelity against exact Fock ED. [View benchmark](https://sirui-lu.com/gaussianx/benchmarks/lcgs/gaussian_superpositions/) |
| [![1+1D U(1) lattice gauge theory string breaking](docs/assets/benchmarks/sala_2018_lgt/repro_fig2_3_u1_dynamics.webp)](https://sirui-lu.com/gaussianx/benchmarks/lgt/sala_2018_lgt/)<br>**1+1D $\mathrm{U}(1)$ lattice gauge theory:** Real-time string breaking after exact Gauss-law elimination. [View benchmark](https://sirui-lu.com/gaussianx/benchmarks/lgt/sala_2018_lgt/) | [![3D Bose polaron phase map and quasiparticle weight](docs/assets/benchmarks/christianen_bose_polaron/repro_2108_fig6_lics_z.webp)](https://sirui-lu.com/gaussianx/benchmarks/polarons/christianen_bose_polaron/)<br>**3D Bose polaron:** Quasiparticle weight $Z$, critical coupling contour $a^*(n_0)$, and beyond-mean-field energy shift. [View benchmark](https://sirui-lu.com/gaussianx/benchmarks/polarons/christianen_bose_polaron/) |

## Variational formulation

Models across bosonic, fermionic, spin, lattice gauge, polaron, and impurity systems share one pure-state and thermal ansatz:

$$
|\Psi(\xi)\rangle = U(\xi_u)\,|\Psi_{\mathrm{ref}}(\xi_g)\rangle,
\qquad
\rho(\xi) = U(\xi_u)\,\rho_{\mathrm{ref}}(\xi_g)\,U(\xi_u)^\dagger.
$$

- **Reference manifold:** The reference state $|\Psi_{\mathrm{ref}}(\xi_g)\rangle$ or thermal state $\rho_{\mathrm{ref}}(\xi_g) = Z^{-1}e^{-K}$ comes from a tractable family: bosonic or fermionic Gaussian states, fixed-count `CanonicalSpinSlater` states, `QuartetGaussian` states, linear combinations and mixtures of Gaussians (`GaussianSum`, `GaussianMixture`, `WignerGaussianSum`), $\mathrm{SU}(2)/\mathrm{SU}(d)$ coherent states, Bloch-diagonal Gaussian states, exact small-sector kets, or a `MatterBackend` adapter (`gaussianx[tn]`, `gaussianx[ed]`, `gaussianx[quspin]`).
- **Non-Gaussian transformation:** A unitary $U(\xi_u)$ (Lang–Firsov or Weyl displacement, conditional Weyl gate, Cartan phase entangler, spin-controlled rotation, parity decoupling, or 1+1D Gauss-law elimination) or parity filter couples sectors before contraction.
- **Deterministic evaluation:** Energies and free energies contract analytically via Wick's theorem, Bargmann–Husimi or root-free fermionic twists, `fermix`-backed $O(n^2)$-memory Pfaffians and determinants, Wigner phase-space integrals, or exact $\mathrm{SU}(2)/\mathrm{SU}(d)$ moments. There is no full Fock enumeration and no Monte Carlo sign problem.

Four core workflows share the Layer-1 Riemannian `Manifold` protocol, compiled solvers in `minimizers/`, and drivers in `driver/`:

1. **Ground states:** Imaginary-time flow and compiled Riemannian optimizers (`RiemannianBB`, `RiemannianArmijo`, `RiemannianCG`, `LBFGS`) on Gaussian, Slater, spin, quartet, and composite manifolds; Cayley geodesics on pure fermionic manifolds ($\Gamma_f^2 = \Gamma_f$); rank-growth LCGS solvers (`VarPro`, `GreedyFED`, `BoutinBauer`); and pole-free Chart B Schur solvers.
2. **Finite temperature:** Variational free energy $F(\rho) = \mathrm{tr}(\rho H) - T S(\rho)$ via `driver.FreeEnergy` on thermal Gaussian and `CanonicalSpinSlater` states, exact Gram-matrix entropies on `GaussianMixture`, and the exact $O(L^3)$ open transverse-field Ising reference (`models.ising`).
3. **Real-time and open dynamics:** Autonomous and time-dependent TDVP in `driver.RealTime` under Lagrangian, McLachlan, Kählerized, and conserved-quantity projections built from $2\langle V_\mu | V_\nu \rangle = g_{\mu\nu} + i\omega_{\mu\nu}$, integrated with RK4, implicit midpoint, GL4, or Diffrax; plus mixed-state Lindblad TDVP (`gaussian.lindblad`, `models.wigner_vmg`).
4. **Excitations, response, entanglement, and ED cross-checks:** Tangent-space BdG spectra, $O(N)$ Woodbury and Krylov response, implicit branch derivatives, common-tangent coexistence, exact and spin-1 MC Rényi-2 entanglement, pure-JAX exact Fock ED (`gaussianx.fock`), and optional external ED (`gaussianx.ed`) and MPS (`gaussianx.tn`) backends.

All states, operators, and transformations are frozen JAX PyTrees compatible with `jax.jit`, `jax.vmap`, and autodiff.

## Installation and optional extras

Core dependencies are `jax`, `equinox`, `numpy`, `optimistix`, `lineax`, `optax`, `fermix>=0.2.0`, and `msgspec`. Add extras as needed:

| Extra | Packages | Purpose |
|---|---|---|
| `.[solvers]` | `diffrax` | Adaptive ODE integration via `driver.diffeqsolve` |
| `.[reference]` | `pfapack` | Independent CPU Pfaffian cross-checks |
| `.[tn]` | `quimb`, `cotengra` | Non-Gaussian MPS (`gaussianx.tn.QuimbMPSBackend`, DMRG2, 2-site TDVP) |
| `.[ed]` | `netket` | External sparse Lanczos ED bridge (`gaussianx.ed.NetKetEDBackend`) |
| `.[quspin]` | `quspin` | Symmetry-sector sparse ED bridge (`gaussianx.ed.QuSpinEDBackend`) |
| `.[figures]` | `matplotlib` | Figure styling (`gaussianx.plotting`) |
| `.[benchmarks]` | `figures`, `solvers`, `pandas`, `tyro` | Reproduction scripts under `benchmarks/` |
| `.[docs]` | `mkdocs`, `mkdocs-material`, `mkdocstrings`, `mkdocs-gen-files`, `mkdocs-jupyter` | Local docs site and notebooks |
| `.[test]` | `pytest`, `diffrax` | Unit and contract tests |

Short scripts in [`examples/`](examples/README.md) finish in seconds on CPU:

```sh
.venv/bin/python examples/oscillator.py
.venv/bin/python examples/hubbard.py
.venv/bin/python examples/moving_frame.py
```

## Minimal examples

Enable 64-bit precision with `with jax.enable_x64():` for optimization, symplectic evolution, and spectra.

### Interacting fermions: ground state, quench, and excitations

Solve the half-filled 8-site spinless $t\text{--}V$ chain, quench the interaction to zero with symplectic `gl4`, and compute tangent excitations:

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

### Non-Gaussian state: finite temperature and moving-frame dynamics

Minimize the free energy of a 2-site density–phonon model in a Lang–Firsov frame, then evolve a `ConditionalWeyl` state in real time:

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

For runnable notebooks on custom Hamiltonians, non-Kähler manifolds, Berry phases, LCGS, NGSMPS, and experiments, see [Quickstart](docs/user_guide/quickstart.ipynb), [Writing a New Model](docs/user_guide/new_model.ipynb), [Gaussian Superpositions (LCGS)](docs/user_guide/lcgs.ipynb), [Non-Gaussian MPS (`[tn]`)](docs/user_guide/ngsmps.ipynb), and [Reproducible Experiments](docs/user_guide/experiments.ipynb).

## Architecture and package map

Packages form a five-layer DAG checked by AST tests (see [Architecture](docs/user_guide/architecture.md)).

![gaussianx five-layer dependency architecture](docs/assets/architecture/layers_dag.svg)

| Package | Contents |
|---|---|
| [`dynamics`](src/gaussianx/dynamics.py), [`lattice`](src/gaussianx/lattice.py), [`quadrature`](src/gaussianx/quadrature.py) | Retraction-aware steppers (`rk4_step`, `midpoint_step`, `gl4_step`, `fixed_point`); periodic, tilted, open, and folded lattices; Gauss–Legendre, log-mapped, composite, and Gauss–Hermite quadrature grids. |
| [`operator`](src/gaussianx/operator/) | `OperatorWord`/`OperatorSum` [IR](src/gaussianx/operator/terms.py), [contraction engine](src/gaussianx/operator/contraction.py) (including zero-Fock-basis `energy_variance` and off-diagonal `matrix_element`), and analytic Hamiltonians ([quadratic](src/gaussianx/operator/quadratic.py), [Hubbard](src/gaussianx/operator/hubbard.py), [Fock-space Hubbard](src/gaussianx/operator/fock_hubbard.py), [Bose–Hubbard](src/gaussianx/operator/bose_hubbard.py), [spin](src/gaussianx/operator/spin.py), [1+1D gauge models](src/gaussianx/operator/schwinger.py), [coupled systems and `InFrame`](src/gaussianx/operator/coupled.py)). |
| [`vqs`](src/gaussianx/vqs/) | Variational PyTrees: [Gaussian states and phased kets](src/gaussianx/vqs/gaussian.py), [quartet states](src/gaussianx/vqs/quartet.py) (`QuartetGaussian`), [Bloch bosons](src/gaussianx/vqs/bloch_boson.py), [Slater states](src/gaussianx/vqs/slater.py) (`SpinSlater`, `CanonicalSpinSlater`), [LCGS and symmetry projections](src/gaussianx/vqs/gaussian_sum.py) (`SlaterKet`, `HFBKet`, `GaussianSum`, `GaussianMixture`, `SymmetryProjectedState`), [Wigner multi-Gaussian states](src/gaussianx/vqs/wigner_sum.py) (`WignerGaussianSum`), [$\mathrm{SU}(2)/\mathrm{SU}(d)$ coherent and cluster states](src/gaussianx/vqs/coherent.py), [exact sectors](src/gaussianx/vqs/exact_sector.py), [matter-backend protocol](src/gaussianx/vqs/matter_backend.py), [composite states](src/gaussianx/vqs/composite.py). |
| [`transformations`](src/gaussianx/transformations/) | Unitary and filter pullbacks: [Cartan entanglers and parity filters](src/gaussianx/transformations/cartan.py), [parity decoupling](src/gaussianx/transformations/parity.py), [1+1D Gauss-law elimination](src/gaussianx/transformations/gauge_1d.py), [spin-controlled rotations](src/gaussianx/transformations/fock_unitary.py), Lang–Firsov / Weyl / conditional Weyl displacements, [composition](src/gaussianx/transformations/composition.py), [coordinates](src/gaussianx/transformations/coordinates.py), and [rotor maps](src/gaussianx/transformations/rotor.py). |
| [`geometry`](src/gaussianx/geometry/) | Riemannian and non-Kähler geometry: [manifold protocols and retractions](src/gaussianx/geometry/manifolds.py), [tangent $(g, \omega)$, `safe_svd`, Daleckii–Krein](src/gaussianx/geometry/tangent.py), [Lagrangian, McLachlan, Kählerized, and conserved flows](src/gaussianx/geometry/projection.py), [horizontal lifts](src/gaussianx/geometry/horizontal.py), [Berry phase](src/gaussianx/geometry/phase.py), [Krylov/Lanczos](src/gaussianx/geometry/krylov.py), and [Chart B Schur QSK](src/gaussianx/geometry/spin_cartan.py). |
| [`group`](src/gaussianx/group/) | Compact Lie-group primitives: [$\mathrm{SU}(2)$ quaternions and twisted moments](src/gaussianx/group/su2.py) and [$\mathrm{SU}(d)$ coherent states](src/gaussianx/group/sun.py). |
| [`gaussian`](src/gaussianx/gaussian/) | Bosonic and fermionic covariances, [Lindblad FGS kernels](src/gaussianx/gaussian/lindblad.py), [Wigner phase-space kernels](src/gaussianx/gaussian/wigner.py), [canonical fixed-count DP](src/gaussianx/gaussian/canonical.py), [Fock-basis Slater overlaps](src/gaussianx/gaussian/fock_slater.py), Wick contractions, [bi-Gaussian transitions](src/gaussianx/gaussian/transition.py), [bosonic twists](src/gaussianx/gaussian/boson_twist.py), [fermionic twists](src/gaussianx/gaussian/fermion_twist.py), `fermix`-backed $O(n^2)$-AD [Pfaffians and determinants](src/gaussianx/gaussian/pfaffian.py), [metaplectic lifts](src/gaussianx/gaussian/metaplectic.py), [Jordan–Wigner strings](src/gaussianx/gaussian/strings.py), overlaps, and [position kernels](src/gaussianx/gaussian/position.py). |
| [`driver`](src/gaussianx/driver/) | [Evolution and relaxation drivers](src/gaussianx/driver/evolution.py) (`RealTime`, `ImaginaryTime`, `GroundState`, `FreeEnergy`, `diffeqsolve`) over [compiled scans](src/gaussianx/driver/_loops.py). |
| [`fock`](src/gaussianx/fock/) | Pure-JAX exact Fock engine: [Hilbert spaces](src/gaussianx/fock/spaces.py) (`FermionFock`, `BosonFock`, `SpinFock`, `ProductSpace`), [operator compiler](src/gaussianx/fock/compile.py), [state lifting](src/gaussianx/fock/lift.py), and [eigensolvers, time evolution, and partial traces](src/gaussianx/fock/solve.py). |
| [`minimizers`](src/gaussianx/minimizers/), [`solvers`](src/gaussianx/solvers.py) | Unified `minimize()`: [L-BFGS](src/gaussianx/minimizers/lbfgs.py), [Riemannian solvers](src/gaussianx/minimizers/riemannian.py) (`RiemannianBB`, `RiemannianArmijo`, `RiemannianCG`, `fermion_cayley_bb`, `grassmann_rcg`), [LCGS solvers](src/gaussianx/minimizers/lcgs.py) (`VarPro`, `GreedyFED`, `BoutinBauer`), and line-searched Newton / root finding. |
| [`observable`](src/gaussianx/observable/) | [Implicit and dynamical response](src/gaussianx/observable/response.py), [$O(N)$ Woodbury and Krylov spectra](src/gaussianx/observable/low_rank.py), [exact and spin-1 MC Rényi-2 entanglement](src/gaussianx/observable/entanglement.py), [Gaussian EoP & CoP purification optimization](src/gaussianx/observable/purification.py), [pairing witnesses](src/gaussianx/observable/pairing.py), [retarded spectra](src/gaussianx/observable/spectra.py), [coexistence tangents](src/gaussianx/observable/coexistence.py), and [tangent excitations](src/gaussianx/observable/tangent.py). |
| [`models`](src/gaussianx/models/) | Specialized models: [Holstein](src/gaussianx/models/holstein/), [Bose–Hubbard](src/gaussianx/models/bose_hubbard.py), [Kraus–Hubbard](src/gaussianx/models/kraus_hubbard.py), [Hubbard FED](src/gaussianx/models/hubbard_fed.py), [2D $t\text{--}V$ beyond-MF](src/gaussianx/models/tv_beyond_mf.py), [Wigner VMG](src/gaussianx/models/wigner_vmg.py), [Gaussian purification](src/gaussianx/models/gaussian_purification.py), [open Ising](src/gaussianx/models/ising.py), [QSK](src/gaussianx/models/qsk.py), [1+1D LGT](src/gaussianx/models/lgt.py), [parity Kondo](src/gaussianx/models/kondo_parity/), [Anderson–Holstein](src/gaussianx/models/anderson_holstein.py), [Bose polaron](src/gaussianx/models/bose_polaron/), [bosonic Kondo](src/gaussianx/models/boson_kondo.py), [Fermi polaron](src/gaussianx/models/fermi_polaron/), [NGSED](src/gaussianx/models/ngsed.py), [Dicke–Ising](src/gaussianx/models/dicke_ising.py), [Rabi–Hubbard](src/gaussianx/models/rabi_hubbard.py), [polaron](src/gaussianx/models/polaron.py), [impurity](src/gaussianx/models/impurity.py), [ions](src/gaussianx/models/ions.py), [helium](src/gaussianx/models/helium.py). |
| [`experiment`](src/gaussianx/experiment/) | Content-addressed experiment store (`Config`, `Choice`, `Resources`, SHA-256 `Run` directories, checkpoints, `cache_or_run`, and lazy `tyro` CLI). |
| [`tn`](src/gaussianx/tn/), [`ed`](src/gaussianx/ed/) | Optional leaf adapters: `quimb` Non-Gaussian MPS (`gaussianx[tn]`) and external sparse ED bridges (`gaussianx[ed]`, `gaussianx[quspin]`). |
| [`plotting`](src/gaussianx/plotting.py) | Matplotlib style context (`style()`), zero-centered diverging colormap (`signed_colors()`), and deterministic PDF export (`savepdf()`). |

## Benchmarks and literature reproductions

The `benchmarks/` directory reproduces published Gaussian and non-Gaussian studies against exact diagonalization, Bethe ansatz, and perturbation theory. Browse one-to-one figure comparisons on [sirui-lu.com/gaussianx/benchmarks/](https://sirui-lu.com/gaussianx/benchmarks/) or inspect datasets in [benchmarks/README.md](benchmarks/README.md).

| Physical domain | Reproduced calculations | Directory |
|---|---|---|
| Electron–phonon and BCS | $50\times 50$ Holstein phase diagram, finite-$T$ coexistence boundaries, and $50\times 50$ attractive Hubbard BCS ($T_c/t = 0.20558759$) | [holstein](benchmarks/holstein/README.md), [shi_bcs](benchmarks/shi_bcs/README.md), [coexistence](benchmarks/coexistence/boundaries/README.md) |
| Bose–Hubbard TDVP | Bloch bosonic Gaussian ground states, Higgs and Goldstone dispersions up to $41^3$ sites, and Beliaev damping (Guaita et al. 1907.04837) | [bose_hubbard](benchmarks/bose_hubbard/README.md) |
| Non-Kähler geometry and $U_3$ | Lagrangian, McLachlan, and Kählerized TDVP, Berry phase, Kähler Schmidt bipartitions, and $\mathrm{Mp}(2N)/\mathrm{Spin}(2N)$ lifts (Hackl et al. 2004.01015, Guaita et al. 2409.11628) | [geometry](benchmarks/geometry/README.md), [foundations](benchmarks/foundations/README.md) |
| Quantum Sherrington–Kirkpatrick | Chart B generalized coherent states, $\chi_{\mathrm{sg}}$, volume-law Rényi-2 entanglement up to $N = 200$, and thermal Chart B (Schindler et al. 2204.02923) | [qsk](benchmarks/qsk/README.md) |
| 1+1D lattice gauge theories | Gauss-law-eliminated $\mathrm{U}(1)$ Schwinger and $\mathrm{SU}(2)$ ground states, string tension, and string breaking (Sala et al. 1805.05190, 1811.04899) | [lgt](benchmarks/lgt/README.md) |
| Parity-decoupled impurities | 1D Kondo QPT ($L = 200$), Kondo quench ($L = 151$), 1D/2D SC-Kondo YSR and $\pi$-shift, Anderson–Holstein THz-STM junction, and DC/AC Josephson transport | [parity_impurity](benchmarks/parity_impurity/README.md) |
| Polarons and bosonic Kondo | 3D LLP and beyond-Bogoliubov Bose polaron, 1D/2D Fermi polaron, and Rydberg / bosonic Kondo impurity ($N_b = 80$) | [bose_polaron](benchmarks/bose_polaron/README.md), [fermi_polaron](benchmarks/fermi_polaron/README.md), [boson_kondo](benchmarks/boson_kondo/README.md) |
| Hubbard–Holstein NGSED and NGSMPS | Ground-state phases and pump dynamics on 8- and 10-site clusters ($D = 63{,}504$; Wang et al. 1910.01792, 2101.03495) and real-space NGSMPS (Jiang & Shi 2607.08176) | [ngsed](benchmarks/ngsed/README.md), [ngsmps](benchmarks/ngsmps/README.md) |
| Dicke and Dicke–Ising NGS-DMRG | Pure Dicke and 1D periodic Dicke–Ising phase diagram (AFM-SP coexistence, tricritical point), $1/N$ error scaling ($N = 10\text{–}100$), and Fock cutoff convergence (Mendonça et al. 2607.17934) | [dicke_ising](benchmarks/dicke_ising/README.md) |
| Trapped-ion Rabi–Hubbard | Calibrated $^{171}\mathrm{Yb}^+$ QPT scaling ($N = 2\text{–}20$), exact Fock & Holstein–Primakoff dynamics, and zero-cutoff moving-frame TD-NGSMPS up to $N = 16$ (Mei et al. 2110.03227) | [rabi_hubbard](benchmarks/rabi_hubbard/README.md) |
| Linear combinations of Gaussian states | 2D $t\text{--}V$ Krylov & Gaussian sampling (2611.19313), 2D Hubbard $\mathrm{SU}(2)\times T_{\mathbf{r}}\times D_4$ FED (1408.2567), Boutin–Bauer SIAM/2CK (2105.01088), bosonic qubits (2103.05530), and Wigner VMG Lindblad dynamics (2507.14076) | [lcgs_fermion](benchmarks/lcgs_fermion/README.md), [lcgs_impurity](benchmarks/lcgs_impurity/README.md), [lcgs_boson](benchmarks/lcgs_boson/README.md) |
| Fermi–Hubbard (gHFT, Quartet & Lindblad) | $10\times 10$ gHFT homogeneous, thermal, trapped, and ramp dynamics (1005.5284), repulsive $\mathrm{FSBS}_4$ pairing (1305.4577), and dissipative Lindblad TDVP (1206.3102) | [kraus_hubbard](benchmarks/kraus_hubbard/README.md) |

## Documentation, testing, and conventions

Preview the docs site locally:

```sh
uv pip install -e '.[docs]'
.venv/bin/mkdocs serve --watch src
```

Run the test suite:

```sh
uv pip install -e '.[test]'
.venv/bin/python -m pytest -q
```

Conventions for basis order, covariance signs, and entropy units live in [NOTATION.md](NOTATION.md). Contributor rules and test commands live in [AGENTS.md](AGENTS.md).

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

If you use gaussianx in your research, use GitHub's **Cite this repository** button (backed by [`CITATION.cff`](CITATION.cff)) and cite the original method papers under [`benchmarks/`](benchmarks/README.md).

## License

gaussianx is released under the [Apache License 2.0](LICENSE).
