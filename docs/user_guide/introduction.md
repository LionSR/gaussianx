# Introduction to Methods & Capabilities

This page explains what `gaussianx` does, why its methods work, and which physics problems it is built to solve. You do not need prior background in Gaussian states or variational geometry to read it.

If you want to run code right away, jump to [Quickstart](quickstart.ipynb).

---

## Why variational Gaussian and non-Gaussian methods?

Quantum many-body physics has a simple size problem. A system of $N$ spins or fermions lives in a Hilbert space of size $2^N$. A lattice of $N$ bosonic modes is infinite-dimensional, and even a modest cutoff of $10$ bosons per site has $10^N$ states.

Three standard tools attack this problem, each with its own wall:

- **Exact diagonalization (ED)** is exact, but runs out of memory around $16\text{–}20$ sites.
- **Quantum Monte Carlo (QMC)** reaches large lattices for sign-free equilibrium models, but hits the sign problem for doped fermions, frustrated spins, and real-time dynamics.
- **Tensor networks (MPS / DMRG)** excel in 1D with low entanglement, but slow down in 2D, under rapid entanglement growth after a quench, or with many bosons per site.

`gaussianx` takes a different path. Instead of storing $2^N$ amplitudes or sampling stochastically, it represents a quantum state with a small set of smooth parameters (often $O(N^2)$ numbers). It then computes energies, forces, and observables **deterministically in closed form**—using Wick's theorem, Pfaffians, and phase-space integrals—inside compiled JAX (`jax.jit`, `jax.vmap`, automatic differentiation, CPU and GPU).

There is no sign problem, no Fock truncation for bosons, and real-time dynamics uses the same code as ground states.

<div class="doc-figure" markdown="1">
<div class="doc-figure-canvas" markdown="1">

[![gaussianx Variational Methods and Problem Map](../assets/user_guide/methods_map.svg)](../assets/user_guide/methods_map.svg)

</div>
<div class="doc-figure-caption" markdown="1">

How `gaussianx` extends simple $O(N^2)$ Gaussian states along four complementary directions—non-Gaussian transformations, multi-Gaussian superpositions, phase-space Lindblad dynamics, and hybrid exact/MPS matter—all feeding one unified set of JAX solvers.

</div>
</div>

---

## What problems can `gaussianx` solve?

You can ask six main physical questions across bosonic, fermionic, spin, lattice gauge, polaron, and impurity models:

1. **Ground states and phase diagrams:** Minimize energy $\langle \Psi | H | \Psi \rangle$ using imaginary-time flow or Riemannian optimizers (`driver.GroundState`, `minimizers.minimize`). Map competing orders such as superconductivity, charge-density waves, antiferromagnetism, and spin glasses.
2. **Finite-temperature equilibrium:** Minimize the variational free energy $F(\rho) = \mathrm{tr}(\rho H) - T S(\rho)$ (`driver.FreeEnergy`), compute exact thermal entropies, and trace first-order phase coexistence (`observable.coexistence`).
3. **Real-time quantum dynamics:** Evolve closed systems after a quench, a parameter ramp, or a time-dependent pulse $H(t)$ (`driver.RealTime`) using RK4, symplectic implicit midpoint, or 4th-order Gauss–Legendre (`gl4`).
4. **Open quantum systems and bosonic qubits:** Solve Lindblad master equations in Wigner phase space (`models.wigner_vmg`) or with open fermionic Gaussian states (`gaussian.lindblad`), and simulate bosonic GKP/cat qubits and CPTP channels.
5. **Excitations and linear response:** Linearize the variational equations of motion around a ground state (`observable.tangent.linearize`) to get collective modes (Higgs, Goldstone, polarons), spectral functions, and $O(N)$ dynamical susceptibilities (`observable.low_rank`, `observable.response`).
6. **Entanglement and exact checks:** Compute von Neumann and Rényi-2 subsystem entropies (`observable.entanglement`) and cross-check small systems against built-in exact Fock diagonalization (`gaussianx.fock`).

### Systems and typical scales

| Physical system | Typical problems solved | Typical scale in `gaussianx` | Benchmarks |
|---|---|---|---|
| **Electron–phonon & superconductors** | Holstein/SSH polarons, 2D SC–CDW competition, thermal coexistence, pump-probe melting | $50\times 50$ lattices (Gaussian/NGS); 10-site clusters ($D = 63{,}504$, NGSED); 2D cylinders (NGSMPS) | [Shi 2018](../benchmarks/electron_phonon/shi_2018_ngs.md), [Shi 2020](../benchmarks/electron_phonon/shi_2020_thermal.md), [Wang 2020/2021](../benchmarks/electron_phonon/wang_2020_ngsed.md), [Jiang 2026](../benchmarks/electron_phonon/jiang_2026_ngsmps.md) |
| **Interacting fermions & 2D Hubbard** | Symmetry-projected ground states, $t\text{--}V$ Krylov eigenstates, beyond-Gaussian repulsive pairing, BEC–BCS ramps | $10\times 10$ gHFT & $\mathrm{FSBS}_4$; $4\times 4$ to $6\times 6$ $\mathrm{SU}(2)\times T_{\mathbf{r}}\times D_4$ FED; $L \le 18$ thermal $t\text{--}V$ | [Rodríguez-Guzmán 2014](../benchmarks/lcgs/rodriguez_guzman_2014_fed.md), [Cruz 2026](../benchmarks/lcgs/cruz_2026_beyond_mf.md), [Kraus–Cirac](../benchmarks/fermi_hubbard/kraus_hubbard.md) |
| **Interacting bosons & cavities** | Bose–Hubbard Higgs/Goldstone spectra, Beliaev damping, Kerr cat revivals, driven-dissipative 2D criticality | Up to $41^3 = 68{,}921$ sites (Bloch Gaussian TDVP); multi-mode Wigner VMG | [Guaita 2019](../benchmarks/bosonic_geometry/guaita_2019_bose_hubbard.md), [Tosca 2025](../benchmarks/lcgs/tosca_2025_vmg.md), [Bourassa 2021](../benchmarks/lcgs/bourassa_2021_bosonic.md) |
| **Quantum impurities & transport** | Kondo screening clouds, Yu–Shiba–Rusinov states, two-channel Kondo, THz-STM junctions, DC/AC Josephson currents | $L = 60\text{–}200$ 1D leads; $41\times 41$ 2D superconducting baths | [Ashida 2018](../benchmarks/impurities/ashida_2018_kondo.md), [Shi 2019](../benchmarks/impurities/shi_2019_anderson_holstein.md), [Boutin 2021](../benchmarks/lcgs/boutin_bauer_2021_impurity.md), [Wei 2025](../benchmarks/impurities/wei_2025_sc_kondo.md) |
| **Continuum polarons & Rydberg impurities** | 3D Bose polaron & Efimov clusters, 1D/2D Fermi polaron–molecule transitions, RF/Ramsey spectra | 3D radial momentum grids ($N_k \sim 64\text{–}200$); $N_b = 80$ Rydberg baths | [Christianen 2022/2023](../benchmarks/polarons/christianen_bose_polaron.md), [Ashida 2019](../benchmarks/polarons/ashida_2019_boson_kondo.md), [Dolgirev/Qu](../benchmarks/polarons/dolgirev_qu_fermi_polaron.md) |
| **Spins, trapped ions & 1+1D LGT** | Quantum Sherrington–Kirkpatrick spin glass, trapped-ion domain walls, $\mathrm{U}(1)$ Schwinger & $\mathrm{SU}(2)$ string breaking | $N = 200$ all-to-all spins; $N = 48\text{–}96$ ions; $N = 100\text{–}640$ gauge sites | [Schindler 2022](../benchmarks/spin_glasses/schindler_2022_qsk.md), [Knörzer 2021](../benchmarks/electron_phonon/knoerzer_2021_ions.md), [Sala 2018](../benchmarks/lgt/sala_2018_lgt.md) |

!!! info "When to use a different tool"
    `gaussianx` is variational. It works best when a Gaussian state, a structured disentangler, or a modest sum of Gaussians captures the physics.
    - For arbitrary strongly entangled 1D chains where bond dimension is small, use a dedicated MPS library (`ITensor`, `TeNPy`, or `quimb`—which also plugs into `gaussianx[tn]`).
    - For general 2D neural quantum states with variational Monte Carlo, use `NetKet` (which plugs into `gaussianx[ed]`).
    - For small open quantum circuits and textbook master equations with explicit Fock matrices, use `QuTiP` (or `gaussianx.fock` for pure-JAX exact checks).

---

## Entry-level guide to the six core methods

### 1. Gaussian states (`BosonGaussian`, `FermionGaussian`, `SpinSlater`)

A **Gaussian state** is the quantum version of a normal distribution. It is completely fixed by its first moments (mean displacements $\Delta_R$) and second moments (the $2N \times 2N$ covariance matrix $\Gamma$). Every higher correlation breaks into products of 2-point functions by **Wick's theorem**.

- For **bosons**, Gaussian states include coherent states, squeezed states, and thermal states of coupled oscillators.
- For **fermions**, Gaussian states include Slater determinants (Hartree–Fock) and paired BCS / Bogoliubov states (Hartree–Fock–Bogoliubov).
- **Cost:** Storing $\Gamma$ takes $O(N^2)$ numbers instead of $2^N$. For translation-invariant lattices (`BlochBosonGaussian`), momentum blocks drop this to $O(N)$.
- **Limit:** A single Gaussian state cannot represent strong local repulsion (such as Mott physics), cat-state Wigner negativity, or multi-reference superpositions. That is why the next four methods exist.

### 2. Non-Gaussian transformations (`NonGaussian`: $|\Psi\rangle = U(\xi_u)|\Psi_G\rangle$)

Many hard models become nearly Gaussian after one smart change of basis. A **non-Gaussian transformation** applies a parameterized unitary $U(\xi_u)$ to a Gaussian reference state:

$$
|\Psi(\xi)\rangle = U(\xi_u)\,|\Psi_G(\xi_g)\rangle,
\qquad
\rho(\xi) = U(\xi_u)\,\rho_G(\xi_g)\,U(\xi_u)^\dagger.
$$

The key idea is **symbolic pullback**: instead of building a $2^N \times 2^N$ matrix for $U$, `gaussianx` transforms the Hamiltonian analytically into the rotated frame,

$$
\tilde{H}(\xi_u) = U(\xi_u)^\dagger H U(\xi_u),
$$

and contracts $\tilde{H}$ against the Gaussian state $|\Psi_G\rangle$. At finite temperature, unitary $U$ leaves the entropy unchanged: $S(\rho) = S(\rho_G)$.

Built-in transformations cover the major physical tricks in the literature:

- **Lang–Firsov & conditional Weyl (`WeylLangFirsov`, `ConditionalWeyl`):** Dress electrons or spins with a phonon cloud (Holstein, SSH, trapped ions, Anderson–Holstein).
- **Lee–Low–Pines (LLP) frame (`models.bose_polaron`, `models.fermi_polaron`, `models.polaron`):** Move into the rest frame of a mobile impurity so total momentum is exact.
- **Parity decoupling (`SpinParityDecoupling`, `AndersonParity`, `BosonParityDecoupling`):** Use a conserved $\mathbb{Z}_2$ symmetry to map a spin impurity coupled to a bath into a pure bath problem with one extra twist operator.
- **1+1D Gauss-law elimination (`GaussLawElimination1D`):** Integrate out gauge fields exactly in $\mathrm{U}(1)$ and $\mathrm{SU}(2)$ lattice gauge theories, leaving pure matter with long-range interactions.
- **Cartan phase entanglers (`CartanPhase`, `models.qsk`):** Apply all-to-all Ising phases $\exp(-i\sum_{ij} M_{ij} S_i^z S_j^z)$ to spin coherent states for spin glasses.

### 3. Linear combinations & mixtures of Gaussians (`GaussianSum`, `SymmetryProjectedState`, `GaussianMixture`)

When one rotated Gaussian state still misses correlations or breaks a symmetry, `gaussianx` forms a **superposition** of $M$ Gaussian branches or a **convex thermal mixture**:

$$
|\Psi\rangle = \sum_{a=1}^{M} c_a\,|\phi_a\rangle,
\qquad
\rho = \sum_{a=1}^{M} p_a\,|\phi_a\rangle\langle\phi_a|.
$$

- **Exact overlaps and matrix elements:** `gaussian.transition` computes off-diagonal overlaps $\langle \phi_a | \phi_b \rangle$ and operator contractions analytically (using `fermix` determinants, Löwdin SVD cofactors, Robledo Pfaffians, or Siegel–Cayley bosonic formulas). Even at exact orthogonality ($\langle \phi_a | \phi_b \rangle = 0$), gradients stay smooth and finite.
- **Built-in error bar:** `operator.contraction.energy_variance` computes the exact energy variance $\mathrm{Var}(H) = \langle H^2 \rangle - \langle H \rangle^2$ without building a Fock basis. You can extrapolate energy directly to $\mathrm{Var}(H) \to 0$.
- **Symmetry restoration (`SymmetryProjectedState`):** Project onto fixed lattice momentum ($T_{\mathbf{r}}$), point group ($D_4$), total spin ($\mathrm{SU}(2)$ via Wigner small-$d$ quadrature), particle number ($\mathrm{U}(1)$), or parity in $O(Q)$ group points instead of $O(Q^2)$ pairs.
- **Exact mixture entropy:** Because $\rho$ has rank at most $M$, its von Neumann entropy comes directly from the $M\times M$ weighted Gram matrix $G_{ab} = \sqrt{p_a p_b}\langle \phi_a | \phi_b \rangle$.

See the runnable [LCGS notebook](lcgs.ipynb) and the [LCGS benchmark overview](../benchmarks/lcgs/gaussian_superpositions.md).

### 4. Phase-space & open quantum systems (`WignerGaussianSum`, `gaussian.lindblad`)

Open bosonic systems (driven cavities, Kerr parametric oscillators, bosonic error-correcting qubits) can have large photon numbers and strong Wigner negativity. Truncating the Fock basis fails quickly as the mode count $M$ grows.

- **Wigner multi-Gaussian states (`WignerGaussianSum`):** Represent the Wigner function as a sum of $N_G$ complex-centered Gaussian functions in $2M$-dimensional phase space. Complex centers create sinusoidal oscillations, capturing deep Wigner negativity (cat states, GKP grids, Fock states) analytically.
- **Analytical Lindblad AD-TDVP (`models.wigner_vmg`):** All phase-space integrals for the geometric tensor $T$ and Lindbladian force $\mathbf{V}$ are exact Gaussian integrals evaluated via JAX autodiff. No Fock truncation and no Monte Carlo noise.
- **Open fermionic Gaussian states (`gaussian.lindblad`):** Evolve mixed fermionic covariance matrices under quadratic or jump-operator Lindblad dissipation using Gaussified TDVP.

### 5. Hybrid correlated matter + Gaussian bosons (`NGSED`, `NGSMPS`, `QuartetGaussian`)

When electrons interact strongly *and* couple to many phonons (like the 2D Hubbard–Holstein model), Gaussian electrons miss Mott physics while pure ED or MPS struggles with the huge phonon Hilbert space.

- **NGSED (`ExactMatterBackend`) & NGSMPS (`QuimbMPSBackend`):** Factor the state in the Lang–Firsov frame into correlated electrons (solved by Lanczos ED or DMRG/TDVP MPS) times a Gaussian phonon state:
  $$|\Psi\rangle = U_{\mathrm{LF}}(\boldsymbol{\lambda})\,|\Psi_{\mathrm{matter}}\rangle \otimes |\Psi_{\mathrm{ph}}\rangle.$$
  Partial contraction over the phonons gives an effective electron-only Hubbard Hamiltonian, which alternates with updates of the phonon displacement, squeezing, and polaron shift $\boldsymbol{\lambda}$.
- **Quartet states (`QuartetGaussian` / $\mathrm{FSBS}_4$):** Rotate four-fermion entangled blocks by a single-particle orthogonal matrix $O \in \mathrm{O}(2M)$. This goes past the Gaussian no-pairing theorem on the repulsive 2D Hubbard model while keeping energy evaluation polynomial in $M$.

### 6. Variational dynamics (TDVP) and excitations (`driver.RealTime`, `observable.tangent`)

To evolve a parameterized state $|\Psi(\boldsymbol{\theta})\rangle$ in real time, `gaussianx` projects the Schrödinger equation $i\partial_t |\Psi\rangle = H |\Psi\rangle$ onto the tangent space of the variational manifold.

The tangent inner product defines two geometric objects: the real metric $g_{\mu\nu}$ and the symplectic form $\omega_{\mu\nu}$, via $2\langle \partial_\mu \Psi | \partial_\nu \Psi \rangle = g_{\mu\nu} + i\omega_{\mu\nu}$.

- **Kähler manifolds** (like standard Gaussian states or `GaussianSum`): the three standard variational principles—Dirac–Frenkel, McLachlan, and Lagrangian—all agree and conserve energy automatically.
- **Non-Kähler manifolds** (like constrained submanifolds or moving frames): the three principles differ (`principle="lagrangian"`, `"mclachlan"`, `"kahlerized"`, or energy-conserving `conserve=(H,)`). `gaussianx` supports all of them through one `tangent_geometry()` hook.
- **Collective excitations:** Linearizing the TDVP flow around a ground state yields the collective excitation frequencies (Higgs, Goldstone, Bogoliubov modes) and dynamical response functions $\chi(\omega)$ directly through `observable.tangent.linearize` and `observable.low_rank`.

---

## Which method should I pick?

| Your problem | Start here | Upgrade if you need more accuracy | Tutorial / Example |
|---|---|---|---|
| Free or weakly interacting bosons / fermions | `BosonGaussian`, `FermionGaussian`, `BlochBosonGaussian` | `GaussianSum` or `SymmetryProjectedState` | [Quickstart](quickstart.ipynb) |
| Electrons or spins + phonons | `NonGaussian(..., WeylLangFirsov)` | `ExactMatterBackend` (NGSED) or `QuimbMPSBackend` (NGSMPS) | [NGSMPS](ngsmps.ipynb) |
| Magnetic impurity in a metal or superconductor | `SpinParityDecoupling` + `FermionGaussian` | `GaussianSum` (`strategy="boutin_bauer"`) | [Ashida 2018](../benchmarks/impurities/ashida_2018_kondo.md), [Boutin 2021](../benchmarks/lcgs/boutin_bauer_2021_impurity.md) |
| Repulsive 2D Hubbard or $t\text{--}V$ model | `SpinSlater` + `project_su2_spin` / `GaussianSum` | Increase rank $M$ or use `QuartetGaussian` ($\mathrm{FSBS}_4$) | [LCGS](lcgs.ipynb), [Rodríguez-Guzmán 2014](../benchmarks/lcgs/rodriguez_guzman_2014_fed.md) |
| Open bosonic cavities, Kerr cats, or GKP qubits | `WignerGaussianSum` (`models.wigner_vmg`) | Increase Gaussian count $N_G$ or use dense Cholesky covariance | [Tosca 2025](../benchmarks/lcgs/tosca_2025_vmg.md), [Bourassa 2021](../benchmarks/lcgs/bourassa_2021_bosonic.md) |
| Custom variational ansatz or new Hamiltonian | `OperatorSum` or custom PyTree with `energy()` | Implement `tangent_geometry()` for non-Kähler TDVP | [Writing a New Model](new_model.ipynb) |
| Small-system sanity check ($N \lesssim 12$) | `gaussianx.fock` (`FermionFock`, `BosonFock`, `SpinFock`) | Optional `gaussianx.ed` (`NetKetEDBackend`, `QuSpinEDBackend`) | [Quickstart](quickstart.ipynb) |

---

## Next steps

- **[Quickstart](quickstart.ipynb):** Run a ground state, a real-time quench, and checkpointing in five minutes.
- **[Architecture](architecture.md):** See how the five package layers fit together.
- **[Benchmarks](../benchmarks/index.md):** Browse one-to-one reproductions of 32 papers across all six method families.
- **[Notation](../notation.md):** Check basis ordering, covariance signs, and units.
