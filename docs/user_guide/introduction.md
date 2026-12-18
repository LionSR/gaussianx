# Introduction to methods { #introduction-to-methods-capabilities }

How much of a quantum state do you need to predict a measurement? In the [quickstart](quickstart.ipynb), a single matrix tells you how the density on an eight-site ring changes after you switch off the interaction.

## Why start with a Gaussian state? { #why-variational-gaussian-and-non-gaussian-methods }

A general pure state of $N$ fermionic modes has $2^N$ amplitudes in the occupation basis. A Gaussian state takes only $O(N^2)$ numbers. Its first moments and covariance matrix determine all higher correlations through Wick’s theorem.

The approximation matters when the state changes shape. A single Gaussian wave packet cannot split into two distinct peaks. A superposition can.

<figure class="doc-figure" markdown="1">

[![Four extensions of a Gaussian reference. Dress a particle with a phonon cloud, superpose wave packets, expand a Wigner function, or treat correlated electrons separately from Gaussian phonons.](../assets/user_guide/methods_map.svg)](../assets/user_guide/methods_map.svg)

<figcaption markdown="1">

Try [dressing an electron](non_gaussian.ipynb), [superposing wave packets](lcgs.ipynb) or [coupling phonons to a matrix product state](ngsmps.ipynb).

</figcaption>

</figure>

## What problems can `gaussianx` solve?

<div class="problem-grid questions" markdown="1">

- [:physics-ground: **Ground states** Which order wins?](../benchmarks/electron_phonon/wang_2020_ngsed.md#arxiv191001792-fig-5-structure-factors-phase-maps-and-excitation-gap-omega-5t)
- [:physics-thermal: **Thermal equilibrium** Which phases coexist?](../benchmarks/electron_phonon/shi_2020_thermal.md#figure-1b-real-space-cdwsc-phase-separated-domains)
- [:physics-quench: **Real-time dynamics** What follows a quench?](quickstart.ipynb)
- [:physics-open: **Open systems** What if photons escape?](../benchmarks/lcgs/tosca_2025_vmg.md#figure-3-single-mode-observable-dynamics-and-exponential-n_g-convergence)
- [:physics-spectrum: **Spectra** Which modes respond?](../benchmarks/bosonic_geometry/guaita_2019_bose_hubbard.md#figure-2-excitation-spectra-in-1d-2d-and-3d)
- [:physics-entanglement: **Entanglement** How does entropy scale?](../benchmarks/lcgs/boutin_bauer_2021_impurity.md#figure-5-siam-renyi-2-entanglement-entropy-and-impurity-scaling-collapse)

</div>

[Explore the questions in pictures](../illustrations.md#ground) or compare system sizes below.

<details id="systems-and-typical-scales" markdown="1">
<summary>System sizes and benchmarks by model</summary>

These are sizes used in specific calculations. The cost depends on the state, symmetries and observables you choose.

| Physical system | Typical problems solved | Typical scale in `gaussianx` | Benchmarks |
|---|---|---|---|
| **Electron–phonon & superconductors** | Holstein/SSH polarons, 2D SC–CDW competition, thermal coexistence, pump-probe melting | $50\times 50$ lattices (Gaussian/NGS); 10-site clusters ($D = 63{,}504$, NGSED); 2D cylinders (NGSMPS) | [Shi 2018](../benchmarks/electron_phonon/shi_2018_ngs.md), [Shi 2020](../benchmarks/electron_phonon/shi_2020_thermal.md), [Wang 2020/2021](../benchmarks/electron_phonon/wang_2020_ngsed.md), [Jiang 2026](../benchmarks/electron_phonon/jiang_2026_ngsmps.md) |
| **Interacting fermions & 2D Hubbard** | Symmetry-projected ground states, $t\text{--}V$ Krylov eigenstates, beyond-Gaussian repulsive pairing, BEC–BCS ramps | $10\times 10$ gHFT & $\mathrm{FSBS}_4$; $4\times 4$ to $6\times 6$ $\mathrm{SU}(2)\times T_{\mathbf{r}}\times D_4$ FED; $L \le 18$ thermal $t\text{--}V$ | [Rodríguez-Guzmán 2014](../benchmarks/lcgs/rodriguez_guzman_2014_fed.md), [Cruz 2026](../benchmarks/lcgs/cruz_2026_beyond_mf.md), [Kraus–Cirac](../benchmarks/fermi_hubbard/kraus_hubbard.md) |
| **Interacting bosons & cavities** | Bose–Hubbard Higgs/Goldstone spectra, Beliaev damping, Kerr cat revivals, driven-dissipative 2D criticality | Up to $41^3 = 68{,}921$ sites (Bloch Gaussian TDVP); multi-mode Wigner VMG | [Guaita 2019](../benchmarks/bosonic_geometry/guaita_2019_bose_hubbard.md), [Tosca 2025](../benchmarks/lcgs/tosca_2025_vmg.md), [Bourassa 2021](../benchmarks/lcgs/bourassa_2021_bosonic.md) |
| **Quantum impurities & transport** | Kondo screening clouds, Yu–Shiba–Rusinov states, two-channel Kondo, THz-STM junctions, DC/AC Josephson currents | $L = 60\text{–}200$ 1D leads; $41\times 41$ 2D superconducting baths | [Ashida 2018](../benchmarks/impurities/ashida_2018_kondo.md), [Shi 2019](../benchmarks/impurities/shi_2019_anderson_holstein.md), [Boutin 2021](../benchmarks/lcgs/boutin_bauer_2021_impurity.md), [Wei 2025](../benchmarks/impurities/wei_2025_sc_kondo.md) |
| **Continuum polarons & Rydberg impurities** | 3D Bose polaron & Efimov clusters, 1D/2D Fermi polaron–molecule transitions, RF/Ramsey spectra | 3D radial momentum grids ($N_k \sim 64\text{–}200$); $N_b = 80$ Rydberg baths | [Christianen 2022/2023](../benchmarks/polarons/christianen_bose_polaron.md), [Ashida 2019](../benchmarks/polarons/ashida_2019_boson_kondo.md), [Dolgirev/Qu](../benchmarks/polarons/dolgirev_qu_fermi_polaron.md) |
| **Spins, trapped ions & 1+1D LGT** | Quantum Sherrington–Kirkpatrick spin glass, trapped-ion domain walls, $\mathrm{U}(1)$ Schwinger & $\mathrm{SU}(2)$ string breaking | $N = 200$ all-to-all spins; $N = 48\text{–}96$ ions; $N = 100\text{–}640$ gauge sites | [Schindler 2022](../benchmarks/spin_glasses/schindler_2022_qsk.md), [Knörzer 2021](../benchmarks/electron_phonon/knoerzer_2021_ions.md), [Sala 2018](../benchmarks/lgt/sala_2018_lgt.md) |

</details>

<details markdown="1">
<summary>How to check an approximation</summary>

On a small system, compare with exact diagonalization using `gaussianx.fock`. For a larger calculation, vary the number of Gaussian components or the matrix product state bond dimension and check whether your observable changes.

For comparison with other methods, try `quimb`, ITensor or TeNPy for a one-dimensional chain, NetKet for variational Monte Carlo, or QuTiP for a small open system.

</details>

## How the methods work { #entry-level-guide-to-the-six-core-methods }

See how [squeezing](../illustrations.md#squeezing), [interference](../illustrations.md#interference) and [time evolution](../illustrations.md#tdvp) change what you measure.

### 1. Gaussian states { #1-gaussian-states-bosongaussian-fermiongaussian-spinslater }

For $N$ bosonic modes, `BosonGaussian` stores a displacement vector $\Delta_R$ and a $2N \times 2N$ covariance matrix $\Gamma_b$. The displacement locates a wave packet in phase space. The covariance describes its width, squeezing and correlations between modes.

For fermions, `FermionGaussian` stores normal and pairing correlations in one matrix $\Gamma_f$. For a Slater determinant with fixed spin populations, `SpinSlater` just needs the occupied orbitals for each spin.

Symmetry can reduce the cost further. On a translation-invariant bosonic lattice with a fixed unit cell, `BlochBosonGaussian` stores a small block per momentum, so storage grows linearly with the number of cells.

### 2. Non-Gaussian transformations { #2-non-gaussian-transformations-nongaussian-psirangle-uxi_upsi_grangle }

A change of basis can reveal a simpler Gaussian description. In `NonGaussian`, a unitary $U(\xi_u)$ acts on a pure or mixed Gaussian reference with parameters $\xi_g$.

$$
\begin{aligned}
|\Psi(\xi)\rangle &= U(\xi_u)\,|\Psi_G(\xi_g)\rangle,\\
\rho(\xi) &= U(\xi_u)\,\rho_G(\xi_g)\,U(\xi_u)^\dagger.
\end{aligned}
$$

To compute the energy, `gaussianx` transforms the Hamiltonian into the reference frame. This **symbolic pullback** avoids building a $2^N \times 2^N$ matrix for $U$.

$$
\tilde{H}(\xi_u) = U(\xi_u)^\dagger H U(\xi_u).
$$

You can now evaluate $\tilde{H}$ in the Gaussian reference. At finite temperature the entropy also comes from the reference, since unitarity gives $S(\rho) = S(\rho_G)$.

<details markdown="1">
<summary>Which transformation fits my system?</summary>

- **Phonon clouds.** Use `WeylLangFirsov` or `ConditionalWeyl` to displace phonons according to electron or spin occupations.
- **Mobile impurities.** A Lee–Low–Pines transformation moves to the impurity frame in `models.bose_polaron` and `models.fermi_polaron`.
- **Spin impurities.** A conserved parity can remove the impurity spin from the problem. See `SpinParityDecoupling`, `AndersonParity` and `BosonParityDecoupling`.
- **Gauge theories in one spatial dimension.** `GaussLawElimination1D` replaces gauge fields with long-range interactions between matter degrees of freedom.
- **Spin glasses.** `CartanPhase` entangles spin coherent states through pairwise Ising phases.

</details>

### 3. Superpositions and mixtures { #3-linear-combinations-mixtures-of-gaussians-gaussiansum-symmetryprojectedstate-gaussianmixture }

A **superposition** (`GaussianSum`) combines $M$ Gaussian states with complex amplitudes $c_a$. A **mixture** (`GaussianMixture`) assigns each state a probability $p_a$. Only the superposition includes interference between branches.

$$
\begin{aligned}
|\Psi\rangle &= \sum_{a=1}^{M} c_a\,|\phi_a\rangle,\\
\rho &= \sum_{a=1}^{M} p_a\,|\phi_a\rangle\langle\phi_a|.
\end{aligned}
$$

In a superposition, the states can overlap. `gaussian.transition` evaluates overlaps and matrix elements between different branches. To restore a symmetry, `SymmetryProjectedState` combines symmetry-related copies of a trial state. The [superposition notebook](lcgs.ipynb) shows how to build and optimize these states.

For a mixture of pure states, the entropy comes from the eigenvalues of a small $M\times M$ matrix. Its entries are the overlaps weighted by the probabilities.

$$
G_{ab} = \sqrt{p_a p_b}\langle \phi_a | \phi_b \rangle.
$$

To check a pure trial state, compute the energy variance with `operator.contraction.energy_variance`. A nonzero variance rules out an eigenstate. The [benchmarks](../benchmarks/lcgs/gaussian_superpositions.md) compare energies, variances and dynamics with exact diagonalization.

### 4. Open quantum systems in phase space { #4-phase-space-open-quantum-systems-wignergaussiansum-gaussianlindblad }

In a cavity, interference between two wave packets produces fringes in the Wigner function. Some fringes can be negative. `WignerGaussianSum` captures these oscillations with Gaussian functions whose centers can be complex.

For a driven cavity with photon loss, `models.wigner_vmg` projects the Lindblad equation onto this family. The [cavity benchmark](../benchmarks/lcgs/tosca_2025_vmg.md) shows how the result changes as you add Gaussians.

For fermions, `gaussian.lindblad` evolves the covariance matrix directly. Linear jump operators preserve Gaussianity. More general dissipators can require a projection back to Gaussian states.

### 5. Correlated electrons and Gaussian phonons { #5-hybrid-correlated-matter-gaussian-bosons-ngsed-ngsmps-quartetgaussian }

In the Hubbard–Holstein model, electrons repel each other and displace the lattice. In the Lang–Firsov frame, you can pair a correlated electronic state $|\psi_e\rangle$ with a Gaussian phonon state $|\phi_{\mathrm{ph}}\rangle$.

$$
|\Psi\rangle = U_{\mathrm{LF}}(\lambda)\bigl(|\psi_e\rangle \otimes |\phi_{\mathrm{ph}}\rangle\bigr).
$$

Averaging over the phonons gives an effective electronic Hamiltonian. The [electron–phonon notebook](ngsmps.ipynb) alternates an electronic solve with updates to the displacement, squeezing and polaron shifts $\lambda$. Use `ExactMatterBackend` for exact diagonalization (NGSED) or `QuimbMPSBackend` for a matrix product state (NGSMPS).

For the repulsive Hubbard model, `QuartetGaussian` ($\mathrm{FSBS}_4$) starts with entangled blocks of four fermionic modes. An orthogonal matrix $O \in \mathrm{O}(2M)$ rotates the Majorana operators of the $M$ modes. This allows pairing beyond a single Gaussian state while keeping energy evaluation polynomial in $M$.

### 6. Dynamics and excitations { #6-variational-dynamics-tdvp-and-excitations-driverrealtime-observabletangent }

The time-dependent variational principle (TDVP) restricts the motion to the chosen family of states. At each step, `driver.RealTime` approximates Schrödinger evolution by a velocity in the tangent space.

For a normalized pure state, remove the component parallel to the state from each parameter derivative to obtain tangent vectors $|V_\mu\rangle$. Their inner products determine the metric $g$ and symplectic form $\omega$.

$$
2\langle V_\mu | V_\nu \rangle = g_{\mu\nu} + i\omega_{\mu\nu}.
$$

On a Kähler manifold the Lagrangian and McLachlan projections agree. On a non-Kähler manifold they can predict different motion. The [geometry benchmarks](../benchmarks/bosonic_geometry/hackl_2020_geometry.md) compare projections, and the [model guide](new_model.ipynb#tangent-geometry) shows how to supply `tangent_geometry()`.

Near a stationary state, `observable.tangent.linearize` gives the small oscillations of the variational state. Use `observable.low_rank` to compute [how strongly a density probe excites each mode](../benchmarks/bosonic_geometry/guaita_2019_bose_hubbard.md#figure-5-density-and-lattice-modulation-spectral-functions).

---

## Which method should I pick?

- **Weak interactions.** Start with `BosonGaussian` or `FermionGaussian`. For a homogeneous bosonic lattice, use `BlochBosonGaussian`. See the [fermion chain](quickstart.ipynb) and [Bose–Hubbard spectra](../benchmarks/bosonic_geometry/guaita_2019_bose_hubbard.md).
- **Electrons coupled to phonons.** Try `WeylLangFirsov`. For strong electronic correlations, keep the phonons Gaussian and use an [exact or MPS solver](ngsmps.ipynb) for the electrons.
- **Magnetic impurities.** Start with [parity decoupling](../benchmarks/impurities/ashida_2018_kondo.md) or optimize a [superposition of fermionic states](../benchmarks/lcgs/boutin_bauer_2021_impurity.md).
- **Repulsive Hubbard models.** Try [symmetry-projected Slater determinants](../benchmarks/lcgs/rodriguez_guzman_2014_fed.md) or [four-mode blocks](../benchmarks/fermi_hubbard/kraus_hubbard.md).
- **Cavities and bosonic qubits.** Use `WignerGaussianSum` for [dissipative dynamics](../benchmarks/lcgs/tosca_2025_vmg.md) or [bosonic codes](../benchmarks/lcgs/bourassa_2021_bosonic.md).
- **A new Hamiltonian or state family.** The [model guide](new_model.ipynb) covers operator terms, custom energies and tangent geometry.
- **Small systems.** Check your approximation with [exact Fock-space calculations](../reference/gaussianx/fock/index.md). The optional [ED adapters](../reference/gaussianx/ed/index.md) connect to NetKet and QuSpin.

## Next steps

Run the [quickstart](quickstart.ipynb) or follow [one optimization step](architecture.md#variational-execution-and-automatic-differentiation-dataflow) through the package. The [benchmarks](../benchmarks/index.md) compare calculations with published results. The [notation guide](../notation.md) gives basis ordering, covariance signs and units.
