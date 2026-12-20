# Introduction to methods { #introduction-to-methods-capabilities }

A single Gaussian state describes [four fermions on a ring](quickstart.ipynb) after a quench to noninteracting hopping, whereas capturing the interference fringes of a [Kerr cat state](lcgs.ipynb#kerr) requires a superposition of Gaussians.

## Method selection { #which-method-should-i-pick }

![Start with a Gaussian for weak interactions. Dress electrons with phonons, use parity or superpositions for magnetic impurities, project Slater determinants or use four-mode blocks for repulsive Hubbard models, and use Wigner sums for cavities and bosonic qubits. Check small systems by exact diagonalization.][method-guide]

[Wide diagram][method-guide] · [Portrait diagram](../assets/user_guide/methods.compact.svg) · [Transformations by physical system](#which-transformation-fits-my-system)

[method-guide]: ../assets/user_guide/methods.svg

## Gaussian states and Wick’s theorem { #why-variational-gaussian-and-non-gaussian-methods }

A general pure state of $N$ fermionic modes requires $2^N$ amplitudes, whereas a Gaussian state requires only $O(N^2)$ parameters and Wick’s theorem determines all higher correlations from the first moments and covariance.

<figure class="doc-figure">

[![Four extensions of a Gaussian reference. Dress a particle with a phonon cloud, superpose wave packets, expand a Wigner function, or treat correlated electrons separately from Gaussian phonons.](../assets/user_guide/methods_map.svg)](../assets/user_guide/methods_map.svg)

<figcaption>

In the [one-site model](non_gaussian.ipynb), an electron shifts the equilibrium position of the oscillator while each occupation sector remains Gaussian.

</figcaption>

</figure>

## Applications { #what-problems-can-gaussianx-solve }

| Application | Summary | Example |
|---|---|---|
| **Ground states** | A single Slater determinant misses correlations between repelling fermions; adding determinants reduces the ground-state energy error. | [Ground-state errors](../benchmarks/lcgs/gaussian_superpositions.md#1-fermionic-superpositions-exact-variance-and-repulsive-2d-hubbard) |
| **Thermal states** | Heating spreads probability over additional states, whereas a mixture of $M$ pure states has entropy bounded by $\log_2 M$ bits. | [Thermal mixtures](../benchmarks/lcgs/gaussian_superpositions.md#1-fermionic-superpositions-exact-variance-and-repulsive-2d-hubbard) |
| **Real-time dynamics** | A sudden transverse field drives spin precession about the new axis. | [Spin precession](../reference/gaussianx/vqs/index.md#gaussianx.vqs.SpinCoherent) |
| **Open systems** | Spontaneous emission in an undriven atom or lossy cavity follows an exponential waiting-time distribution. | [Photon loss](../reference/gaussianx/models/wigner_vmg/index.md#gaussianx.models.wigner_vmg.KerrLatticeSpec) |
| **Excitations** | Linearized modes remain long-lived below the two-particle continuum threshold. | [1D spectrum in Fig. 2](../benchmarks/bosonic_geometry/guaita_2019_bose_hubbard.md#figure-2-excitation-spectra-in-1d-2d-and-3d) |
| **Entanglement** | Bipartite Rényi-2 entropy in a pure state is symmetric across the cut and peaks at equal subsystem sizes. | [Fig. 3](../benchmarks/spin_glasses/schindler_2022_qsk.md#figure-3-subsystem-renyi-2-entanglement-entropy-and-random-wgs-variance-audit) |

<details id="systems-and-typical-scales">
<summary>System size and memory requirements</summary>

An exact electron solver stores every allowed configuration, whereas a uniform Gaussian state needs only one small covariance block per momentum, making [Bose–Hubbard spectra](../benchmarks/bosonic_geometry/guaita_2019_bose_hubbard.md#figure-2-excitation-spectra-in-1d-2d-and-3d) feasible on much larger lattices.

<span class="scope">Smaller systems</span> The [Hubbard–Holstein calculation](../benchmarks/electron_phonon/wang_2020_ngsed.md#arxiv191001792-fig-5-structure-factors-phase-maps-and-excitation-gap-omega-5t) uses 8 or 10 sites versus 16 in the papers. The [impurity entropy calculation](../benchmarks/lcgs/boutin_bauer_2021_impurity.md#figure-5-siam-renyi-2-entanglement-entropy-and-impurity-scaling-collapse) uses 40 versus 400. [Check the scope by paper](../benchmarks/index.md#paper-coverage)

</details>

## Variational methods { #entry-level-guide-to-the-six-core-methods }

### Displacement and covariance { #1-gaussian-states-bosongaussian-fermiongaussian-spinslater data-figure="squeezing" }

A squeezed wave packet can narrow in position without shifting its center. In `BosonGaussian`, the displacement $\Delta_R$ sets the center and the [covariance](../notation.md) $\Gamma_b$ stores widths and correlations.

<details>
<summary>State representation and storage</summary>

For $N$ bosonic modes, $\Gamma_b$ is a $2N \times 2N$ matrix; on a uniform lattice, `BlochBosonGaussian` stores one block per momentum so storage scales linearly with the number of unit cells.

`FermionGaussian` stores normal and pairing correlations in $\Gamma_f$, whereas `SpinSlater` stores the occupied orbitals for each spin at fixed particle numbers.

</details>

### An electron and its phonon cloud { #2-non-gaussian-transformations-nongaussian-psirangle-uxi_upsi_grangle data-figure="dressing" }

An occupied site shifts the equilibrium position of the local oscillator; in the [shifted frame](non_gaussian.ipynb), `NonGaussian` represents both occupation peaks with a single Gaussian reference.

<details>
<summary>How the change of frame works</summary>

A unitary $U(\xi_u)$ dresses a pure or mixed Gaussian reference with parameters $\xi_g$.

$$
\begin{aligned}
|\Psi(\xi)\rangle &= U(\xi_u)\,|\Psi_G(\xi_g)\rangle,\\
\rho(\xi) &= U(\xi_u)\,\rho_G(\xi_g)\,U(\xi_u)^\dagger.
\end{aligned}
$$

The **symbolic pullback** moves $U$ onto the Hamiltonian without building its full matrix.

$$
\tilde{H}(\xi_u) = U(\xi_u)^\dagger H U(\xi_u).
$$

Evaluating $\tilde{H}$ in the Gaussian reference avoids constructing the full Hilbert space, and unitarity preserves the von Neumann entropy, $S(\rho) = S(\rho_G)$.

</details>

#### Transformations by physical system { #which-transformation-fits-my-system }

![An electron distorts the lattice. Lee–Low–Pines follows a mobile impurity. Conserved parity separates a spin impurity from its bath. Gauss’s law couples distant charges on an open U(1) chain. Ising phases can entangle spins.][transformation-guide]

[Conditional displacement notebook](non_gaussian.ipynb) · [Wide diagram][transformation-guide] · [Portrait diagram](../assets/user_guide/transformations.compact.svg)

[transformation-guide]: ../assets/user_guide/transformations.svg

### Coherent superpositions and statistical mixtures { #3-linear-combinations-mixtures-of-gaussians-gaussiansum-symmetryprojectedstate-gaussianmixture data-figure="interference" }

`GaussianSum` adds complex amplitudes, which can cancel to produce dark interference fringes; `GaussianMixture` adds probabilities, producing a smooth distribution without interference. [Compare the two](lcgs.ipynb).

<details>
<summary>Overlaps, symmetry, and entropy</summary>

For $M$ states $|\phi_a\rangle$, the superposition uses complex amplitudes $c_a$ and the mixture uses probabilities $p_a$.

$$
\begin{aligned}
|\Psi\rangle &= \sum_{a=1}^{M} c_a\,|\phi_a\rangle,\\
\rho &= \sum_{a=1}^{M} p_a\,|\phi_a\rangle\langle\phi_a|.
\end{aligned}
$$

`gaussian.transition` evaluates matrix elements between overlapping states. `SymmetryProjectedState` restores a symmetry by superposing symmetry-related copies.

For a mixture of pure states, compute the entropy from the eigenvalues of the $M \times M$ weighted overlap matrix

$$
G_{ab} = \sqrt{p_a p_b}\langle \phi_a | \phi_b \rangle.
$$

</details>

### Photon loss { #4-phase-space-open-quantum-systems-wignergaussiansum-gaussianlindblad data-figure="wigner" }

Single-photon loss flips photon parity; adding terms to `WignerGaussianSum` systematically reduces the parity error relative to the [exact result](../benchmarks/lcgs/tosca_2025_vmg.md#figure-3-single-mode-observable-dynamics-and-exponential-n_g-convergence).

<details>
<summary>Lindblad dynamics</summary>

Gaussian functions with complex centers can represent negative Wigner fringes, and `models.wigner_vmg` projects the Lindblad master equation onto this manifold.

Under a quadratic Hamiltonian and linear jump operators, a fermionic Gaussian state remains Gaussian and `gaussian.lindblad` evolves its covariance directly, whereas more general dissipators require variational projection.

</details>

### Strongly correlated electrons { #5-hybrid-correlated-matter-gaussian-bosons-ngsed-ngsmps-quartetgaussian data-figure="hybrid" }

In hybrid solvers, the phonons remain Gaussian while a matrix product state (MPS) or exact diagonalization [solves for the correlated electrons](ngsmps.ipynb); increasing the bond dimension captures additional electronic entanglement and lowers the variational energy.

<details>
<summary>Hubbard–Holstein and Hubbard states</summary>

The Lang–Firsov transformation dresses a correlated electron state $|\psi_e\rangle$ and Gaussian phonons $|\phi_{\mathrm{ph}}\rangle$.

$$
|\Psi\rangle = U_{\mathrm{LF}}(\lambda)\bigl(|\psi_e\rangle \otimes |\phi_{\mathrm{ph}}\rangle\bigr).
$$

Averaging over the phonons yields an effective electronic Hamiltonian, and the resulting electronic correlations update the phonon frame.

For attractive interactions, the [periodic ring](hubbard_minimum.ipynb)
gives an example of a global Gaussian energy bound at fixed mean number.
For a [Hubbard trap](hubbard_trap.ipynb) the potential is held fixed and
the particle number is free. Both notebooks check the bounds numerically.

For the repulsive Hubbard model, `QuartetGaussian` ($\mathrm{FSBS}_4$) entangles four-mode fermionic blocks via an orthogonal Majorana rotation $O \in \mathrm{O}(2M)$, keeping energy evaluation polynomial in the number of modes $M$.

With fixed and equal spin populations, `CollinearGeminals` gives a smaller family.
Each occupied four-mode space contains a superposition of two doubly occupied
orbitals, with real amplitudes $\cos\beta$ and $-\sin\beta$. The down and up
orbitals may differ. The spin frames are real orthogonal matrices. Their
embedding into the Majorana frame preserves both the Hubbard energy and the
length of tangent vectors when each spin frame has twice the Frobenius metric.
For a real spin-conserving Hubbard Hamiltonian the alternating descent in these
coordinates agrees with that in the full frame from the same collinear start.

</details>

### Time evolution and response { #6-variational-dynamics-tdvp-and-excitations-driverrealtime-observabletangent data-figure="tdvp" }

`driver.RealTime` projects each time step onto the trial state’s tangent space; in the two-mode example, the projected trajectory conserves energy while running ahead of the exact phase (see the [quench example](quickstart.ipynb) for energy conservation and dynamics checks).

<details>
<summary>When projections agree</summary>

The time-dependent variational principle (TDVP) uses the geometry of the trial states. For a normalized pure state, remove the component parallel to the state from each parameter derivative to obtain $|V_\mu\rangle$. These tangent vectors determine the metric $g$ and symplectic form $\omega$.

$$
2\langle V_\mu | V_\nu \rangle = g_{\mu\nu} + i\omega_{\mu\nu}.
$$

Lagrangian and McLachlan projections agree on Kähler manifolds, but they can produce [different trajectories](../benchmarks/bosonic_geometry/hackl_2020_geometry.md) on non-Kähler manifolds. See the [model guide](new_model.ipynb#tangent-geometry) for `tangent_geometry()`.

</details>

Near a stationary state, `observable.tangent.linearize` computes normal-mode frequencies and `observable.low_rank` computes [linear response functions](../benchmarks/bosonic_geometry/guaita_2019_bose_hubbard.md#figure-5-density-and-lattice-modulation-spectral-functions).

## Accuracy checks { #next-steps }

A [nonzero energy variance](examples.md#a-stationary-state-with-fluctuating-energy) shows that a state is not an eigenstate, though zero variance alone does not identify the ground state. For small systems, compare with [exact diagonalization](../reference/gaussianx/fock/index.md).

For larger systems, [enlarge the trial family](#which-method-should-i-pick) and test convergence of the target observable: on the [fermion ring](quickstart.ipynb#how-good-was-the-starting-state), the energy variance drops substantially even when the mean energy barely shifts, and at finite temperature the spatial [charge and pairing patterns](../benchmarks/electron_phonon/shi_2020_thermal.md#figure-1b-real-space-cdwsc-phase-separated-domains) can change significantly.
