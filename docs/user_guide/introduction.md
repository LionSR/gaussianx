# Introduction to methods { #introduction-to-methods-capabilities }

One Gaussian tracks [four fermions on a ring](quickstart.ipynb) after the repulsion switches off. To capture the interference fringes of a [Kerr cat state](lcgs.ipynb#kerr), superpose several Gaussians.

## Which method should I pick?

![Start with a Gaussian for weak interactions. Dress electrons with phonons, use parity or superpositions for magnetic impurities, project Slater determinants or use four-mode blocks for repulsive Hubbard models, and use Wigner sums for cavities and bosonic qubits. Check small systems by exact diagonalization.][method-guide]

[Wide diagram][method-guide] · [Portrait diagram](../assets/user_guide/methods.compact.svg) · [Find a transformation](#which-transformation-fits-my-system)

[method-guide]: ../assets/user_guide/methods.svg

## Why start with a Gaussian state? { #why-variational-gaussian-and-non-gaussian-methods }

A general pure state of $N$ fermionic modes needs $2^N$ amplitudes. A Gaussian needs only $O(N^2)$ numbers. Wick’s theorem gives every higher correlation from the first moments and covariance.

<figure class="doc-figure" markdown="1">

[![Four extensions of a Gaussian reference. Dress a particle with a phonon cloud, superpose wave packets, expand a Wigner function, or treat correlated electrons separately from Gaussian phonons.](../assets/user_guide/methods_map.svg)](../assets/user_guide/methods_map.svg)

<figcaption markdown="1">

In the [one-site model](non_gaussian.ipynb), an electron shifts the oscillator’s center. Each occupation still has a Gaussian wave packet.

</figcaption>

</figure>

## What problems can `gaussianx` solve?

<div class="problem-grid questions" markdown="1">

- [:physics-ground: **Ground states** Spin or charge order](../benchmarks/electron_phonon/wang_2020_ngsed.md#arxiv191001792-fig-5-structure-factors-phase-maps-and-excitation-gap-omega-5t)
- [:physics-thermal: **Thermal equilibrium** Charge and pairing domains](../benchmarks/electron_phonon/shi_2020_thermal.md#figure-1b-real-space-cdwsc-phase-separated-domains)
- [:physics-quench: **Real-time dynamics** Density after a quench](quickstart.ipynb)
- [:physics-open: **Open systems** Photon loss in a cavity](../benchmarks/lcgs/tosca_2025_vmg.md#figure-3-single-mode-observable-dynamics-and-exponential-n_g-convergence)
- [:physics-spectrum: **Spectra** Bose–Hubbard modes](../benchmarks/bosonic_geometry/guaita_2019_bose_hubbard.md#figure-2-excitation-spectra-in-1d-2d-and-3d)
- [:physics-entanglement: **Entanglement** Impurity entropy](../benchmarks/lcgs/boutin_bauer_2021_impurity.md#figure-5-siam-renyi-2-entanglement-entropy-and-impurity-scaling-collapse)

</div>

<span class="scope">Smaller systems</span> The [Hubbard–Holstein solver](../benchmarks/electron_phonon/wang_2020_ngsed.md) uses 8 or 10 sites versus 16 in the papers. The impurity entropy calculation uses 40 versus 400.

[Plot gallery](../illustrations.md#ground) · [Scope by paper](../benchmarks/index.md#paper-coverage)

<details id="systems-and-typical-scales" markdown="1">
<summary>What sets the system size?</summary>

One small covariance block per momentum suffices for the uniform Gaussian state used to compute [Bose–Hubbard spectra on 41 × 41 × 41 sites](../benchmarks/bosonic_geometry/guaita_2019_bose_hubbard.md#figure-2-excitation-spectra-in-1d-2d-and-3d). Keeping every electronic configuration on just ten sites with five electrons of each spin takes $\binom{10}{5}^2 = 63{,}504$ amplitudes.

</details>

## How the methods work { #entry-level-guide-to-the-six-core-methods }

### What does the covariance tell you? { #1-gaussian-states-bosongaussian-fermiongaussian-spinslater data-figure="squeezing" }

A [squeezed packet](../illustrations.md#squeezing) can narrow without moving. In `BosonGaussian`, the displacement $\Delta_R$ locates the center. The covariance $\Gamma_b$ stores widths and correlations.

<details markdown="1">
<summary>What does each state store?</summary>

For $N$ bosonic modes, $\Gamma_b$ is a $2N \times 2N$ matrix. On a uniform lattice, `BlochBosonGaussian` stores one block per momentum. Storage grows linearly with the number of cells for a fixed unit cell.

`FermionGaussian` stores ordinary and pairing correlations in $\Gamma_f$. For fixed spin populations, `SpinSlater` stores the occupied orbitals of each spin.

</details>

### An electron and its phonon cloud { #2-non-gaussian-transformations-nongaussian-psirangle-uxi_upsi_grangle data-figure="dressing" }

When a distortion follows an electron, use `NonGaussian` to describe the vibrations relative to the shifted lattice. In that frame a single Gaussian can suffice.

<details markdown="1">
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

Evaluate $\tilde H$ in the Gaussian reference. Unitarity preserves its entropy, $S(\rho) = S(\rho_G)$.

</details>

#### Which transformation fits my system?

![An electron distorts the lattice. Lee–Low–Pines follows a mobile impurity. Conserved parity separates a spin impurity from its bath. Gauss’s law couples distant charges on an open U(1) chain. Ising phases can entangle spins.][transformation-guide]

[Try a phonon shift](non_gaussian.ipynb) · [Wide diagram][transformation-guide] · [Portrait diagram](../assets/user_guide/transformations.compact.svg)

[transformation-guide]: ../assets/user_guide/transformations.svg

### Superposition or mixture? { #3-linear-combinations-mixtures-of-gaussians-gaussiansum-symmetryprojectedstate-gaussianmixture data-figure="interference" }

`GaussianSum` adds amplitudes, so [two packets can interfere](../illustrations.md#interference). `GaussianMixture` adds probabilities. [Try both with the same four determinants](lcgs.ipynb).

<details markdown="1">
<summary>Overlaps, symmetry and entropy</summary>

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

Losing one photon flips photon parity. In a driven cavity, add terms to `WignerGaussianSum` and [track the parity error](../illustrations.md#wigner) against [exact evolution](../benchmarks/lcgs/tosca_2025_vmg.md).

<details markdown="1">
<summary>Lindblad dynamics</summary>

Gaussian functions with complex centers can capture negative Wigner fringes. `models.wigner_vmg` projects the Lindblad equation onto this family.

With a quadratic Hamiltonian and linear jump operators, a Gaussian fermion state stays Gaussian. `gaussian.lindblad` evolves the covariance directly. More general dissipators may require projection.

</details>

### Strongly correlated electrons { #5-hybrid-correlated-matter-gaussian-bosons-ngsed-ngsmps-quartetgaussian data-figure="hybrid" }

Keep the phonons Gaussian and [solve for the electrons](ngsmps.ipynb) by exact diagonalization or with a matrix product state (MPS). A [larger MPS bond dimension](../illustrations.md#hybrid) allows more entanglement.

<details markdown="1">
<summary>Hubbard–Holstein and Hubbard states</summary>

The Lang–Firsov transformation dresses a correlated electron state $|\psi_e\rangle$ and Gaussian phonons $|\phi_{\mathrm{ph}}\rangle$.

$$
|\Psi\rangle = U_{\mathrm{LF}}(\lambda)\bigl(|\psi_e\rangle \otimes |\phi_{\mathrm{ph}}\rangle\bigr).
$$

Average over the phonons to get the electronic Hamiltonian. Use the resulting electron correlations to update the phonons.

For the repulsive Hubbard model, `QuartetGaussian` ($\mathrm{FSBS}_4$) entangles blocks of four fermionic modes. An orthogonal matrix $O \in \mathrm{O}(2M)$ mixes the Majorana operators of $M$ modes. Energy evaluation stays polynomial in $M$.

</details>

### Time evolution and response { #6-variational-dynamics-tdvp-and-excitations-driverrealtime-observabletangent data-figure="tdvp" }

`driver.RealTime` projects Schrödinger evolution onto the trial state’s tangent space. Even when energy stays constant, [the motion can drift out of phase](../illustrations.md#tdvp).

<details markdown="1">
<summary>When projections agree</summary>

The time-dependent variational principle (TDVP) uses the geometry of the trial states. For a normalized pure state, remove the component parallel to the state from each parameter derivative to obtain $|V_\mu\rangle$. These tangent vectors determine the metric $g$ and symplectic form $\omega$.

$$
2\langle V_\mu | V_\nu \rangle = g_{\mu\nu} + i\omega_{\mu\nu}.
$$

Lagrangian and McLachlan projections agree on Kähler manifolds. Elsewhere they can predict [different motion](../benchmarks/bosonic_geometry/hackl_2020_geometry.md). See the [model guide](new_model.ipynb#tangent-geometry) for `tangent_geometry()`.

</details>

Near a stationary state, `observable.tangent.linearize` finds small oscillations. `observable.low_rank` gives [each mode’s response to a density probe](../benchmarks/bosonic_geometry/guaita_2019_bose_hubbard.md#figure-5-density-and-lattice-modulation-spectral-functions).

## How can I check the answer? { #next-steps }

A [nonzero energy variance](examples.md#a-stationary-state-with-fluctuating-energy) rules out an eigenstate. Zero variance alone cannot identify the ground state. For small systems, compare with [exact diagonalization](../reference/gaussianx/fock/index.md).

For larger systems, [expand the trial family](#which-method-should-i-pick) and check your observable. On the [eight-site ring](quickstart.ipynb#choosing-a-variational-state-and-solver), going from one determinant to four barely shifts the energy but cuts its variance by about 76%.
