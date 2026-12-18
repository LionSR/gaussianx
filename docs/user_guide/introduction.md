# Introduction to methods { #introduction-to-methods-capabilities }

How much of a quantum state do you need to predict a measurement? In the [quickstart](quickstart.ipynb), a single matrix tells you how the density on an eight-site ring changes after you switch off the interaction.

[Choose a method for your system](#which-method-should-i-pick) · [Find a transformation](#which-transformation-fits-my-system)

## Why start with a Gaussian state? { #why-variational-gaussian-and-non-gaussian-methods }

A general pure state of $N$ fermionic modes has $2^N$ amplitudes in the occupation basis. A Gaussian state takes only $O(N^2)$ numbers. Its first moments and covariance matrix determine all higher correlations through Wick’s theorem.

The approximation matters when the state changes shape. A single Gaussian wave packet cannot split into two distinct peaks. A superposition can.

<figure class="doc-figure" markdown="1">

[![Four extensions of a Gaussian reference. Dress a particle with a phonon cloud, superpose wave packets, expand a Wigner function, or treat correlated electrons separately from Gaussian phonons.](../assets/user_guide/methods_map.svg)](../assets/user_guide/methods_map.svg)

<figcaption markdown="1">

In the [one-site example](non_gaussian.ipynb), adding an electron shifts the equilibrium position of an oscillator. Each occupation has its own Gaussian wave packet.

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

[See the plots behind these questions](../illustrations.md#ground).

<details id="systems-and-typical-scales" markdown="1">
<summary>How large a system can I study?</summary>

The state you store matters as much as the number of sites. On a uniform lattice, each momentum needs just a small covariance block. That makes [Bose–Hubbard spectra on a 41 × 41 × 41 lattice](../benchmarks/bosonic_geometry/guaita_2019_bose_hubbard.md#figure-2-excitation-spectra-in-1d-2d-and-3d) feasible.

Keeping every electronic configuration costs much more. At half filling with five electrons of each spin, even ten sites give $\binom{10}{5}^2 = 63{,}504$ configurations.

<span class="scope">Smaller clusters</span> The [Hubbard–Holstein calculation](../benchmarks/electron_phonon/wang_2020_ngsed.md) uses 8 or 10 sites for the electronic solver. The papers use 16. The [paper index](../benchmarks/index.md#paper-coverage) gives the scope of each comparison.

</details>

## How the methods work { #entry-level-guide-to-the-six-core-methods }

### What does the covariance tell you? { #1-gaussian-states-bosongaussian-fermiongaussian-spinslater data-figure="squeezing" }

[Squeeze a wave packet](../illustrations.md#squeezing) and its center can stay put while its width changes. `BosonGaussian` keeps these two pieces of information separate. The displacement $\Delta_R$ locates the center. The $2N \times 2N$ covariance $\Gamma_b$ gives the widths and correlations of $N$ modes.

On a uniform lattice, `BlochBosonGaussian` works one momentum at a time. With a fixed unit cell the storage grows linearly with the number of cells.

For fermions, $\Gamma_f$ in `FermionGaussian` records both ordinary and pairing correlations. For a Slater determinant with fixed spin populations, `SpinSlater` only needs the occupied orbitals for each spin.

### Let the electron carry its phonon cloud { #2-non-gaussian-transformations-nongaussian-psirangle-uxi_upsi_grangle data-figure="dressing" }

If a distortion follows the electron, describe the vibrations relative to the shifted lattice. In that frame a simple Gaussian can work well.

In `NonGaussian`, a unitary $U(\xi_u)$ acts on a pure or mixed Gaussian reference with parameters $\xi_g$.

$$
\begin{aligned}
|\Psi(\xi)\rangle &= U(\xi_u)\,|\Psi_G(\xi_g)\rangle,\\
\rho(\xi) &= U(\xi_u)\,\rho_G(\xi_g)\,U(\xi_u)^\dagger.
\end{aligned}
$$

To compute the energy, move the transformation from the state to the Hamiltonian. This **symbolic pullback** avoids constructing the full matrix for $U$.

$$
\tilde{H}(\xi_u) = U(\xi_u)^\dagger H U(\xi_u).
$$

You can now evaluate $\tilde{H}$ in the Gaussian reference. At finite temperature the entropy also comes from the reference, since unitarity gives $S(\rho) = S(\rho_G)$.

#### Which transformation fits my system?

![An electron distorts the lattice. Lee–Low–Pines follows a mobile impurity. Conserved parity separates a spin impurity from its bath. Gauss’s law couples distant charges on an open U(1) chain. Ising phases can entangle spins.][transformation-guide]

[Try a phonon shift](non_gaussian.ipynb) · [Wide diagram][transformation-guide] · [Portrait diagram](../assets/user_guide/transformations.compact.svg)

[transformation-guide]: ../assets/user_guide/transformations.svg

### Can the branches interfere? { #3-linear-combinations-mixtures-of-gaussians-gaussiansum-symmetryprojectedstate-gaussianmixture data-figure="interference" }

[Look between two wave packets](../illustrations.md#interference). In a **superposition**, the amplitudes can cancel. In a **mixture**, the probabilities add. `GaussianSum` uses complex amplitudes $c_a$ and `GaussianMixture` uses probabilities $p_a$.

$$
\begin{aligned}
|\Psi\rangle &= \sum_{a=1}^{M} c_a\,|\phi_a\rangle,\\
\rho &= \sum_{a=1}^{M} p_a\,|\phi_a\rangle\langle\phi_a|.
\end{aligned}
$$

The branches can overlap. `gaussian.transition` evaluates the matrix elements between them. To restore a symmetry, `SymmetryProjectedState` superposes symmetry-related copies of a trial state.

For a mixture of pure states, the entropy comes from the eigenvalues of a small $M\times M$ matrix of weighted overlaps.

$$
G_{ab} = \sqrt{p_a p_b}\langle \phi_a | \phi_b \rangle.
$$

The [superposition notebook](lcgs.ipynb) uses the same four determinants to compute a ground-state energy and the entropy of a mixture.

### What happens when photons escape? { #4-phase-space-open-quantum-systems-wignergaussiansum-gaussianlindblad data-figure="wigner" }

In a cavity, interference between two wave packets produces fringes in the Wigner function. Some fringes can be negative. `WignerGaussianSum` captures these oscillations with Gaussian functions whose centers can be complex.

Photon loss changes the probability of measuring an odd photon count. In a driven cavity, `models.wigner_vmg` projects the Lindblad equation onto this family. [Plot the error in photon parity](../illustrations.md#wigner) as you add Gaussians, or [compare the dynamics with exact evolution](../benchmarks/lcgs/tosca_2025_vmg.md).

For fermions, `gaussian.lindblad` evolves the covariance matrix directly. With a quadratic Hamiltonian, linear jump operators preserve Gaussianity. More general dissipators can require a projection back to Gaussian states.

### What if the electrons are strongly correlated? { #5-hybrid-correlated-matter-gaussian-bosons-ngsed-ngsmps-quartetgaussian data-figure="hybrid" }

In the Hubbard–Holstein model, electrons repel each other and displace the lattice. In the Lang–Firsov frame, you can pair a correlated electronic state $|\psi_e\rangle$ with a Gaussian phonon state $|\phi_{\mathrm{ph}}\rangle$.

$$
|\Psi\rangle = U_{\mathrm{LF}}(\lambda)\bigl(|\psi_e\rangle \otimes |\phi_{\mathrm{ph}}\rangle\bigr).
$$

Average over the phonons to get an effective Hamiltonian for the electrons. Their correlations then tell you how to update the phonons. The [electron–phonon notebook](ngsmps.ipynb) uses the same loop for exact diagonalization and for a matrix product state (MPS). [Increasing the MPS bond dimension](../illustrations.md#hybrid) lets the electrons share more entanglement.

For the repulsive Hubbard model, `QuartetGaussian` ($\mathrm{FSBS}_4$) starts with entangled blocks of four fermionic modes. An orthogonal matrix $O \in \mathrm{O}(2M)$ rotates the Majorana operators of the $M$ modes. This allows pairing beyond a single Gaussian state while keeping energy evaluation polynomial in $M$.

### How does a trial state move? { #6-variational-dynamics-tdvp-and-excitations-driverrealtime-observabletangent data-figure="tdvp" }

The time-dependent variational principle (TDVP) restricts the motion to the chosen family of states. At each step, `driver.RealTime` approximates Schrödinger evolution by a velocity in the tangent space.

For a normalized pure state, remove the component parallel to the state from each parameter derivative to obtain tangent vectors $|V_\mu\rangle$. Their inner products determine the metric $g$ and symplectic form $\omega$.

$$
2\langle V_\mu | V_\nu \rangle = g_{\mu\nu} + i\omega_{\mu\nu}.
$$

On a Kähler manifold the Lagrangian and McLachlan projections agree. On a non-Kähler manifold they can predict [different motion](../benchmarks/bosonic_geometry/hackl_2020_geometry.md). Even a trajectory that conserves energy can [drift out of phase](../illustrations.md#tdvp). The [model guide](new_model.ipynb#tangent-geometry) shows how to supply `tangent_geometry()`.

Near a stationary state, `observable.tangent.linearize` gives the small oscillations of the variational state. Use `observable.low_rank` to compute [how strongly a density probe excites each mode](../benchmarks/bosonic_geometry/guaita_2019_bose_hubbard.md#figure-5-density-and-lattice-modulation-spectral-functions).

---

## Which method should I pick?

![Start with a Gaussian for weak interactions. Dress electrons with phonons, use parity or superpositions for magnetic impurities, project Slater determinants or use four-mode blocks for repulsive Hubbard models, and use Wigner sums for cavities and bosonic qubits. Check small systems by exact diagonalization.][method-guide]

[Wide diagram][method-guide] · [Portrait diagram](../assets/user_guide/methods.compact.svg)

[method-guide]: ../assets/user_guide/methods.svg

## How can I check the answer? { #next-steps }

A nonzero energy variance rules out an eigenstate, even when the solver has stopped moving. See why on the [two-site Hubbard model](examples.md#a-stationary-state-with-fluctuating-energy). Even zero variance cannot distinguish the ground state from an excited eigenstate. On a small system, compare with [exact diagonalization](../reference/gaussianx/fock/index.md).

On a larger system, give the state more freedom and see how much your observable changes. The [eight-site ring](quickstart.ipynb#choosing-a-variational-state-and-solver) shows why looking at the energy alone can be misleading.
