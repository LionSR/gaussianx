# Introduction to methods { #introduction-to-methods-capabilities }

A single Gaussian describes [four fermions on a ring](quickstart.ipynb) after the repulsion switches off. To capture the interference fringes of a [Kerr cat state](lcgs.ipynb#kerr), superpose several Gaussians.

## Method selection { #which-method-should-i-pick }

![Start with a Gaussian for weak interactions. Dress electrons with phonons, use parity or superpositions for magnetic impurities, project Slater determinants or use four-mode blocks for repulsive Hubbard models, and use Wigner sums for cavities and bosonic qubits. Check small systems by exact diagonalization.][method-guide]

[Method slides](https://sirui-lu.com/gaussianx/assets/physics/methods/index.html) · [Wide diagram][method-guide] · [Portrait diagram](../assets/user_guide/methods.compact.svg) · [Find a transformation](#which-transformation-fits-my-system)

[method-guide]: ../assets/user_guide/methods.svg

## Gaussian states and Wick’s theorem { #why-variational-gaussian-and-non-gaussian-methods }

A general pure state of $N$ fermionic modes needs $2^N$ amplitudes. A Gaussian needs only $O(N^2)$ numbers. Wick’s theorem gives every higher correlation from the first moments and covariance.

<figure class="doc-figure" markdown="1">

[![Four extensions of a Gaussian reference. Dress a particle with a phonon cloud, superpose wave packets, expand a Wigner function, or treat correlated electrons separately from Gaussian phonons.](../assets/user_guide/methods_map.svg)](../assets/user_guide/methods_map.svg)

<figcaption markdown="1">

In the [one-site model](non_gaussian.ipynb), an electron shifts the oscillator’s center. Each occupation still has a Gaussian wave packet.

</figcaption>

</figure>

## Applications { #what-problems-can-gaussianx-solve }

[Examples of ground states, dynamics and entanglement][question-examples]

[question-examples]: https://sirui-lu.com/gaussianx/user_guide/introduction/#what-problems-can-gaussianx-solve

<details id="systems-and-typical-scales" markdown="1">
<summary>System size and memory requirements</summary>

An exact electron solver stores every allowed configuration. A uniform Gaussian state needs just one small covariance block per momentum. That makes [Bose–Hubbard spectra](../benchmarks/bosonic_geometry/guaita_2019_bose_hubbard.md#figure-2-excitation-spectra-in-1d-2d-and-3d) feasible on much larger lattices.

<span class="scope">Smaller systems</span> The [Hubbard–Holstein calculation](../benchmarks/electron_phonon/wang_2020_ngsed.md#arxiv191001792-fig-5-structure-factors-phase-maps-and-excitation-gap-omega-5t) uses 8 or 10 sites versus 16 in the papers. The [impurity entropy calculation](../benchmarks/lcgs/boutin_bauer_2021_impurity.md#figure-5-siam-renyi-2-entanglement-entropy-and-impurity-scaling-collapse) uses 40 versus 400. [Check the scope by paper](../benchmarks/index.md#paper-coverage)

</details>

## Variational methods { #entry-level-guide-to-the-six-core-methods }

### Displacement and covariance { #1-gaussian-states-bosongaussian-fermiongaussian-spinslater data-figure="squeezing" }

A squeezed packet can narrow without moving. In `BosonGaussian`, the displacement $\Delta_R$ locates the center. The [covariance](../notation.md) $\Gamma_b$ stores widths and correlations.

<details markdown="1">
<summary>State representation and storage</summary>

For $N$ bosonic modes, $\Gamma_b$ is a $2N \times 2N$ matrix. On a uniform lattice, `BlochBosonGaussian` stores one block per momentum. Storage grows linearly with the number of cells for a fixed unit cell.

`FermionGaussian` stores ordinary and pairing correlations in $\Gamma_f$. For fixed spin populations, `SpinSlater` stores the occupied orbitals of each spin.

</details>

### An electron and its phonon cloud { #2-non-gaussian-transformations-nongaussian-psirangle-uxi_upsi_grangle data-figure="dressing" }

The atom has a different resting position when an electron is present. In the [shifted frame](non_gaussian.ipynb), `NonGaussian` can describe both peaks with a single Gaussian reference.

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

#### Transformations by physical system { #which-transformation-fits-my-system }

![An electron distorts the lattice. Lee–Low–Pines follows a mobile impurity. Conserved parity separates a spin impurity from its bath. Gauss’s law couples distant charges on an open U(1) chain. Ising phases can entangle spins.][transformation-guide]

[Try a phonon shift](non_gaussian.ipynb) · [Wide diagram][transformation-guide] · [Portrait diagram](../assets/user_guide/transformations.compact.svg)

[transformation-guide]: ../assets/user_guide/transformations.svg

### Coherent superpositions and statistical mixtures { #3-linear-combinations-mixtures-of-gaussians-gaussiansum-symmetryprojectedstate-gaussianmixture data-figure="interference" }

`GaussianSum` adds amplitudes. They can cancel, leaving dark fringes. `GaussianMixture` adds probabilities, filling in the gaps. [Compare the two](lcgs.ipynb).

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

#### A thermal trace from pure states

Let $\sum_x \nu_x |x\rangle\langle x|=I$ with $\nu_x>0$. Occupation states with unit weights give one example. Choose a nonnegative function $f$ of the energy. For a Gibbs state take $f(E)=e^{-\beta E}$. For an energy window take a narrow peak around the desired energy. Set

$$
v_x=\sqrt{f(H)}\,|x\rangle,\qquad
w_x=\|v_x\|^2,\qquad a_x=\frac{\langle v_x|A|v_x\rangle}{w_x}.
$$

Then $\mathrm{tr}(A f(H))/\mathrm{tr}(f(H))$ is the mean of $a_x$ with weights $\nu_x w_x$. Seeds with zero weight drop out. This identity holds for any Hamiltonian. For interacting fermions, replacing each $v_x$ by a single Slater determinant makes the result approximate.

The [thermal trace functions](../reference/gaussianx/observable/thermal.md) separate the choice of initial states, the filter and the observable. For a uniform discrete measure, the same function `evaluate(x)` returning `(log_weight, moments)` suffices for both sums and sampling.

```python
from gaussianx.observable import sampling, thermal

trace = thermal.sum_trace(evaluate, seeds)
chains = sampling.metropolis(key, starts, evaluate, propose, burn=100, half=1000)
```

For a nonuniform measure pass $\log \nu_x$ as `log_measure` to `sum_trace`. If all log weights contain a large common offset, adding the two logarithms term by term can erase the multiplicities. `scaled_filter_amplitudes` separates the spectral scale from the relative log norm. `FilteredKets` keeps a single `log_scale` for all blocks. It cancels in their relative probabilities. The [four-spin example](https://github.com/LionSR/gaussianx/blob/main/examples/thermal_filters.py) checks the sum, a Markov chain and integration over energy windows. Check convergence of independent chains separately from the approximation to $v_x$.

One can enlarge the variational space for each $x$ with `trajectory_basis` and diagonalize with `ProjectedSpectrum.from_branches`. Use `term` to evaluate one seed in its own space. Use `trace` to count each orthogonal state in a **common** space once. Adding traces over overlapping spaces would count some directions more than once.

For a long sum, `thermal.stream_trace` processes batches on the device and `thermal.host_trace` transfers one batch at a time. When each batch sums several contributions, return `thermal.ScaledTrace.from_seeds(evaluate, seeds, multiplicities)`. Supply the multiplicities themselves, including zeros for padding. Its numerator and mass share one scale until the last division. This preserves relative multiplicities when a large common energy shift would round the logarithms of two different masses to the same value.

At fixed spin populations, `space.site_permutations(p)` on a `SpinSectorSpace` returns a basis permutation and its fermionic signs. Pass the signs as `phases` to `fock.SymmetrySector.from_permutation`. Omitting them gives a different action whenever two occupied orbitals exchange order.

### Photon loss { #4-phase-space-open-quantum-systems-wignergaussiansum-gaussianlindblad data-figure="wigner" }

Losing one photon flips parity. Adding terms to `WignerGaussianSum` brings the difference between even and odd photon probabilities closer to the [exact result](../benchmarks/lcgs/tosca_2025_vmg.md#figure-3-single-mode-observable-dynamics-and-exponential-n_g-convergence).

<details markdown="1">
<summary>Lindblad dynamics</summary>

Gaussian functions with complex centers can capture negative Wigner fringes. `models.wigner_vmg` projects the Lindblad equation onto this family.

With a quadratic Hamiltonian and linear jump operators, a Gaussian fermion state stays Gaussian. `gaussian.lindblad` evolves the covariance directly. More general dissipators may require projection.

</details>

### Strongly correlated electrons { #5-hybrid-correlated-matter-gaussian-bosons-ngsed-ngsmps-quartetgaussian data-figure="hybrid" }

Keep the phonons Gaussian and [solve for the electrons](ngsmps.ipynb) with a matrix product state (MPS). A larger bond permits more electronic entanglement. Here that lowers the energy.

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

`driver.RealTime` projects each step onto the trial state’s tangent space. The projected oscillator conserves energy but runs ahead of the exact one. [Try a quench](quickstart.ipynb) and check both the energy and the motion.

<details markdown="1">
<summary>When projections agree</summary>

The time-dependent variational principle (TDVP) uses the geometry of the trial states. For a normalized pure state, remove the component parallel to the state from each parameter derivative to obtain $|V_\mu\rangle$. These tangent vectors determine the metric $g$ and symplectic form $\omega$.

$$
2\langle V_\mu | V_\nu \rangle = g_{\mu\nu} + i\omega_{\mu\nu}.
$$

Lagrangian and McLachlan projections agree on Kähler manifolds. Elsewhere they can predict [different motion](../benchmarks/bosonic_geometry/hackl_2020_geometry.md). See the [model guide](new_model.ipynb#tangent-geometry) for `tangent_geometry()`.

</details>

Near a stationary state, `observable.tangent.linearize` finds small oscillations. `observable.low_rank` gives [each mode’s response to a density probe](../benchmarks/bosonic_geometry/guaita_2019_bose_hubbard.md#figure-5-density-and-lattice-modulation-spectral-functions).

## Accuracy checks { #next-steps }

A [nonzero energy variance](examples.md#a-stationary-state-with-fluctuating-energy) rules out an eigenstate. Zero variance alone cannot identify the ground state. For small systems, compare with [exact diagonalization](../reference/gaussianx/fock/index.md).

For larger systems, [expand the trial family](#which-method-should-i-pick) and check your observable. On the [fermion ring](quickstart.ipynb#how-good-was-the-starting-state), the mean energy barely shifts even as its spread narrows. At finite temperature, look for [changes in the charge and pairing patterns](../benchmarks/electron_phonon/shi_2020_thermal.md#figure-1b-real-space-cdwsc-phase-separated-domains).
