# Introduction to methods

A single Gaussian state describes four fermions on a ring after a quench to noninteracting hopping, whereas capturing the interference fringes of a Kerr cat state requires a superposition of Gaussians.

## Method selection

![Start with a Gaussian for weak interactions. Dress electrons with phonons, use parity or superpositions for magnetic impurities, project Slater determinants or use four-mode blocks for repulsive Hubbard models, and use Wigner sums for cavities and bosonic qubits. Check small systems by exact diagonalization.][method-guide]

[method-guide]: ../assets/user_guide/methods.svg

## Gaussian states and Wick’s theorem

A general pure state of $N$ fermionic modes requires $2^N$ amplitudes, whereas a Gaussian state requires only $O(N^2)$ parameters and Wick’s theorem determines all higher correlations from the first moments and covariance.

<figure class="doc-figure">

[![Four extensions of a Gaussian reference. Dress a particle with a phonon cloud, superpose wave packets, expand a Wigner function, or treat correlated electrons separately from Gaussian phonons.](../assets/user_guide/methods_map.svg)](../assets/user_guide/methods_map.svg)

<figcaption>

In the [one-site model](non_gaussian.ipynb), an electron shifts the equilibrium position of the oscillator while each occupation sector remains Gaussian.

</figcaption>

</figure>

## Applications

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

An exact electron solver stores every allowed configuration, whereas a uniform Gaussian state needs only one small covariance block per momentum, making Bose–Hubbard spectra feasible on much larger lattices.

Some benchmarks use smaller lattices than the published papers (for example 8–10 sites instead of 16 in Hubbard–Holstein, and 40 instead of 400 in the Anderson impurity entropy benchmark); see each benchmark page for exact sizes.

</details>

## Variational methods

### Displacement and covariance

A squeezed wave packet can narrow in position without shifting its center. In `BosonGaussian`, the displacement $\Delta_R$ sets the center and the covariance $\Gamma_b$ stores widths and correlations (see [Notation and units](../notation.md)).

<details>
<summary>State representation and storage</summary>

For $N$ bosonic modes, $\Gamma_b$ is a $2N \times 2N$ matrix; on a uniform lattice, `BlochBosonGaussian` stores one block per momentum so storage scales linearly with the number of unit cells.

`FermionGaussian` stores normal and pairing correlations in $\Gamma_f$, whereas `SpinSlater` stores the occupied orbitals for each spin at fixed particle numbers.

</details>

### An electron and its phonon cloud

An occupied site shifts the equilibrium position of the local oscillator; in the [shifted frame](non_gaussian.ipynb), `NonGaussian` represents both occupation peaks with a single Gaussian reference.

<details>
<summary>How the change of frame works</summary>

A unitary $U(\xi_u)$ dresses a pure or mixed Gaussian reference with parameters $\xi_g$.

$$
\begin{aligned}
|\Psi(\xi)\rangle &= U(\xi_u)\thinspace|\Psi_G(\xi_g)\rangle,\\
\rho(\xi) &= U(\xi_u)\thinspace\rho_G(\xi_g)\thinspace U(\xi_u)^\dagger.
\end{aligned}
$$

The **symbolic pullback** moves $U$ onto the Hamiltonian without building its full matrix.

$$
\tilde{H}(\xi_u) = U(\xi_u)^\dagger H U(\xi_u).
$$

Evaluating $\tilde{H}$ in the Gaussian reference avoids constructing the full Hilbert space, and unitarity preserves the von Neumann entropy, $S(\rho) = S(\rho_G)$.

</details>

#### Transformations by physical system

![An electron distorts the lattice. Lee–Low–Pines follows a mobile impurity. Conserved parity separates a spin impurity from its bath. Gauss’s law couples distant charges on an open U(1) chain. Ising phases can entangle spins.][transformation-guide]

[transformation-guide]: ../assets/user_guide/transformations.svg

### Coherent superpositions and statistical mixtures

`GaussianSum` adds complex amplitudes, which can cancel to produce dark interference fringes; `GaussianMixture` adds probabilities, producing a smooth distribution without interference. [Compare the two](lcgs.ipynb).

<details>
<summary>Overlaps, symmetry, and entropy</summary>

For $M$ states $|\phi_a\rangle$, the superposition uses complex amplitudes $c_a$ and the mixture uses probabilities $p_a$.

$$
\begin{aligned}
|\Psi\rangle &= \sum_{a=1}^{M} c_a\thinspace|\phi_a\rangle,\\
\rho &= \sum_{a=1}^{M} p_a\thinspace|\phi_a\rangle\langle\phi_a|.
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
v_x=\sqrt{f(H)}\thinspace|x\rangle,\qquad
w_x=\Vert v_x\Vert^2,\qquad a_x=\frac{\langle v_x|A|v_x\rangle}{w_x}.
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

For a spin-invariant Hubbard Hamiltonian, each multiplet of spin $S$ contributes $2S+1$ states to the canonical trace. One can work in the sector $S_z=0$ for an even particle number or $S_z=1/2$ for an odd one and restore this multiplicity with `SpinMixture.gibbs`. The [optional QuSpin check](https://github.com/LionSR/gaussianx/blob/main/test/ed/test_quspin_thermal.py) sums over all spin populations on two small tori. For a second check, `QuSpinEDBackend.sector_embedding` gives a sparse isometry $P$ in the same occupation basis. When $\rho$ has all the symmetries used by `ed.plan`, count the eigenvalues of $P^\dagger\rho P$ with weight `sector.multiplicity`. Translation phases can make these blocks complex even for real hopping.

For a long sum, `thermal.stream_trace` processes batches on the device and `thermal.host_trace` transfers one batch at a time. When each batch sums several contributions, return `thermal.ScaledTrace.from_seeds(evaluate, seeds, multiplicities)`. Supply the multiplicities themselves, including zeros for padding. Its numerator and mass share one scale until the last division. This preserves relative multiplicities when a large common energy shift would round the logarithms of two different masses to the same value.

At fixed spin populations, `space.site_permutations(p)` on a `SpinSectorSpace` returns a basis permutation and its fermionic signs. Pass the signs as `phases` to `fock.SymmetrySector.from_permutation`. Omitting them gives a different action whenever two occupied orbitals exchange order.

### Photon loss

Single-photon loss flips photon parity; adding terms to `WignerGaussianSum` systematically reduces the parity error relative to exact master-equation evolution.

<details>
<summary>Lindblad dynamics</summary>

Gaussian functions with complex centers can represent negative Wigner fringes, and `models.wigner_vmg` projects the Lindblad master equation onto this manifold.

Under a quadratic Hamiltonian and linear jump operators, a fermionic Gaussian state remains Gaussian and `gaussian.lindblad` evolves its covariance directly, whereas more general dissipators require variational projection.

For linear jump operators, `gaussian.lindblad` also gives the finite-time map $\Gamma_f \mapsto X\Gamma_f X^\dagger + Y$ as a `GaussianChannel` ([Bravyi and König](https://arxiv.org/abs/1112.2184)). Channels compose with `then`, `reset` returns some of the modes to a fixed state, and `steady_state` and `decay_rate` describe many repetitions. For a translation-invariant lattice, `QuadraticFermion.bloch_matrices` returns one small block per momentum, and the same channel functions act on the blocks through their batch axes:

```python
import jax.numpy as jnp
from gaussianx.gaussian import lindblad
from gaussianx.lattice import Lattice
from gaussianx.operator import QuadraticFermion

chain = Lattice.rectangular((1000,))
k = chain.momenta
h = QuadraticFermion.bloch_matrices(chain, k, t=1.0, mu=0.2, pairing=0.5)  # (1000, 2, 2)
loss = lindblad.jump_matrix(jnp.eye(1), jnp.zeros((1, 1)), 0.1)
Gamma = lindblad.linear_channel(h, loss, 0.5).steady_state()  # one block per momentum
```

If the Hamiltonian depends on time, `driven_channel` takes a function that returns $h_f$ for the control values of one step, and composes the steps.

`models.gaussian_cooling` applies this to a chain cooled by a second leg of bath modes that is reset after every cycle.

</details>

### Strongly correlated electrons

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

### Time evolution and response

`driver.RealTime` projects each time step onto the trial state’s tangent space; in the two-mode example, the projected trajectory conserves energy while running ahead of the exact phase.

<details>
<summary>When projections agree</summary>

The time-dependent variational principle (TDVP) uses the geometry of the trial states. For a normalized pure state, remove the component parallel to the state from each parameter derivative to obtain $|V_\mu\rangle$. These tangent vectors determine the metric $g$ and symplectic form $\omega$.

$$
2\langle V_\mu | V_\nu \rangle = g_{\mu\nu} + i\omega_{\mu\nu}.
$$

Lagrangian and McLachlan projections agree on Kähler manifolds, but they can produce different trajectories on non-Kähler manifolds. See [Writing a new model](new_model.ipynb) for `tangent_geometry()`.

</details>

Near a stationary state, `observable.tangent.linearize` computes normal-mode frequencies and `observable.low_rank` computes linear response functions. `observable.resolvent` gives the exact decay of a discrete level into a bath with bands and gaps.

## Accuracy checks

A nonzero energy variance shows that a state is not an eigenstate, though zero variance alone does not identify the ground state. For small systems, compare against exact diagonalization in `gaussianx.fock`.

For larger systems, enlarge the trial family and test convergence of the target observable: on the fermion ring, the energy variance drops substantially even when the mean energy barely shifts, and at finite temperature spatial charge and pairing patterns can change significantly.
