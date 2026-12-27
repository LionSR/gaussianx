# Coupled Holstein flow

- **Target:** Homogeneous, real singlet non-Gaussian flow of [Shi, Demler & Cirac, SM43–46](https://arxiv.org/abs/1912.11907) in [src/gaussianx/models/holstein/](../../src/gaussianx/models/holstein/), jointly relaxing conditional displacement, fermion pairing, phonon squeezing, and thermal spectra at grand-canonical half filling ($\langle n_i\rangle = 1$ in the mean) on one Einstein oscillator per site.
- **Key result:** Matches scalar dimer stationary equations to printed precision and dense real-space Wick contractions to $1.5\times 10^{-14}$ in double precision.
- **Run all 24 stationary-point records** ([stationary.csv](stationary.csv)) from the repository root:

```sh
.venv/bin/python benchmarks/holstein/flow.py
```

Minimal Python usage (pass `T=0.` for the pure manifold):

```python
import jax
from gaussianx import holstein

with jax.enable_x64():
    model = holstein.nearest_neighbor((50, 50), omega_b=10.0, g=5.0)
    state = holstein.relax(model, T=0.5).checked().value
    print(holstein.observables(state, model, T=0.5))
```

## Stationary-point summary

Each row in the table is an independent relaxation initialized from a deterministic signed pairing field, with energies in units of $t = 1$. The table reports energy per site $E/N$, free energy per site $f/N$, entropy per site $S/N$, and the magnitude of the dressed on-site pair expectation.

| Shape | $\omega_b$ | $g$ | $T$ | $E/N$ | $f/N$ | $S/N$ | Pair magnitude |
|---|---:|---:|---:|---:|---:|---:|---:|
| Two sites | 1.25 | 0.63 | 0 | −1.38166412 | −1.38166412 | 0 | 0 |
| Two sites | 1.25 | 1.25 | 0 | −2.62593759 | −2.62593759 | 0 | 0.109084 |
| Two sites | 1.25 | 1.25 | 0.5 | −2.18177233 | −2.78462045 | 1.205696 | 0 |
| 4 × 4 | 2 | 1.5 | 0.5 | −2.79936349 | −3.15380047 | 0.708874 | 0 |
| 50 × 50 | 10 | 5 | 0 | −5.46173302 | −5.46173302 | 0 | 0.276464 |
| 50 × 50 | 10 | 5 | 0.5 | −5.41930249 | −5.47086371 | 0.103122 | 0.268968 |

## Conventions and reduction

- **Hamiltonian:** Using the [blocked basis](../../NOTATION.md), hopping is real and signed ($t_r = -t$ on nearest neighbors), onsite energy is zero, and electron–phonon coupling is $g x_i n_i$ with $n_i = n_{i\uparrow} + n_{i\downarrow}$. The phonon vacuum energy is subtracted (with $\mu = 0$).
- **Lattice and symmetries:** Translation-invariant arrays store one entry per site or momentum, with the inverse FFT normalized by $1/N$; periodic axes must be even, and a length-two axis carries one bond per pair. Inversion and particle–hole symmetry yield real transforms obeying $x_{k+Q} = x_k$ and $z_{k+Q} = -z_k$ for $Q = (\pi, \ldots, \pi)$.
- **Fermion and boson coordinates:** $r_k = (x_k, z_k)$ is the reduced fermion covariance in the [BCS convention](../shi_bcs/README.md). Diagonal phonon variances $X_q$ and $P_q$ use squeezing $s$ and thermal factor $\nu = \coth(D_b/2)$ via $X = \nu e^s$ and $P = \nu e^{-s}$.
- **Zero temperature and mode energies:** At $T = 0$, the solver enforces $\nu = 1$ and $|r_k| = 1$ directly to avoid singular thermal logarithms. Dimensionless mode energies are $D_b$ (bosons) and $E_f = 2|\mathbf{q}_k|$ (fermions, $T > 0$), where `k` and `q` label momenta and `State.q` stores the fermion logit vector at each $k$ (or the unit vector itself at $T = 0$).
- **Uniform displacement and structure factor:** Optimizing the $q = 0$ mode analytically sets $\lambda_{q=0} = g/\omega_b$, giving zero Gaussian first moments and physical displacement $-2g/\omega_b$, even when the total-density variance vanishes. For $q \neq 0$, define the inverse transforms $x_r, z_r$ and

$$
D_q = \tfrac12[1 + \mathrm{FFT}(x_r^2 - z_r^2)_q],\qquad
L_r = \mathrm{IFFT}(P_q\lambda_q^2)_r,\qquad Z_r = e^{L_r - L_0}.
$$

Here $D_q$ is the connected total-density structure factor, including anomalous contractions and the contact term. With an overline denoting a momentum average, the energy per site is

$$
E/N = -\sum_r t_r Z_r z_r + \tfrac{\omega_b}4\overline{X + P - 2} -
g^2/\omega_b + \overline{(\omega_b\lambda^2 - 2g\lambda)D}.
$$

The dressed on-site pair expectation is $-\overline{x_k}\exp[-2\overline{P\lambda^2}]/2$, the doublon density is $\overline{D}/2$, and the entropy counts two independent fermionic modes and one oscillator per momentum.

- **Flow equations:** Differentiating the total energy gives $h = -\partial_r E$, $h_x = \omega_b e^s$, and $h_p = 4e^{-s}\partial_P E$, where $h_x$ and $h_p$ act on the phonons. Zero mean momentum eliminates the moving-frame fermion rotation, and stationary uniform displacement eliminates the position connection. The remaining phonon and variational-transformation equations are

$$
\dot s = \tfrac12(\nu + \nu^{-1})(h_p - h_x),\qquad
\dot D_b = h_x + h_p - 2T D_b,\qquad
2 P D\thinspace\dot\lambda = -\partial_\lambda E.
$$

The third equation is solved diagonally on the support of $D$. Fermions evolve by SM45 in logit coordinates at $T > 0$ and by $\dot r = 2[h - r(h\cdot r)]$ at $T = 0$. Each right-hand side costs $O(N\log N)$ time and $O(N)$ memory via FFTs inside a single JAX-compiled loop.

- **Scope and numerical caveats:** This solver locates stationary points within the homogeneous singlet family (excluding CDW order and phase-diagram sweeps). Because fixed-step RK4 can overshoot on stiff parameters and an exactly normal thermal seed can remain on a higher-energy stationary branch, verify convergence by reducing the step size and comparing seeds.

## Checks and timing

- **Dimer equations:** Ground and thermal dimer solutions at both couplings agree to printed precision with independent scalar stationary equations. At $T = 0$, writing $z_k = (-m, m)$, $\ell = \lambda_\pi$, $A = g^2/\omega_b$, and $Z = \exp(-P_\pi\ell^2)$ gives $m = \min(1, Z/A)$, $\ell = g/(\omega_b + 2P_\pi m Z)$, and $P_\pi^2 = \omega_b/(\omega_b + 8\ell^2 m Z)$.
- **Dense Wick comparison:** At nonstationary snapshots on two sites, four sites, and a $4\times 4$ lattice, the energy, entropy, free energy, and doublon density agree with dense real-space Wick contractions to $1.5\times 10^{-14}$ in double precision. The flow decreases the objective at these snapshots, and directional slopes match central differences within $6\times 10^{-11}$.
- **Multi-seed and step-size sweep:** The 24 CPU runs compare RK4 step sizes `0.02` and `0.01` with initial pairing seeds `0.1` and `-0.4`, terminating when the maximum absolute velocity component falls below $10^{-9}$, and compare pair magnitudes across the two seed signs.
- **CPU timing:** On one Apple Silicon CPU device (Python 3.14.10, JAX 0.12.1, x64), the $50\times 50$ run took 0.26 s at $T = 0$ (326 steps) and 1.14 s at $T = 0.5$ (1311 steps). Times are medians of three full `relax` calls after compilation, including state initialization and host synchronization on the residual (CPU-only measurement).

---

## Fixed-state check: one electron on a bond

Run [bond.py](bond.py) for a fixed trial state with one electron in a bonding orbital, zero boson first moments, and two independent thermal oscillators ($\omega = 1.25$, $g = 0.63$, $T = 0.5$, hopping $-t = -1$). Only the oscillator reference is thermal.

With $[x_i, p_j] = 2i\delta_{ij}$ and $U_S = \exp(i p^T\lambda n)$, the displacement shifts as $U_S^\dagger x U_S = x - 2\lambda n$. For potential $x^T K_x x / 4 + x^T B_x n$, the transformed linear and density-interaction coefficients are

$$
G = B_x - K_x\lambda,\qquad
V = 2(\lambda^T K_x\lambda - \lambda^T B_x - B_x^T\lambda),
$$

with induced energy $n^T V n / 2$. For the ordinary Holstein model, $K_x = \omega I$ and $B_x = g I$, so $\lambda = (g/\omega) I$ cancels $G$. In the ion convention of [Knörzer et al., S15–S31](https://arxiv.org/abs/2108.13730), $B_x = -2\bar F_z I$, giving the opposite sign for the paper's residual relative to $G$.

Subtracting the free oscillator energy yields the exact expectation

$$
E = -t\exp[-(g/\omega)^2\coth(\omega/2T)] - g^2/\omega = -1.0587479987.
$$

Rescaling $\bar x = x/\sqrt{\omega}$ and $\bar p = \sqrt{\omega}p$ leaves both this energy and the hopping dressing $0.7412279987$ invariant. This script verifies coordinate invariance for the density-coupled transformation alone, separate from the full trapped-ion Hamiltonian with long-range parity strings.
