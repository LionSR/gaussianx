# Coupled Holstein flow

The [solver](../../src/gaussianx/models/holstein/) implements the **homogeneous, real singlet** reduction of [Shi, Demler & Cirac, SM43–46](https://arxiv.org/abs/1912.11907). The conditional displacement, fermion pairing, phonon squeezing and both thermal spectra relax together. The calculation uses one Einstein oscillator per site and half filling **in the mean**, not projection to fixed particle number. It is not a comparison of competing CDW and superconducting minima.

~~~python
import jax
from gaussianx import holstein

with jax.enable_x64():
    model = holstein.nearest_neighbor((50, 50), omega_b=10.0, g=5.0)
    state, steps, residual = holstein.relax(model, T=0.5)
    print(holstein.observables(state, model, T=0.5))
~~~

Use `T=0.` for the pure manifold. To reproduce [all records](stationary.csv), run `.venv/bin/python benchmarks/holstein/flow.py`. Each row is an independent relaxation, not a continuation in temperature. The seed is a signed initial pairing field, not a random number. The table shows energy, free energy and entropy per site, and the magnitude of the **dressed** on-site pair expectation. Energies are in units of $t=1$.

| Shape | $\omega_b$ | $g$ | $T$ | $E/N$ | $f/N$ | $S/N$ | Pair magnitude |
|---|---:|---:|---:|---:|---:|---:|---:|
| Two sites | 1.25 | 0.63 | 0 | −1.38166412 | −1.38166412 | 0 | 0 |
| Two sites | 1.25 | 1.25 | 0 | −2.62593759 | −2.62593759 | 0 | 0.109084 |
| Two sites | 1.25 | 1.25 | 0.5 | −2.18177233 | −2.78462045 | 1.205696 | 0 |
| 4 × 4 | 2 | 1.5 | 0.5 | −2.79936349 | −3.15380047 | 0.708874 | 0 |
| 50 × 50 | 10 | 5 | 0 | −5.46173302 | −5.46173302 | 0 | 0.276464 |
| 50 × 50 | 10 | 5 | 0.5 | −5.41930249 | −5.47086371 | 0.103122 | 0.268968 |

## Conventions and reduction

Use the [blocked basis](../../NOTATION.md). The Hamiltonian has real signed hopping $t_r=-t$ on nearest neighbours, zero onsite, and local interaction $g x_i n_i$ with $n_i=n_{i\uparrow}+n_{i\downarrow}$. We subtract the phonon vacuum energy, not $\mu N$. Translation-invariant arrays have one entry per site or momentum, with inverse FFT normalized by $1/N$. A length-two direction has **one** bond per pair. Periodic axes must be even. Inversion and particle–hole symmetry give real transforms, $x_{k+Q}=x_k$ and $z_{k+Q}=-z_k$ with $Q=(\pi,\ldots,\pi)$.

Write $r_k=(x_k,z_k)$ for the reduced fermion covariance vector in the [BCS convention](../shi_bcs/README.md), not the phonon position. Let $X_q$ and $P_q$ be the two diagonal phonon variances. We use $X=\nu e^s$, $P=\nu e^{-s}$ with $s$ the squeezing coordinate and $\nu=\coth(D_b/2)$. At zero temperature impose $\nu=1$ and unit length of $r_k$ instead of differentiating singular thermal logarithms. The dimensionless mode energies are $D_b$ for bosons and $E_f=2|\mathbf q_k|$ for fermions at positive temperature. Here $k,q$ label momenta; the State field `q` stores the **fermion logit vector** at each $k$ (the unit vector itself at zero temperature).

The uniform displacement is optimized analytically: $\lambda_{q=0}=g/\omega_b$, Gaussian first moments vanish, and the physical position is $-2g/\omega_b$. This fixes the zero mode even when the total-density variance vanishes. For the other modes define

$$
D_q=\tfrac12[1+\mathrm{FFT}(x_r^2-z_r^2)_q],\qquad
L_r=\mathrm{IFFT}(P_q\lambda_q^2)_r,\qquad Z_r=e^{L_r-L_0}.
$$

Here $x_r,z_r$ denote inverse transforms. $D_q$ is the connected total-density structure factor, including anomalous contractions and the contact term. With an overline denoting a momentum average, the energy per site is

$$
E/N=-\sum_r t_r Z_r z_r +\tfrac{\omega_b}4\overline{X+P-2}
- g^2/\omega_b + \overline{(\omega_b\lambda^2-2g\lambda)D}.
$$

The on-site pair is $-\overline{x_k}\exp[-2\overline{P\lambda^2}]/2$, not a gap energy. The doublon density is $\overline D/2$. Entropy counts two independent fermionic modes and one oscillator per momentum.

The code differentiates **total** energy to obtain $h=-\partial_r E$, $h_x=\omega_b e^s$, $h_p=4e^{-s}\partial_P E$. The last two fields are phononic. At zero mean momentum the fermion rotation from the moving frame vanishes; the position connection vanishes because the uniform displacement is stationary. The remaining oscillator and transformation equations read

$$
\dot s=\tfrac12(\nu+\nu^{-1})(h_p-h_x),\qquad
\dot D_b=h_x+h_p-2T D_b,\qquad
2 P D\,\dot\lambda=-\partial_\lambda E.
$$

Use the last equation only on the support of $D$. This is a diagonal metric solve, not ordinary gradient descent. The fermion update uses SM45 in logit coordinates at positive temperature and $\dot r=2[h-r(h\cdot r)]$ on the pure manifold. FFT contractions cost $O(N\log N)$ per right-hand side and store $O(N)$ lattice data. JAX compiles the complete iteration loop. Fixed RK4 steps are not an unconditional descent guarantee: use a smaller step for stiff parameters and compare seeds. An exactly normal thermal seed can stay on a higher stationary branch.

## Checks

- Ground and thermal dimer solutions at both couplings agree to the quoted precision with independent scalar stationary equations. For example, at $T=0$ write $z_k=(-m,m)$, $\ell=\lambda_\pi$, $A=g^2/\omega_b$ and $Z=\exp(-P_\pi\ell^2)$. Then $m=\min(1,Z/A)$, $\ell=g/(\omega_b+2P_\pi m Z)$ and $P_\pi^2=\omega_b/(\omega_b+8\ell^2 m Z)$.
- At nonstationary snapshots on two sites, four sites and a $4\times4$ lattice, the energy, entropy, free energy and doublon density agreed with dense real-space Wick contractions to $1.5\times10^{-14}$ in double precision. The flow decreased the objective at these snapshots. Directional slopes agreed with central differences within $6\times10^{-11}$.
- The 24 CPU runs compare steps 0.02 and 0.01 and pairing seeds 0.1 and −0.4. The stopping criterion is maximum absolute component of the velocity below $10^{-9}$. Compare magnitudes across the two signs. This verifies stationary points in the chosen family, not a full phase diagram or a thermal critical temperature.

**CPU timing, not a speedup claim.** On an Apple Silicon CPU (Python 3.14.10, JAX 0.12.1, x64, one CPU device), the $50\times50$ example above took 0.26 s at zero temperature (326 steps) and 1.14 s at $T=0.5$ (1311 steps). These are medians of three complete `relax` calls per temperature after compilation, including state initialization and host synchronization on the residual. No GPU or distributed measurements.

---

## Fixed-state check: one electron on a bond

[Run the example](bond.py) for one electron in a bonding orbital with zero boson first moments. The two independent thermal oscillators have $\omega=1.25$, $g=0.63$, $T=0.5$ and hopping $-t=-1$. Only the oscillator reference is thermal. This is a fixed trial state, not the interacting thermal equilibrium.

For $[x_i,p_j]=2i\delta_{ij}$ and $U_S=\exp(i p^T\lambda n)$, the displacement is $U_S^\dagger x U_S=x-2\lambda n$. Write the potential as $x^TK_xx/4+x^TB_xn$. Its transformed linear and density coefficients are

$$
G=B_x-K_x\lambda,\qquad
V=2(\lambda^T K_x\lambda-\lambda^TB_x-B_x^T\lambda),
$$

with induced energy $n^TVn/2$. For ordinary Holstein, $K_x=\omega I$, $B_x=gI$, and $\lambda=(g/\omega)I$ cancels $G$. For the ion convention of [Knörzer et al., S15–S31](https://arxiv.org/abs/2108.13730), $B_x=-2\bar F_z I$ and the paper's residual has the **opposite** sign from $G$ above.

After subtracting the free oscillator energy, the predicted result is

$$
E=-t\exp[-(g/\omega)^2\coth(\omega/2T)]-g^2/\omega=-1.0587479987.
$$

Rescaling $\bar x=x/\sqrt{\omega}$ and $\bar p=\sqrt{\omega}p$ leaves both this energy and the hopping dressing $0.7412279987$ invariant. This checks a change of coordinates only, not equivalence to the full trapped-ion Hamiltonian with long-range parity strings.
