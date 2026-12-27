# One electron in the Lee–Low–Pines frame

Stationary Gaussian variational polaron states in the Lee–Low–Pines (LLP) frame for the 1D Holstein and SSH models ($t_0=1, \omega_0=0.5$, $N=50$ ring), targeting [Shi, Demler & Cirac, arXiv:1707.05902v1](https://arxiv.org/abs/1707.05902v1) (Sec. III, Figs. 1–7).

**Main results:**
- **Stationarity & polish:** All 100 multi-start optimizations across 52 sectors pass Newton-polished checks (max E28 residual $4.0\times 10^{-13}$, max purity defect $3.9\times 10^{-15}$).
- **SSH $g=1$ minimum:** The continuous variational band minimum sits at $k^*=0.82192$ ($E=-3.691266$), while the lowest 50-site ring momentum is $j=7$ ($2\pi\cdot 7/50 = 0.8796 \approx 0.88$).
- **Perturbative limits:** Weak coupling agrees with Rayleigh–Schrödinger theory through $O(g^2)$ with $O(g^4)$ remainder; at strong Holstein coupling ($g=1.5, 2$), the Gaussian LLP state matches the first-order Lang–Firsov band ($E^{(1)}$) and sits above second-order strong-coupling theory by `0.24` and `0.13`.

**Paper comparisons:** [Figs. 1–4 point by point](published/README.md) · [Figs. 6–7 maps](quench/README.md) · [Fig. 5 & two-time analysis](../overlap/GRAM.md)  
**Controls & files:** [SSH band minimum](#ssh-dispersion-minimum-at-g1) · [Perturbative limits](#weak-coupling-and-the-atomic-limit) · [Minimizer](MINIMIZE.md) · [JAX functional](../../src/gaussianx/models/polaron.py) · [Summary plot](ground.pdf) · [Energies & weights](bands.csv) · [Conditional clouds](clouds.csv)

**Quick start (from the `gaussianx` root with figures extras installed):**

```sh
e=benchmarks/polaron
.venv/bin/python -B "$e/check.py"               # analytic checks and short RK4 pilot
.venv/bin/python -B "$e/ground.py"              # N=8 pilot
out=$(mktemp -d)
.venv/bin/python -B "$e/ground.py" --target "$out" # N=50 in scratch
.venv/bin/python -B "$e/ground.py" --plot "$out"   # render scratch CSVs
.venv/bin/python -B -m benchmarks.polaron.minimum --write  # SSH g=1 minimum, about 7 minutes
.venv/bin/python -B -m benchmarks.polaron.limits --write   # perturbative limits, about 3 minutes
```

## What was computed

We model one electron coupled to Einstein phonons ($t_0=1$, $\omega_0=0.5$, zero-point energy subtracted). Each row reports a stationary variational state of the Gaussian LLP ansatz at fixed momentum $k$ in radians. Matching the paper's cloud captions, we evaluate the LLP Hamiltonian as a function of continuous $k$ while phonon momenta lie on the 50-site periodic grid ($\pi/2$ and $0.88$ sit off the discrete 50-site electron grid).

| Cloud panel | $g$ | $k$ | $E_k$ | $Z_k$ | $\langle x_0\rangle$ | $\mathrm{var}(x_0)$ | $\mathrm{var}(p_0)$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Holstein 2a,c | 1 | 0 | -2.768239 | 0.355547 | -1.80894 | 1.54479 | 0.66607 |
| Holstein 2b,d | 1 | $\pi/2$ | -2.285196 | 0.069991 | -2.78478 | 1.52799 | 0.80412 |
| SSH 4a,c | 0.5 | 0 | -2.302023 | 0.763316 | 0 | 1.68698 | 0.61918 |
| SSH 4b,d | 1 | 0.88 | -3.688858 | 0.336193 | 0 | 5.62761 | 0.38458 |

Each cloud conditions on the electron at site zero. In `clouds.csv`, row $i$ stores both quadrature means, the momentum variance, and all connected $xx$ entries at $(i,j)$ including vacuum (while `ground.pdf` subtracts the identity to display correlations). For SSH at $g=1, k=0.88$, the displacement at site $+1$ is $-0.92503$ and the central momentum is $+0.40027$.

These 52 sectors form a coarse overview; the [digitized figure comparison](published/README.md) solves all 26 ring momenta $2\pi j/50$. Holstein exhibits band narrowing and bare-weight suppression. For SSH, $g=0.5$ has its minimum at $k=0$, whereas $g=1$ drops from $-3.491747$ at $k=0$ to $-3.690349$ at $\pi/4$ (below its value at $0.88$); SSH at $g=1.5, 2$ has two samples each here.

## SSH dispersion minimum at $g=1$

[Scan](minimum.csv) · [Script](minimum.py)

**The continuous variational minimum sits at $k^*=0.82192$, while the lowest 50-site ring momentum is $2\pi\cdot7/50=0.8796$ (the paper's "0.88").** The lower energy at $\pi/4$ is consistent with this because $\pi/4$ lies off the 50-site ring grid and closer to $k^*$.

| $k$ | | $E_k$ | $Z_k$ |
|---:|---|---:|---:|
| 0.753982 | ring, $j=6$ | $-3.688139$ | 0.341355 |
| 0.785398 | $\pi/4$ | $-3.690349$ | 0.340581 |
| **0.821915** | $dE/dk=0$ | $-3.691266$ | 0.339249 |
| 0.879646 | ring, $j=7$ | $-3.688888$ | 0.336215 |
| 0.880000 | caption | $-3.688858$ | 0.336193 |
| 1.005310 | ring, $j=8$ | $-3.666513$ | 0.325587 |

The scan spans $0.60\le k\le1.05$ in steps of $0.01$ plus ring momenta $j=4,\ldots,9$, continued in both directions; $k^\ast$ solves $\partial E/\partial k = 0$ via the Hellmann–Feynman slope along the reoptimized branch ([`solvers.zero`](../../src/gaussianx/solvers.py), tolerance $10^{-10}$). Ring momentum $j=7$ sits $7.5\times10^{-4}$ below $j=6$ and $2.4\times10^{-3}$ above $E(k^\ast)$, far below the $0.028$ energy height of one pixel in printed Fig. 3(a).

- **Independent starts:** Six random displaced and squeezed starts (displacements of scale 0.5, Cholesky entries 0.15) at each of $j=6$, $k^*$, and $j=7$ reach the continued energy within $1.2\times10^{-14}$, all with positive-definite chart Hessians (lowest eigenvalue $0.25$).
- **Cross-architecture agreement:** $k^*$, $E$, and $Z$ agree to all printed digits ($0.82191509$, $-3.691266158288$, $0.3392487316$) between an Apple M5 and a Linux x86_64 CPU.
- **Ring size:** At the same electron momenta, [25 and 100 phonon sites](published/sizes.csv) shift the $g=1$ SSH band near $k^*$ by less than $10^{-5}$.

Here $k^*$ locates the minimum of the variational Gaussian LLP energy curve.

## Weak coupling and the atomic limit

[Weak coupling](weak.csv) · [Atomic limit](atomic.csv) · [Script](limits.py) · Formulas in `polaron.weak_coupling` and `polaron.strong_coupling`, [tested](../../test/variational/test_polaron.py) against the stationary state and an exact three-site ring.

**Weak coupling: agreement through $g^2$.** One-phonon Rayleigh–Schrödinger theory on the 50-site ring gives $E=\varepsilon_k-\sum_q|M_q|^2/\Delta_q$ and $Z=1-\sum_q|M_q|^2/\Delta_q^2$ with $\Delta_q=\omega_0+\varepsilon_{k-q}-\varepsilon_k$. The Gaussian minimum matches through $O(g^2)$ with an $O(g^4)$ remainder:

| Model | $k$ | $(E-E^{(2)})/g^4$ at $g=\tfrac1{16},\tfrac18,\tfrac14,\tfrac12$ | $E-E^{(2)}$ at $g=\tfrac12$ |
|---|---:|---|---:|
| Holstein | 0 | $-0.0782,\ -0.0784,\ -0.0792,\ -0.0826$ | $-0.0052$ |
| Holstein | 0.3770 | $-0.0203,\ -0.0201,\ -0.0200,\ -0.0247$ | $-0.0015$ |
| SSH | 0 | $-0.845,\ -0.847,\ -0.855,\ -0.832$ | $-0.0520$ |
| SSH | 0.3770 | $-0.575,\ -0.523,\ -0.396,\ -0.303$ | $-0.0189$ |

At $k=0.6283$, the smallest energy denominator is $0.118$ (near the one-phonon threshold $\cos k=1-\omega_0/2t_0$, $k=0.7227$), so second-order perturbation theory breaks down already at $g=\tfrac1{16}$ (coefficients 3.8 for Holstein and 22 for SSH without settling).

Beyond this threshold, the exact ground state at momentum $k$ is the polaron at the band minimum plus one free phonon at $E_{\min}+\omega_0$. Like the published curves, the Gaussian band continues along an excited stationary branch above that continuum (e.g., $-2.149$ at $k=\pi$ for $g=1$ SSH against $E_{\min}+\omega_0=-3.19$).

**Atomic limit: first order in $t_0$.** At $t_0=0$, the displaced on-site cloud is exact (`check.py`). To first order in $t_0$, it gives the Lang–Firsov band $E^{(1)}=-g^2/\omega_0-2t_0e^{-S}\cos k$ with $S=(g/\omega_0)^2$. The exact second-order term $-(2t_0^2/\omega_0)e^{-2S}[F(2S)+F(S)\cos2k]$ with $F(x)=\sum_{m\ge1}x^m/(m\thinspace m!)$ arises from virtual hops that leave the phonon cloud behind and approaches $-t_0^2\omega_0/g^2$.

| $g$ | $t_0$ | $k$ | $E$ | $E^{(1)}$ | $E^{(2)}$ | Captured |
|---:|---:|---:|---:|---:|---:|---:|
| 1.5 | 1 | 0 | $-4.500255$ | $-4.500247$ | $-4.736551$ | $3.5\times10^{-5}$ |
| 2 | 1 | 0 | $-8.0000002$ | $-8.0000002$ | $-8.129177$ | $1.4\times10^{-10}$ |
| 1 | 0.05 | 0 | $-2.001950$ | $-2.001832$ | $-2.003359$ | 0.077 |
| 1 | 0.1 | 0 | $-2.004190$ | $-2.003663$ | $-2.009774$ | 0.086 |
| 1 | 0.2 | 0 | $-2.010152$ | $-2.007326$ | $-2.031769$ | 0.116 |

Here "Captured" equals $(E-E^{(1)})/(E^{(2)}-E^{(1)})$. **At $g=1.5$ and $2$, the Gaussian LLP state coincides with the Lang–Firsov state and sits above $E^{(2)}$ by about $0.24$ and $0.13$** (5% and 1.6% of total energy), matching the flat bands at $-4.5$ and $-8$ in Fig. 1(a). At $t_0=1$ ($t_0/(S\omega_0)=0.22$ and $0.125$), $E^{(2)}$ is a second-order perturbative estimate; on an exact three-site ring at $S=0.49$, the formula reproduces the $t_0^2$ coefficient within $0.2$%, of which the Gaussian minimum captures a fraction.

## Signs, fields and optimization

We use [blocked momentum quadratures](../../NOTATION.md) with $q=2\pi j/N$ and $b_d=\sum_q e^{iqd}b_q/\sqrt N$. In Eq. (54) with $T=e^{iQ_b}$, the forward term is $e^{-ik}T[-t_0+g(x_1-x_0)]$ plus its adjoint for SSH, and omits bond modulation while adding $+gx_0$ for Holstein. With $f=e^{iq}$ and $D=(1-f)/2$ repeated over both blocks,

$$
M=I+(\Gamma_b-I)D,\qquad y=M^{-1}\Delta_R,\qquad
u=\exp[-ik-(\log\det M+y^TD\Delta_R)/2],
$$

giving $u=e^{-ik}\langle T\rangle$, while the two SSH insertions in Eq. (56) combine to $2g\thinspace\mathrm{Re}[u\sum_q i(f_q-1)y_{p,q}]/\sqrt N$.

- **Continuous determinant phase:** On nonzero modes, $D^{-1}=I+iB$ with $B$ real diagonal. Factoring the principal block $G=LL^T$ of $\Gamma_b$ gives $\det M = \det(G+iB)/\det(I+iB)$, whose continuous phase from vacuum equals $\sum_j\arctan\lambda_j(L^{-1}BL^{-T}) - \sum_j\arctan B_j$. This reduces phase tracking to an on-device real symmetric eigendecomposition (avoiding nonsymmetric host-LAPACK calls on GPU), while derivatives use the smooth local log determinant.
- **Charts & observables:** The coherent chart sets $M=I$ with zero covariance solves, and spatial clouds use orthonormal inverse FFTs on both covariance axes. General `energy` and `fields` accept nonzero $xp$ blocks and both means (`fields` returns $E, 2\partial_{\Delta_R}E, 4\partial_{\Gamma_b}E$ with symmetric matrix derivative); `residue` and `cloud` implement Eqs. (61) and (63)–(65).
- **Real-wavefunction chart:** Stationary states are found directly using [compiled L-BFGS](MINIMIZE.md) on a real-wavefunction chart (Holstein is real in momentum Fock space; a quarter turn makes SSH real). Only $x$ means (SSH: $p$ means) vary alongside active covariance $LL^T$ and inverse conjugate covariance with zero mixed block, enforcing purity automatically within the real-wavefunction sector. Squeezed phonon number `n_squeezed` is $(\mathrm{tr}\thinspace\Gamma_b-2N)/4$ (0.130, 0.287, 0.096, and 2.089 for the four clouds).

### Reusing the stationary calculation

`ground.py` scopes x64 to its CLI entry point; in external callers, enable x64 before creating seeds:

```python
import jax
from gaussianx import operator, polaron as llp

with jax.enable_x64():
    H = operator.Polaron(k=0.88, g=1.0, ssh=True)
    z = llp.stationary_seed(50)  # initial vacuum chart coordinates
    E, grad = llp.stationary_value_and_grad(z, *H)
    d = llp.stationary_diagnostics(z, H)
```

Pass `stationary_seed(n, atomic_g=g, omega=omega)` for the displaced Holstein atomic seed; `stationary_energy(z, *H)` evaluates the scalar objective.

`stationary_diagnostics` decodes the chart and calls `diagnostics(state, H)` (which also accepts a general pure `BosonGaussian`), returning energy, residue, squeezed occupation, full E28 and purity defects, and separate maxima for mean and mixed-covariance velocities (`rhs_x`, `rhs_p`, `rhs_xp`) in momentum-mode coordinates at fixed $k$. The unrestricted expectation and projected equations compile together, sharing the winding calculation.

### Acceptance and replay

Each sector starts from vacuum plus continuation from the preceding momentum (or atomic displacement for Holstein at $k=0$), followed by Cholesky Newton steps with the dense chart Hessian (`ground.polish`). **Every start is verified before ranking** against all criteria:

- L-BFGS stops at its gradient tolerance or rounding plateau within 1000 searches, with finite coordinates, gradient, and diagnostics;
- Positive-definite chart Hessian, physical $Z$ and squeezed occupation to roundoff;
- Chart vs. unrestricted energy error $<10^{-10}$, max E28 residual $<10^{-9}$, and purity defect $\max|\Gamma_b\sigma\Gamma_b-\sigma|<10^{-10}$.

Any failed start logs the sector and halts the scan immediately; among passing starts, the lowest objective wins. `seed_spread` records max minus min of the chart objectives across starts, and `hessian_min` records the lowest Hessian eigenvalue of the winner (certifying a local minimum within the real-wavefunction chart).

**Why archived SciPy L-BFGS-B tables differed before Newton polishing.** Early runs used SciPy L-BFGS-B alone and stopped 81 of 100 starts on the energy plateau (`ftol`) with gradients of $10^{-7}$ to $4\times10^{-6}$ above the requested $10^{-8}$ tolerance (where $g^2/\lambda$ sits below float64 energy rounding for $\lambda\ge0.053$).

Because plateau termination depends on BLAS rounding and thread count, coordinates varied by up to $1.7\times10^{-6}$. Every start belongs to the same basin with a positive-definite Hessian, and one Newton step collapses all starts onto one point.

| Largest difference | Archived L-BFGS-B tables against the polished ones | Two polished runs (8 and 3 BLAS threads) |
|---|---:|---:|
| $E$ | $1.0\times10^{-11}$ | 0 |
| $Z$ | $7.3\times10^{-8}$ | 0 |
| Squeezed occupation | $2.1\times10^{-6}$ | 0 |
| Any cloud entry | $2.3\times10^{-7}$ | 0 |

Zero means bit-identical across all twelve stored digits (only roundoff-level diagnostic columns vary). The stored [bands](bands.csv) and [clouds](clouds.csv) are Newton-polished: all 100 starts across 52 sectors pass with largest E28 residual $4.0\times10^{-13}$ and largest purity defect $3.9\times10^{-15}$.

Multiple local minima occur in four sectors (`seed_spread` $0.006$ for Holstein $g=1.375, k=0$, and $0.88$ to $0.93$ for SSH at $g=0.5, k=\pi$ and $g=1, k=3\pi/4, \pi$); at SSH $g=1, k=\pi$, six random starts reach $E=-1.2672$ ($Z=0.179$) above the continued $-2.1486$.

Although archived CSVs were generated with SciPy L-BFGS-B before Newton polishing, the [compiled Optax minimizer](MINIMIZE.md) reproduces 11 re-run sectors (20 starts, including the second minimum at SSH $g=1, k=3\pi/4$) within $5\times10^{-12}$ in every column of `bands.csv` (the 12-digit storage precision).

## Checks and time limits

`check.py` verifies the free vacuum branch $E=-2t_0\cos k$, $Z=1$ (which becomes an excited branch at large $k$) and both signs of atomic Holstein ($E=-g^2/\omega_0$, $x_0=-2g/\omega_0$, $Z=e^{-(g/\omega_0)^2}$). It also tests a wrapped determinant phase, finite-difference fields, and an independent position-wavefunction integral against the full momentum functional (including SSH bond ordering and mixed covariances).

At $N=8, g=1, k=0.88$, the pilot gives $(E,Z)=(-2.543487, 0.172441)$ for Holstein and $(-3.702326, 0.328674)$ for SSH.

The short-time vacuum injection integrates E29 with RK4 to $t=0.5$ at the four Fig. 6–7 $(k,\text{model})$ combinations ($g=1$): halving the step from 0.025 changes final site means and position variances by at most $3.4\times10^{-6}$, with fine-step endpoint energy and purity errors below $2\times10^{-7}$. See [quench](quench/README.md) for the long-time Figs. 6–7 maps and [overlap](../overlap/README.md) for phase-resolved return amplitudes and Fig. 5.
