# One electron in the Lee–Low–Pines frame

[Shi, Demler & Cirac, Sec. III](https://arxiv.org/abs/1707.05902v1) · [JAX functional](../../src/gaussianx/models/polaron.py) · [summary plot](ground.pdf) · [energies and weights](bands.csv) · [conditional clouds](clouds.csv)

**Compared with the paper:** [Figs. 1–4 point by point](published/README.md) · [Figs. 6–7 maps](quench/README.md) · [Fig. 5 and the two-time analysis](../overlap/GRAM.md). **Controls:** [SSH band minimum](#where-is-the-ssh-minimum-at-g1) · [perturbative limits](#weak-coupling-and-the-atomic-limit) · [minimizer](MINIMIZE.md).

From the repository root with gaussianx and its figures dependencies installed:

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

Einstein phonons, $t_0=1$, $\omega_0=0.5$, one electron, no oscillator zero point. Each row is a stationary variational candidate at fixed $k$ in radians, not an exact eigenstate. As in the cloud captions, evaluate the LLP Hamiltonian as a function of continuous $k$: $\pi/2$ and $0.88$ are not exactly on the 50-site periodic electron grid. The phonon momenta are on the grid.

| Cloud panel | $g$ | $k$ | $E_k$ | $Z_k$ | $\langle x_0\rangle$ | $\mathrm{var}(x_0)$ | $\mathrm{var}(p_0)$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Holstein 2a,c | 1 | 0 | -2.768239 | 0.355547 | -1.80894 | 1.54479 | 0.66607 |
| Holstein 2b,d | 1 | $\pi/2$ | -2.285196 | 0.069991 | -2.78478 | 1.52799 | 0.80412 |
| SSH 4a,c | 0.5 | 0 | -2.302023 | 0.763316 | 0 | 1.68698 | 0.61918 |
| SSH 4b,d | 1 | 0.88 | -3.688858 | 0.336193 | 0 | 5.62761 | 0.38458 |

The cloud conditions on the electron at site zero. In the CSV, row $i$ holds both means, the momentum variance and all connected $xx$ entries at $(i,j)$, including vacuum; the plot subtracts the identity to show correlations. For SSH at $g=1,k=0.88$, the displacement at site $+1$ is $-0.92503$ and the central momentum is $+0.40027$.

These 52 sectors are a coarse sample; the [comparison with the digitized figures](published/README.md) uses the 26 ring momenta $2\pi j/50$ of the printed markers. Holstein shows band narrowing and suppression of the bare weight. For SSH, $g=0.5$ favors zero momentum, whereas for $g=1$ the energy falls from $-3.491747$ at zero to $-3.690349$ at $\pi/4$, below the value at $0.88$. SSH at $g=1.5,2$ has only two samples each here.

## Where is the SSH minimum at $g=1$?

[Scan](minimum.csv) · [script](minimum.py)

**The continuous minimum is at $k^*=0.82192$; among the momenta of the 50-site ring the lowest is $2\pi\cdot7/50=0.8796$, the paper's "$0.88$".** The earlier observation that $\pi/4$ lies lower than $0.88$ is correct and is not a contradiction: $\pi/4$ is not a ring momentum, and it is closer to $k^*$.

| $k$ | | $E_k$ | $Z_k$ |
|---:|---|---:|---:|
| 0.753982 | ring, $j=6$ | $-3.688139$ | 0.341355 |
| 0.785398 | $\pi/4$ | $-3.690349$ | 0.340581 |
| **0.821915** | $dE/dk=0$ | $-3.691266$ | 0.339249 |
| 0.879646 | ring, $j=7$ | $-3.688888$ | 0.336215 |
| 0.880000 | caption | $-3.688858$ | 0.336193 |
| 1.005310 | ring, $j=8$ | $-3.666513$ | 0.325587 |

The scan covers $0.60\le k\le1.05$ in steps of $0.01$ and ring momenta $j=4,\ldots,9$, continued in both directions; $k^*$ is the zero of the Hellmann–Feynman slope $\partial E/\partial k$ along the reoptimized branch ([`solvers.zero`](../../src/gaussianx/solvers.py), $10^{-10}$). The ring minimum $j=7$ lies $7.5\times10^{-4}$ below $j=6$ and $2.4\times10^{-3}$ above $E(k^*)$. The printed curve cannot decide this: one pixel of Fig. 3(a) is $0.028$ in energy.

- **Independent starts.** Six random displaced and squeezed chart points (displacements of scale 0.5, Cholesky entries 0.15) at each of $j=6$, $k^*$ and $j=7$ all reach the continued energy within $1.2\times10^{-14}$. Every end point has a positive-definite chart Hessian (lowest eigenvalue $0.25$).
- **Another machine.** $k^*$, $E$ and $Z$ agree to all printed digits ($0.82191509$, $-3.691266158288$, $0.3392487316$) between an Apple M5 and a cluster node.
- **Ring size.** With the same electron momenta, [25 and 100 phonon sites](published/sizes.csv) change the $g=1$ SSH band near the minimum by less than $10^{-5}$.

This is the minimum of the Gaussian LLP energy, not of the exact band.

## Weak coupling and the atomic limit

[Weak coupling](weak.csv) · [atomic limit](atomic.csv) · [script](limits.py) · formulas in `polaron.weak_coupling` and `polaron.strong_coupling`, [tested](../../test/variational/test_polaron.py) against the stationary state and an exact three-site ring

**Weak coupling: agreement through $g^2$.** One-phonon Rayleigh–Schrödinger theory on the 50-site ring gives $E=\varepsilon_k-\sum_q|M_q|^2/\Delta_q$ and $Z=1-\sum_q|M_q|^2/\Delta_q^2$, with $\Delta_q=\omega_0+\varepsilon_{k-q}-\varepsilon_k$. The Gaussian minimum differs from it by a remainder that scales as $g^4$:

| Model | $k$ | $(E-E^{(2)})/g^4$ at $g=\tfrac1{16},\tfrac18,\tfrac14,\tfrac12$ | $E-E^{(2)}$ at $g=\tfrac12$ |
|---|---:|---|---:|
| Holstein | 0 | $-0.0782,\ -0.0784,\ -0.0792,\ -0.0826$ | $-0.0052$ |
| Holstein | 0.3770 | $-0.0203,\ -0.0201,\ -0.0200,\ -0.0247$ | $-0.0015$ |
| SSH | 0 | $-0.845,\ -0.847,\ -0.855,\ -0.832$ | $-0.0520$ |
| SSH | 0.3770 | $-0.575,\ -0.523,\ -0.396,\ -0.303$ | $-0.0189$ |

At $k=0.6283$ the smallest denominator is $0.118$ (the one-phonon threshold is at $\cos k=1-\omega_0/2t_0$, $k=0.7227$) and second order fails already at $g=\tfrac1{16}$: the coefficient is 3.8 (Holstein) and 22 (SSH) and does not settle. Beyond the threshold the lowest exact state at momentum $k$ is the polaron at the band minimum plus one phonon, at $E_{\min}+\omega_0$. **The Gaussian band, like the printed one, continues above that threshold** (at $g=1$, SSH: $-2.149$ at $k=\pi$ against $E_{\min}+\omega_0=-3.19$). There it is a stationary state of the ansatz, not the lowest eigenvalue.

**Atomic limit: first order in $t_0$ only.** At $t_0=0$ the displaced on-site cloud is exact (`check.py`). To first order it gives the Lang–Firsov band $E^{(1)}=-g^2/\omega_0-2t_0e^{-S}\cos k$, $S=(g/\omega_0)^2$. The exact second-order term, $-(2t_0^2/\omega_0)e^{-2S}[F(2S)+F(S)\cos2k]$ with $F(x)=\sum_{m\ge1}x^m/(m\,m!)$, comes from virtual hops that leave the cloud behind and tends to $-t_0^2\omega_0/g^2$.

| $g$ | $t_0$ | $k$ | $E$ | $E^{(1)}$ | $E^{(2)}$ | Captured |
|---:|---:|---:|---:|---:|---:|---:|
| 1.5 | 1 | 0 | $-4.500255$ | $-4.500247$ | $-4.736551$ | $3.5\times10^{-5}$ |
| 2 | 1 | 0 | $-8.0000002$ | $-8.0000002$ | $-8.129177$ | $1.4\times10^{-10}$ |
| 1 | 0.05 | 0 | $-2.001950$ | $-2.001832$ | $-2.003359$ | 0.077 |
| 1 | 0.1 | 0 | $-2.004190$ | $-2.003663$ | $-2.009774$ | 0.086 |
| 1 | 0.2 | 0 | $-2.010152$ | $-2.007326$ | $-2.031769$ | 0.116 |

"Captured" is $(E-E^{(1)})/(E^{(2)}-E^{(1)})$. **At $g=1.5$ and $2$ the Gaussian LLP state is the Lang–Firsov state and misses the second-order lowering of about $0.24$ and $0.13$** (5% and 1.6% of the energy). The printed flat bands at $-4.5$ and $-8$ in Fig. 1(a) are this state, so the calculation and the paper agree with each other there and both lie above the exact energy by about that amount. $E^{(2)}$ is a perturbative estimate at $t_0=1$ ($t_0/S\omega_0=0.22$ and $0.125$), not a bound. On an exact three-site ring at $S=0.49$ the same formula reproduces the $t_0^2$ coefficient within $0.2\%$, and the Gaussian minimum captures part of it but not all.

## Signs, fields and optimization

Use [blocked momentum quadratures](../../NOTATION.md) with $q=2\pi j/N$, $b_d=\sum_q e^{iqd}b_q/\sqrt N$. In Eq. (54), with $T=e^{iQ_b}$ the forward term is $e^{-ik}T[-t_0+g(x_1-x_0)]$ for SSH; add its adjoint. For Holstein omit the bond modulation and add $+g x_0$. With $f=e^{iq}$ and $D=(1-f)/2$ repeated over both blocks, set

$$
M=I+(\Gamma_b-I)D,\qquad y=M^{-1}\Delta_R,\qquad
u=\exp[-ik-(\log\det M+y^TD\Delta_R)/2].
$$

Then $u=e^{-ik}\langle T\rangle$. In Eq. (56) the two SSH insertions combine to $2g\,\mathrm{Re}[u\sum_q i(f_q-1)y_{p,q}]/\sqrt N$. The square root is continued from vacuum, **not** by halving the principal argument of a determinant. On nonzero modes $D^{-1}=I+iB$ with $B$ real diagonal. For $G$ the corresponding principal block of $\Gamma_b$, $G=LL^T$, the determinant equals $\det(G+iB)/\det(I+iB)$. Its continuous phase is the sum of $\arctan$ of the eigenvalues of $L^{-1}BL^{-T}$ minus $\sum_j\arctan B_j$. This uses a real symmetric problem instead of a nonsymmetric eigensolver that can call host LAPACK on a GPU. Only the integer winding corrects the principal phase; derivatives use the smooth local log determinant. The coherent chart has $M=I$ and requires neither a covariance allocation nor a solve. The spatial clouds use orthonormal inverse FFTs on both covariance axes. The general `energy` and `fields` accept nonzero $xp$ blocks and both means; `fields` returns $E,2\partial_{\Delta_R}E,4\partial_{\Gamma_b}E$ with the symmetric matrix derivative. Use `residue` and `cloud` for Eqs. (61), (63)–(65).

Instead of integrating imaginary time, [compiled L-BFGS](MINIMIZE.md) minimizes a real-wavefunction chart: in momentum Fock space the Holstein coefficients are real and a quarter turn makes SSH real. Only $x$ means (SSH: $p$ means) vary, with full active covariance $LL^T$ and inverse conjugate covariance, no mixed block. This enforces purity but does not search for symmetry-breaking complex solutions. `n_squeezed` is $(\mathrm{tr}\,\Gamma_b-2N)/4$, excluding coherent phonons. For the four clouds it is 0.130, 0.287, 0.096 and 2.089 respectively.

### Reusing the stationary calculation

`ground.py` scopes x64 to its command line. In other callers, enable x64 before constructing the seed. For example:

```python
import jax
from gaussianx import operator, polaron as llp

with jax.enable_x64():
    H = operator.Polaron(k=0.88, g=1.0, ssh=True)
    z = llp.stationary_seed(50)  # vacuum, not an optimized point
    E, grad = llp.stationary_value_and_grad(z, *H)
    d = llp.stationary_diagnostics(z, H)
```

Use `stationary_seed(n, atomic_g=g, omega=omega)` for the displaced Holstein atomic limit. `stationary_energy(z, *H)` is the scalar objective. `stationary_diagnostics` decodes the chart and calls `diagnostics(state, H)`, also usable on a general pure `BosonGaussian`. It returns energy, residue, squeezed occupation, full E28 and purity defects, and separate maxima for the two mean velocities and mixed covariance velocity (`rhs_x`, `rhs_p`, `rhs_xp`). These are in momentum-mode coordinates, not site profiles or derivatives with respect to the fixed sector label $k$. The unrestricted expectation and projected equations compile together, sharing the winding calculation.

### Acceptance and replay

Start from vacuum and also try continuation from the preceding momentum, or the atomic displacement for Holstein at zero. Each L-BFGS end point is then polished by Cholesky Newton steps with the dense chart Hessian (`ground.polish`). **Check every start before ranking.** Require that the minimizer stopped at its gradient tolerance or on its rounding plateau within 1000 searches, a positive-definite Hessian, finite coordinates, gradient and diagnostics, physical $Z$ and squeezed occupation to roundoff, chart versus unrestricted energy error below $10^{-10}$, maximum absolute entry of both E28 right-hand sides below $10^{-9}$ and purity defect $\max|\Gamma_b\sigma\Gamma_b-\sigma|$ below $10^{-10}$. A failed start stops the scan after logging that sector; no retry or partial selection. Retain the lower objective. `seed_spread` is max minus min of the chart objectives over the starts of a sector, and `hessian_min` the lowest Hessian eigenvalue of the winner. A positive Hessian certifies a local minimum of the real chart, not stability against the excluded complex directions and not global optimality.

**Why the archived tables did not regenerate digit for digit.** The scan first ran SciPy L-BFGS-B without the Newton steps. It stopped 81 of the 100 starts on its energy plateau (`ftol`), with gradients of $10^{-7}$–$4\times10^{-6}$ instead of the requested $10^{-8}$: an energy difference $g^2/\lambda$ at such a gradient is below the rounding of $E$. The energy is then converged to $10^{-11}$, but the state is determined only to gradient over curvature, $\lambda\ge0.053$. Which point of that plateau is returned depends on rounding, and so on the BLAS and thread count. This is not a second minimum: every start has a positive-definite Hessian, and one Newton step moves the coordinates by at most $1.7\times10^{-6}$ and leaves all starts of a sector at the same point.

| Largest difference | Archived L-BFGS-B tables against the polished ones | Two polished runs (8 and 3 BLAS threads) |
|---|---:|---:|
| $E$ | $1.0\times10^{-11}$ | 0 |
| $Z$ | $7.3\times10^{-8}$ | 0 |
| Squeezed occupation | $2.1\times10^{-6}$ | 0 |
| Any cloud entry | $2.3\times10^{-7}$ | 0 |

Zero means identical at the twelve stored digits; only the roundoff-level diagnostic columns differ between the two runs. The stored [bands](bands.csv) and [clouds](clouds.csv) are the polished ones. Random starts find more minima: at SSH $g=1$, $k=\pi$ six random starts all end at $E=-1.2672$ ($Z=0.179$), above the continued $-2.1486$. All 100 starts across 52 sectors passed; the largest E28 right-hand side is $4.0\times10^{-13}$ and the largest purity defect $3.9\times10^{-15}$. Four sectors have a second, higher minimum from another start (`seed_spread` $0.006$ for Holstein $g=1.375$, $k=0$, and $0.88$–$0.93$ for SSH at $g=0.5,k=\pi$ and $g=1,k=3\pi/4,\pi$). The stored tables were written with SciPy L-BFGS-B before the Newton steps. [The compiled minimizer](MINIMIZE.md) that replaced it reproduces them after the same polish: 11 sectors re-run from 20 starts agree with [bands](bands.csv) within $5\times10^{-12}$ in every column, the stored precision, including the second minimum at SSH $g=1$, $k=3\pi/4$. The full scan was not repeated.

## Checks and time limits

`check.py` tests the free vacuum branch $E=-2t_0\cos k$, $Z=1$ (not necessarily the lowest state at large $k$) and both signs of atomic Holstein: $E=-g^2/\omega_0$, $x_0=-2g/\omega_0$, $Z=e^{-(g/\omega_0)^2}$. It also checks a wrapped determinant phase, finite-difference fields and an independent position-wavefunction integral against the full momentum functional, including SSH bond ordering and mixed covariances.

At $N=8,g=1,k=0.88$, the pilot gave $(E,Z)=(-2.543487,0.172441)$ for Holstein and $(-3.702326,0.328674)$ for SSH. The separate vacuum injection example uses E29 and RK4 to $t=0.5$ at the four momenta/model combinations of Figs. 6–7, all at $g=1$. Halving the step from 0.025 changed final site means and position variances by at most $3.4\times10^{-6}$; fine-step endpoint energy and purity errors were below $2\times10^{-7}$. This is a short check only. The long-time maps of Figs. 6–7 are in [quench](quench/README.md), the phase-resolved return amplitude and Fig. 5 in [overlap](../overlap/README.md).