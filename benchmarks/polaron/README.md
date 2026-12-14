# One electron in the Lee–Low–Pines frame

[Shi, Demler & Cirac, Sec. III](https://arxiv.org/abs/1707.05902v1) · [JAX functional](../../src/flowngs/models/polaron.py) · [summary plot](ground.pdf) · [energies and weights](bands.csv) · [conditional clouds](clouds.csv)

From the repository root with FlowNGS and its figures dependencies installed:

```sh
e=benchmarks/polaron
.venv/bin/python -B "$e/check.py"               # analytic checks and short RK4 pilot
.venv/bin/python -B "$e/ground.py"              # N=8 pilot
out=$(mktemp -d)
.venv/bin/python -B "$e/ground.py" --target "$out" # N=50 in scratch
.venv/bin/python -B "$e/ground.py" --plot "$out"   # render scratch CSVs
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

The 52 sectors sample Figs. 1–4, not a digitization. Holstein shows band narrowing and suppression of the bare weight. For SSH, $g=0.5$ favors zero momentum on this mesh, whereas for $g=1$ the energy falls from $-3.491747$ at zero to $-3.690349$ at $\pi/4$. The latter is slightly **lower** than at the paper's stated $0.88$. This supports a shift, not a determination of the minimizing momentum or critical coupling. SSH at $g=1.5,2$ has only two samples each. No fit to the paper or independent many-body calculation was used.

## Signs, fields and optimization

Use [blocked momentum quadratures](../../NOTATION.md) with $q=2\pi j/N$, $b_d=\sum_q e^{iqd}b_q/\sqrt N$. In Eq. (54), with $T=e^{iQ_b}$ the forward term is $e^{-ik}T[-t_0+g(x_1-x_0)]$ for SSH; add its adjoint. For Holstein omit the bond modulation and add $+g x_0$. With $f=e^{iq}$ and $D=(1-f)/2$ repeated over both blocks, set

$$
M=I+(\Gamma_b-I)D,\qquad y=M^{-1}\Delta_R,\qquad
u=\exp[-ik-(\log\det M+y^TD\Delta_R)/2].
$$

Then $u=e^{-ik}\langle T\rangle$. In Eq. (56) the two SSH insertions combine to $2g\,\mathrm{Re}[u\sum_q i(f_q-1)y_{p,q}]/\sqrt N$. The square root is continued from vacuum, **not** by halving the principal argument of a determinant. On nonzero modes $D^{-1}=I+iB$ with $B$ real diagonal. For $G$ the corresponding principal block of $\Gamma_b$, $G=LL^T$, the determinant equals $\det(G+iB)/\det(I+iB)$. Its continuous phase is the sum of $\arctan$ of the eigenvalues of $L^{-1}BL^{-T}$ minus $\sum_j\arctan B_j$. This uses a real symmetric problem instead of a nonsymmetric eigensolver that can call host LAPACK on a GPU. Only the integer winding corrects the principal phase; derivatives use the smooth local log determinant. The coherent chart has $M=I$ and requires neither a covariance allocation nor a solve. The spatial clouds use orthonormal inverse FFTs on both covariance axes. The general `energy` and `fields` accept nonzero $xp$ blocks and both means; `fields` returns $E,2\partial_{\Delta_R}E,4\partial_{\Gamma_b}E$ with the symmetric matrix derivative. Use `residue` and `cloud` for Eqs. (61), (63)–(65).

Instead of integrating imaginary time, L-BFGS-B minimizes a real-wavefunction chart: in momentum Fock space the Holstein coefficients are real and a quarter turn makes SSH real. Only $x$ means (SSH: $p$ means) vary, with full active covariance $LL^T$ and inverse conjugate covariance, no mixed block. This enforces purity but does not search for symmetry-breaking complex solutions. `n_squeezed` is $(\mathrm{tr}\,\Gamma_b-2N)/4$, excluding coherent phonons. For the four clouds it is 0.130, 0.287, 0.096 and 2.089 respectively.

### Reusing the stationary calculation

`ground.py` scopes x64 to its command line. In other callers, enable x64 before constructing the seed. For example:

```python
import jax
from flowngs import operator, polaron as llp

with jax.enable_x64():
    H = operator.Polaron(k=0.88, g=1.0, ssh=True)
    z = llp.stationary_seed(50)  # vacuum, not an optimized point
    E, grad = llp.stationary_value_and_grad(z, *H)
    d = llp.stationary_diagnostics(z, H)
```

Use `stationary_seed(n, atomic_g=g, omega=omega)` for the displaced Holstein atomic limit. `stationary_energy(z, *H)` is the scalar objective. `stationary_diagnostics` decodes the chart and calls `diagnostics(state, H)`, also usable on a general pure `BosonGaussian`. It returns energy, residue, squeezed occupation, full E28 and purity defects, and separate maxima for the two mean velocities and mixed covariance velocity (`rhs_x`, `rhs_p`, `rhs_xp`). These are in momentum-mode coordinates, not site profiles or derivatives with respect to the fixed sector label $k$. The unrestricted expectation and projected equations compile together, sharing the winding calculation.

### Acceptance and replay

Start from vacuum and also try continuation from the preceding momentum, or the atomic displacement for Holstein at zero. **Check every start before ranking.** Require SciPy success, finite coordinates, gradient and diagnostics, physical $Z$ and squeezed occupation to roundoff, chart versus unrestricted energy error below $10^{-10}$, maximum absolute entry of both E28 right-hand sides below $5\times10^{-5}$ and purity defect $\max|\Gamma_b\sigma\Gamma_b-\sigma|$ below $10^{-10}$. A failed start stops the scan after logging that sector; no retry or partial selection. Retain the lower objective. New `seed_spread` is max minus min of the same chart objectives (zero for a single start); the archived CSV used the unrestricted winning energy in the subtraction, hence tiny signed roundoff. Stationarity does not certify stability or global optimality.

A CPU x64 replay passed all 100 starts across 52 sectors. Maximum full RHS was $3.14\times10^{-6}$ ($2.59\times10^{-6}$ for winners), maximum momentum-mean RHS $2.16\times10^{-6}$ or less, and maximum purity defect below $3.53\times10^{-15}$. The inactive mean and both mixed blocks had zero velocity throughout. The local before/after CSVs agreed to printed precision except for the spread subtraction. Against the archived CSVs the largest absolute differences were $1.01\times10^{-11}$ or less in energy, $5.78\times10^{-8}$ in $Z$, $2.30\times10^{-6}$ in squeezed occupation and $7.37\times10^{-8}$ or less anywhere in the four clouds. See the [method comparison](MINIMIZE.md) for termination, timings, a branch difference and two failed line searches.

## Checks and time limits

`check.py` tests the free vacuum branch $E=-2t_0\cos k$, $Z=1$ (not necessarily the lowest state at large $k$) and both signs of atomic Holstein: $E=-g^2/\omega_0$, $x_0=-2g/\omega_0$, $Z=e^{-(g/\omega_0)^2}$. It also checks a wrapped determinant phase, finite-difference fields and an independent position-wavefunction integral against the full momentum functional, including SSH bond ordering and mixed covariances.

At $N=8,g=1,k=0.88$, the pilot gave $(E,Z)=(-2.543487,0.172441)$ for Holstein and $(-3.702326,0.328674)$ for SSH. The separate vacuum injection example uses E29 and RK4 to $t=0.5$ at the four momenta/model combinations of Figs. 6–7, all at $g=1$. Halving the step from 0.025 changed final site means and position variances by at most $3.4\times10^{-6}$; fine-step endpoint energy and purity errors were below $2\times10^{-7}$. This is a short check only. No phase integration, retarded spectrum (Fig. 5), or long-time maps.