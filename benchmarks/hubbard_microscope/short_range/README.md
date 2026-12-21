# Two spin correlations on twelve sites

[Chalopin et al., Fig. 2 and Supplement Section 7](https://arxiv.org/abs/2412.17801v2)
use radial spin correlations to infer temperature. We compare four calculations
at the temperatures and densities of **all 119 profiles** in the [Edmond
release](https://doi.org/10.17617/3.QRVUYR). The axial and diagonal neighbours
contribute to this thermometry. Their agreement tests consistency with the
calibration. The doping bins overlap.

Take the square Hubbard model with nearest-neighbour hopping $t=1$, $U=6.5$
and periods $(2,-2),(3,3)$. Set $\hbar=k_B=1$. At zero field spin inversion
makes the one-point means vanish. Average $4\langle S_i^z S_{i+d}^z\rangle$
over sites and directions. The two diagonal directions are inequivalent on
this torus and have equal weight in $C_{11}$.

## Reproduce the comparison

Install the [benchmark dependencies](../../../pyproject.toml) from the
repository root. QuSpin is needed only to recompute the ED sectors.

```sh
uv venv --python 3.14
source .venv/bin/activate
uv pip install -e '.[benchmarks,quspin]' 'jax==0.12.1' 'jaxlib==0.12.1'
cd benchmarks/hubbard_microscope/short_range
python compare.py
```

[`canonical.csv.gz`](canonical.csv.gz) contains only the log mass and the two
normalized spin products for each method, temperature and $N=0,\ldots,24$.
For each method and profile, [`compare.py`](compare.py) solves for $\mu$ with
`gaussianx.observable.thermal.match_charge`. The weights
$p_N\propto Z_N \exp(\mu N/T)$ satisfy $\sum_N Np_N=12(1+\delta)$.
Both $C_{10}$ and $C_{11}$ use this same mixture. The largest density residual
per site in the stored comparison was below $2.4\times10^{-13}$.

The script checks [predictions](predictions.csv) and [scores](summary.csv).
Pass `--output results` to write new copies. The keys `id` and `row` refer
to the [signed measurements](../square/measurements.csv), with `d2` equal
to 1 or 2. Every method uses the same 238 values. The mean absolute error
against experiment is 0.01658 for spin projection with exchange and 0.01806
for exact diagonalization (ED). The counts inside the reported intervals
($|\mathrm{prediction}-\mathrm{value}|\leq\mathrm{err\_ssFlip}$) are 40 and 58.
A finite-volume bias and a variational error can partly cancel.

## Canonical traces

For an occupation $x$ put $v_x=e^{-H/(2T)}|x\rangle$ and
$Z_N=\sum_{|x|=N}\|v_x\|^2$. The following approximations replace $v_x$
in both $Z_N$ and the observable numerator. They sum all occupations by
symmetry. [Cruz, Cirac and Wild](https://arxiv.org/abs/2611.19313v1) tested
Eqs. (13) and (14) on the spinless $t$–$V$ model and proposed applying
them to the Fermi–Hubbard model.

| Column | Construction |
|---|---|
| `tdvp` | Eq. (13). Evolve one Slater determinant to $\tau=1/(2T)$ by the time-dependent variational principle and integrate the log squared norm. The [mesh](mesh.csv) retains all 228 intermediate temperature nodes of the original sweep. Each step is at most $1/32$. |
| `real20` | Eq. (14). Compress $H$ to the span of $x$ and 20 real-time snapshots spaced by $0.05$, then apply the exponential in that space. |
| `exchange` | An extension of Eq. (14). Keep $x$ and ten imaginary-time snapshots spaced by $0.1$. For each neighbouring pair of opposite single spins add the determinant obtained by swapping them and evolving to $\tau=0.5$. Resolve total spin $S$ before filtering. For the least polarized spin sector use the projected seed $P_S x$ with multiplicity $2S+1$ and the spin scalar $4\mathbf S_i\cdot\mathbf S_j/3$. |
| `ed` | Full Gibbs trace using GaussianX and QuSpin. Resolve translation momentum and, for equal populations, spin inversion. Include all $2^{24}$ states with their multiplicities. |

The two subspace calculations use four Runge–Kutta steps per snapshot interval.
GaussianX preserves the seed and cuts the remaining Gram spectrum at relative
tolerance $10^{-10}$, with the same absolute floor for spin projection.
ED and the projected methods use particle–hole
reflection for $N>12$. This leaves the spin products unchanged and shifts
the total energy from sector $N$ to sector $24-N$ by $U(12-N)$.

## Check the solvers

`python sectors.py` repeats the two-particle sector at all 119 temperatures.
The largest absolute difference from the saved log masses and correlations
in this check was below $2.3\times10^{-9}$. [The script](sectors.py)
uses GaussianX matrix elements of the two longitudinal products and diagonalizes
QuSpin blocks directly. The original sums contracted several observables together
and used inversion and complex conjugation to choose real coordinates for ED.
The present check uses double precision and JAX 0.12.1 with fermix 0.2.0.

A full recalculation requires scheduled jobs. Run `python sectors.py --full
--method METHOD --shard I K` for every column above and $0\le I<K$ with a
shared `--root`. The largest ED block has dimension 60,984. Use a high-memory
node with 64-bit-index LAPACK for the dense complex eigensystem.
Once all jobs finish, run `python sectors.py --full --output rebuilt.csv.gz`
using the same root, then `python compare.py --canonical rebuilt.csv.gz
--output results`. An unsharded invocation computes any missing sectors.
