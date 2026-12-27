# Repulsive Hubbard: external variational benchmarks

- **Target:** Six published projected variational benchmarks for the $1/8$-hole-doped repulsive Hubbard model ($U/t = 8$, $t' \in \lbrace0, -0.2\rbrace$) from Chen et al. ([arXiv:2610.30321v3](https://arxiv.org/pdf/2610.30321v3#page=29), Table S4), alongside a local fixed-particle `SpinSlater` baseline and an independent NetKet determinant cross-check.
- **Key result:** Replay reproduces all 24 published table entries to printed precision, and the 16×4 Slater determinant agrees with NetKet to $10^{-13}$ in total energy.
- **Run the local baseline** from the repository root:

```sh
python -B benchmarks/hubbard/slater.py          # 16 × 4, three seeds
python -B benchmarks/hubbard/slater.py --large  # include both 16 × 16 cases
```

## Published reference data

[reference.csv](reference.csv) records six published projected measurements from [NeuralHubbard tableS4.csv](https://github.com/ChenAo-Phys/NeuralHubbard/blob/f9f5918aa3d8dc020b1c73bb06a6fd82951e9cef/data/supplement/tableS4_energy_benchmarks/tableS4.csv) at commit `f9f5918aa3d8dc020b1c73bb06a6fd82951e9cef`, keyed by `weights` (stored as `state`) with columns `E_projected` and `var_projected`. Literature rows, daggered training averages, and extrapolations are excluded; in particular, the 16×4 entry is the direct projected measurement `−0.766455(14)`, distinct from the separate zero-variance extrapolation `−0.76722(6)`.

### Hamiltonian and symmetry conventions

The model is defined on an untwisted torus in both directions (including 16×4) with $N = L_x L_y$, $t = 1$, $U = 8$, $t' \in \lbrace0, -0.2\rbrace$, zero chemical potential, and unshifted interaction:

$$H = -\sum_{ij,\sigma} (t A^{\mathrm{NN}}_{ij} + t' A^{\mathrm{diag}}_{ij}) c^\dagger_{i\sigma} c_{j\sigma} + U\sum_i n_{i\uparrow} n_{i\downarrow}.$$

- **Adjacency and sign:** Both $A^{\mathrm{NN}}$ and $A^{\mathrm{diag}}$ are symmetric with four neighbors per site (including both diagonals), so the sum is already Hermitian and takes no extra Hermitian conjugate. When $t' = -0.2$, the diagonal-bond matrix element is $+0.2$.
- **Sector and indexing:** Particle counts are fixed at $N_\uparrow = N_\downarrow = 7N/16$ ($1/8$ hole doping). Following the [source setup](https://github.com/ChenAo-Phys/NeuralHubbard/blob/f9f5918aa3d8dc020b1c73bb06a6fd82951e9cef/code/states.py#L208-L248) and [conventions](https://github.com/ChenAo-Phys/NeuralHubbard/blob/f9f5918aa3d8dc020b1c73bb06a6fd82951e9cef/README.md#conventions), sites are indexed as $x L_y + y$ with occupations $\pm 1$ ($+1$ occupied) ordered spin-up then spin-down; map to local occupations via $(s + 1)/2$, swap spin blocks as needed, and track fermion permutation parity for amplitudes.
- **Symmetries:** The six selected states enforce translation symmetry and $+1$ projection under both reflections and spin inversion, with projected optimization following the unprojected stage.

### Statistical conventions and independent sweep replay

Energy is reported as $E/N$ in units of $t$, and variance is the extensive energy variance per site $(\langle H^2\rangle - E^2)/N$ in units of $t^2$. Parentheses denote one standard error in the last digits, expanded into absolute SE columns in `reference.csv`. Per [data conventions](https://github.com/ChenAo-Phys/NeuralHubbard/blob/f9f5918aa3d8dc020b1c73bb06a6fd82951e9cef/data/README.md#conventions), each sweep runs 8192 chains, and the reported error is the maximum block-jackknife SE over block sizes of 1, 2, 4, and 8 consecutive sweeps leaving at least eight blocks; these statistical errors exclude variational bias.

- **Arithmetic checks from printed values:** The 16×4 state has total energy $E = -49.05312$ and $\mathrm{Var}(H) = 0.3552$. At 16×16, NN-fPEPS lies $+0.00027$ per site above BCS backflow at $t' = 0$ and $+0.00066$ per site ($0.66\times10^{-3}t$) above Pfaffian at $t' = -0.2$; these small energy differences leave phase assignment open.
- **Sweep-summary replay:** Following [data_projected](https://github.com/ChenAo-Phys/NeuralHubbard/blob/f9f5918aa3d8dc020b1c73bb06a6fd82951e9cef/data/supplement/tableS4_energy_benchmarks/README.md) (e.g., the [16×4 series](https://github.com/ChenAo-Phys/NeuralHubbard/blob/f9f5918aa3d8dc020b1c73bb06a6fd82951e9cef/data/supplement/tableS4_energy_benchmarks/energy_series/tp0_16x4_nnfpeps.npz)), [sweeps.py](sweeps.py) averages `E_mean` and `E_sqr` into $m, q$, computes $m/N$ and $(q - m^2)/N$, and applies leave-one-block-out jackknife per [assemble.py](https://github.com/ChenAo-Phys/NeuralHubbard/blob/f9f5918aa3d8dc020b1c73bb06a6fd82951e9cef/code/measure/assemble.py#L52-L100).
- **Replay accuracy:** Reading only the released `.npz` summaries (requiring zero model weights or new Markov chains) matches all 24 printed values (six states × two observables × value and SE) at table precision. For the 16×4 projected NN-fPEPS over 64 sweeps, replay gives $E/N = -0.766454674 \pm 0.00001427$ and $\mathrm{Var}(H)/N = 0.005548062 \pm 0.00009134$.

```sh
# Run from the gaussianx root. Fetch only six small numerical summaries into scratch.
rev=f9f5918aa3d8dc020b1c73bb06a6fd82951e9cef
url="https://raw.githubusercontent.com/ChenAo-Phys/NeuralHubbard/$rev/data/supplement/tableS4_energy_benchmarks/energy_series"
d=$(mktemp -d)
tail -n +2 benchmarks/hubbard/reference.csv | cut -d, -f1 | while read -r state; do
  curl -fsSL "$url/$state.npz" -o "$d/$state.npz" || exit 1
done
python -B benchmarks/hubbard/sweeps.py "$d"
```

## Local fixed-particle baseline

[slater.py](slater.py) · [nine runs](slater.csv) · [orbital-flow comparisons](../../test/variational/test_slater.py)

The local baseline uses an unprojected product of two Slater determinants (`operator.Hubbard.square` and `vqs.SpinSlater`) at fixed rank 28 or 112 per spin. A staggered one-body potential and weak seeded disorder select the initial orbitals only; `driver.ImaginaryTime` then evolves the unshifted Hamiltonian for a fixed budget of 800 steps with step size `0.08`. Uncertainties after `±` are sample standard deviations across three initial seeds.

| Periodic shape | $t'$ | Mean $E/N$ ± SD | Mean $\mathrm{Var}(H)/N$ | Maximum final speed per $\sqrt N$ |
|---|---:|---:|---:|---:|
| 16 × 4 | 0 | −0.594599 ± 0.000902 | 0.40798 | $9.4\times 10^{-7}$ |
| 16 × 16 | 0 | −0.595145 ± 0.001060 | 0.39910 | $9.8\times 10^{-8}$ |
| 16 × 16 | −0.2 | −0.590067 ± 0.002023 | 0.35944 | $6.8\times 10^{-3}$ |

- **Gap to projected neural states:** At 16×4, the mean Slater energy lies 0.171856 per site above the projected NN-fPEPS benchmark, reflecting the correlation energy captured by the symmetry-projected neural ansatz beyond a single determinant.
- **Additional relaxation at $t' = -0.2$:** Extending the 16×16, $t' = -0.2$ runs to 1600 steps (`--large --steps 1600`) lowers $E/N$ to `−0.590620`, `−0.593613`, and `−0.590050` for seeds 42–44, reducing all three residual speeds below $2\times 10^{-9}$ while retaining distinct stationary energies.
- **Step-size check:** For 16×4 seed 42, halving the step size at fixed final time changes total variance per site by less than $10^{-14}$.

### Occupied-orbital representation

With occupied columns $X_\sigma$ and projector $P_\sigma = X_\sigma X_\sigma^\dagger$, each spin sees $h_\sigma = t + \mathrm{diag}(U_i n_{i\bar\sigma})$ and evolves by $\dot X_\sigma = -(I - P_\sigma) h_\sigma X_\sigma$ with a reduced QR retraction after each complete RK4 step.

Storing $X_\sigma$ uses $N(N_\downarrow + N_\uparrow)$ entries (compared with $16N^2$ for a doubled Nambu covariance) and evaluates kinetic energy and descent directly on occupied columns; energies are checked independently by summing periodic bonds on reshaped orbitals.

For a collinear determinant, normal ordering splits $H|\Psi\rangle$ into orthogonal single and double excitations. Defining $D_{ij,\sigma} = \delta_{ij} n_{i\sigma} - |(P_\sigma)_{ij}|^2$, the exact energy variance (in units of energy squared) is

$$
\mathrm{Var}(H) = \sum_\sigma \Vert\dot X_\sigma\Vert_F^2 + \sum_{ij} U_i U_j D_{ij,\downarrow} D_{ij,\uparrow}.
$$

At a stationary determinant, the single-excitation term vanishes while the double-excitation term stays finite. As analytic checks, the noninteracting bonding dimer has zero variance, whereas its spin-balanced product at nonzero $U$ has variance $U^2/4$. The dense Nambu test verifies complex hopping and unequal spin populations directly without Hilbert-space enumeration.

### Stationarity and physical variance

`H.variance_components(state)` returns `singles`, `doubles`, and their sum `total`, computing the projected derivative once on device and returning the two scalar reductions. Imaginary-time descent obeys $dE/d\tau = -2\thinspace\mathrm{singles}$. At the 16×4 seed-42 stationary point, the singles weight per site drops to $3.1\times 10^{-30}$, while doubles remain at `0.40204`, confirming a stationary determinant with nonzero residual variance.

## Independent determinant expectation

[crosscheck.py](crosscheck.py) verifies the 16×4, seed 42, 800-step determinant against an external implementation by passing only the two occupied frames and a scalar reference between processes. The `export` step uses only `gaussianx`; run `verify` in the pinned [NetKet development environment](https://github.com/netket/netket/tree/d9ade7da1a38e628ecd6ad3f8f0d40683030cf3e) with JAX x64, and keep the scratch file untracked:

```sh
snapshot=$(mktemp -d)/frames.npz
python -B benchmarks/hubbard/crosscheck.py export "$snapshot"
python -B benchmarks/hubbard/crosscheck.py verify "$snapshot"
```

NetKet's unrestricted `DeterminantVariationalState` deterministically evaluates an independently built, normal-ordered `FermionOperator2nd` with 576 terms, returning $E/N = -0.59502036106221$—within $10^{-13}$ in total energy of the periodic bond sum, with zero many-body basis construction.

- **NetKet `variance=0` field:** In deterministic evaluation, NetKet's `variance=0` is a placeholder for an unsampled statistic.
- **Pinned four-body sign bug:** On the [pinned experimental determinant implementation](https://github.com/netket/netket/blob/d9ade7da1a38e628ecd6ad3f8f0d40683030cf3e/netket/_src/vqs/fermion_mf/expectation.py#L188-L200), avoid squaring `FermionOperator2nd` for variance: a normal-ordered $k$-body determinant carries sign $(-1)^{k(k-1)/2}$ (annihilation indices in written order), whereas the pinned code negates all $k \ge 2$ (returning $\langle n_0 n_1 n_2 n_3\rangle = -1$ on four occupied modes where the exact value is $+1$). One- and two-body energy signs agree.
