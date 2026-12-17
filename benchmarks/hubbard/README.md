# Repulsive Hubbard: external variational benchmarks

[reference.csv](reference.csv) contains **published measurements, not local runs or exact energies**. Six projected entries were checked against Ao Chen, Runze Chi, Johnnie Gray, Si-Jing Du and Garnet Kin-Lic Chan, [*Extreme competition between stripes and superconductivity in the hole-doped Hubbard model*](https://arxiv.org/pdf/2610.30321v3#page=29), Eq. (1) and SM Table S4, p. 29. Source: [NeuralHubbard tableS4.csv](https://github.com/ChenAo-Phys/NeuralHubbard/blob/f9f5918aa3d8dc020b1c73bb06a6fd82951e9cef/data/supplement/tableS4_energy_benchmarks/tableS4.csv) at `f9f5918aa3d8dc020b1c73bb06a6fd82951e9cef`, keyed by `weights` = our `state`, columns `E_projected` and `var_projected`. No literature rows, daggered training averages or extrapolations. In particular, the 16×4 result is −0.766455(14), **not** the separate zero-variance estimate −0.76722(6).

## Match the problem first

Use an untwisted torus in **both** directions, including 16×4. With $N=L_xL_y$, $t=1$, $U=8$, and $t'=0$ or $-0.2$,

$$H=-\sum_{ij,\sigma} (t A^{\mathrm NN}_{ij}+t'A^{\mathrm diag}_{ij})c^\dagger_{i\sigma}c_{j\sigma}+U\sum_i n_{i\uparrow}n_{i\downarrow}.$$

Both adjacency matrices are symmetric, four neighbors per site each; include both diagonals. Do not add another Hermitian conjugate. The diagonal-bond matrix element is **+0.2** when $t'=-0.2$. No chemical potential or shifted interaction. Fix $N_\uparrow=N_\downarrow=7N/16$ (1/8 holes). [Source setup](https://github.com/ChenAo-Phys/NeuralHubbard/blob/f9f5918aa3d8dc020b1c73bb06a6fd82951e9cef/code/states.py#L208-L248) and [conventions](https://github.com/ChenAo-Phys/NeuralHubbard/blob/f9f5918aa3d8dc020b1c73bb06a6fd82951e9cef/README.md#conventions): site $xL_y+y$, occupations ±1 (occupied +1), up then down. For local occupations use $(s+1)/2$ and swap spin blocks; track fermion permutation parity for amplitudes. Selected states have translation symmetry and projection onto both mirrors and spin inversion (+1). Projected optimization continued after the unprojected stage.

## Checks and statistical meaning

Energy is $E/N$ in $t$; variance is $(\langle H^2\rangle-E^2)/N$ in $t^2$, **not** the variance of the mean. Parentheses give one standard error in the last digits, split into absolute SE columns. [Data conventions](https://github.com/ChenAo-Phys/NeuralHubbard/blob/f9f5918aa3d8dc020b1c73bb06a6fd82951e9cef/data/README.md#conventions): 8192 chains per sweep; maximum block-jackknife SE over blocks of 1, 2, 4, 8 consecutive sweeps leaving at least eight blocks. These errors do not cover variational bias.

Arithmetic checks from printed measurements: 16×4 gives $E=-49.05312$ and $\mathrm{Var}(H)=0.3552$. At 16×16, NN-fPEPS minus BCS backflow is +0.00027 per site at $t'=0$; NN-fPEPS minus Pfaffian is +0.00066 at $t'=-0.2$. The latter gap is 0.66 milli-$t$ per site, not a phase diagnosis.

For an independent sweep check, follow [data_projected](https://github.com/ChenAo-Phys/NeuralHubbard/blob/f9f5918aa3d8dc020b1c73bb06a6fd82951e9cef/data/supplement/tableS4_energy_benchmarks/README.md) to e.g. [16×4 series](https://github.com/ChenAo-Phys/NeuralHubbard/blob/f9f5918aa3d8dc020b1c73bb06a6fd82951e9cef/data/supplement/tableS4_energy_benchmarks/energy_series/tp0_16x4_nnfpeps.npz). Average total-energy sweep means `E_mean` and second moments `E_sqr` to obtain $m,q$; compute $m/N,(q-m^2)/N$ and recompute both after deleting each block as in [assemble.py](https://github.com/ChenAo-Phys/NeuralHubbard/blob/f9f5918aa3d8dc020b1c73bb06a6fd82951e9cef/code/measure/assemble.py#L52-L100). [Independent replay](sweeps.py) matched **all 24 printed values** (six states × two observables × central value and standard error) after rounding to the precision of the table. These are measurements from the released sweep summaries, not newly generated chains or a rerun of their neural networks. For example, 64 sweeps for the 16×4 projected NN-fPEPS give $E/N=-0.766454674$ and $\mathrm{Var}(H)/N=0.005548062$, with respective errors 0.00001427 and 0.00009134. No model weights are required.

~~~sh
# Run from the gaussianx root. Fetch only six small numerical summaries into scratch.
rev=f9f5918aa3d8dc020b1c73bb06a6fd82951e9cef
url="https://raw.githubusercontent.com/ChenAo-Phys/NeuralHubbard/$rev/data/supplement/tableS4_energy_benchmarks/energy_series"
d=$(mktemp -d)
tail -n +2 benchmarks/hubbard/reference.csv | cut -d, -f1 | while read -r state; do
  curl -fsSL "$url/$state.npz" -o "$d/$state.npz" || exit 1
done
python -B benchmarks/hubbard/sweeps.py "$d"
~~~

## Local fixed-particle baseline

[Script](slater.py) · [nine runs](slater.csv) · [orbital-flow comparisons](../../test/variational/test_slater.py)

~~~sh
python -B benchmarks/hubbard/slater.py          # 16 × 4, three seeds
python -B benchmarks/hubbard/slater.py --large  # include both 16 × 16 cases
~~~

The local trial state is a product of two Slater determinants, not a projected neural state. We use `operator.Hubbard.square` and `vqs.SpinSlater`. A staggered one-body potential and weak seeded disorder choose the **initial orbitals only**. We evolve the unshifted Hamiltonian for 800 steps of 0.08 with `driver.ImaginaryTime`, at fixed rank 28 or 112 per spin. This is a fixed budget, not a claim of stationarity or phase identification. Numbers after ± are sample standard deviations across three initializations, not Monte Carlo errors.

| Periodic shape | $t'$ | Mean $E/N$ ± SD | Mean $\mathrm{Var}(H)/N$ | Maximum final speed per $\sqrt N$ |
|---|---:|---:|---:|---:|
| 16 × 4 | 0 | −0.594599 ± 0.000902 | 0.40798 | $9.4\times10^{-7}$ |
| 16 × 16 | 0 | −0.595145 ± 0.001060 | 0.39910 | $9.8\times10^{-8}$ |
| 16 × 16 | −0.2 | −0.590067 ± 0.002023 | 0.35944 | $6.8\times10^{-3}$ |

For 16×4 the mean Slater energy lies **0.171856 per site above** the projected NN-fPEPS measurement. This difference is between variational families with different symmetry restrictions, not a discrepancy in the NeuralHubbard calculation. The negative-$t'$ case visibly needs further relaxation. Repeating it for 1600 steps (pass `--large --steps 1600`) lowers $E/N$ to −0.590620, −0.593613 and −0.590050 for seeds 42–44 respectively, with all three residual speeds below $2\times10^{-9}$. Distinct stationary energies remain. For 16×4 seed 42, halving the step at the same final time changed the total variance per site by less than $10^{-14}$.

### Why orbitals rather than a doubled covariance?

With occupied columns $X_\sigma$ and $P_\sigma=X_\sigma X_\sigma^\dagger$, each spin sees $h_\sigma=t+\mathrm{diag}(U_i n_{i\bar\sigma})$. Its projected descent is $\dot X_\sigma=-(I-P_\sigma)h_\sigma X_\sigma$. A reduced QR retraction after each complete RK4 step preserves the number of columns. The state stores $N(N_\downarrow+N_\uparrow)$ entries rather than $16N^2$. The kinetic energy and descent use the occupied columns, not a full Nambu matrix. The energy is checked independently by summing periodic bonds directly on reshaped orbitals.

For a collinear determinant, normal ordering produces orthogonal single and double excitations. With $D_{ij,\sigma}=\delta_{ij}n_{i\sigma}-|(P_\sigma)_{ij}|^2$,

$$
\mathrm{Var}(H)=\sum_\sigma\|\dot X_\sigma\|_F^2+\sum_{ij}U_i U_j D_{ij,\downarrow}D_{ij,\uparrow}.
$$

Both terms have units of energy squared. The residual double excitations need not vanish at a stationary point. The zero-interaction bonding dimer has zero variance, whereas its spin-balanced product at nonzero interaction has variance $U^2/4$. The dense Nambu comparison checks complex hopping and unequal spin populations. No Hilbert-space enumeration is needed.

### Stationarity versus physical variance

`H.variance_components(state)` returns `singles`, `doubles` and their sum `total`. Imaginary-time descent obeys $dE/d\tau=-2\,\mathrm{singles}$, **not** $-2\,\mathrm{total}$. For the 16×4 seed-42 solution the singles weight per site is $3.1\times10^{-30}$, but the doubles contribute 0.40204. The spin-separated determinant is stationary, not an eigenstate. The diagnostic computes the projected derivative once and reduces it on device; the benchmark retrieves only the two scalars for the variance and speed.

## Independent determinant expectation

[Cross-check](crosscheck.py) the 16×4, seed 42, 800-step row. Only the two occupied frames and a scalar reference are passed between the processes. Run `verify` in the pinned [NetKet development environment](https://github.com/netket/netket/tree/d9ade7da1a38e628ecd6ad3f8f0d40683030cf3e) with JAX x64. No NetKet import is needed for `export`. Do not put the scratch file under version control.

~~~sh
snapshot=$(mktemp -d)/frames.npz
python -B benchmarks/hubbard/crosscheck.py export "$snapshot"
python -B benchmarks/hubbard/crosscheck.py verify "$snapshot"
~~~

NetKet's unrestricted `DeterminantVariationalState` evaluates an independently constructed, normal-ordered `FermionOperator2nd` with 576 terms. It gives $E/N=-0.59502036106221$, within $10^{-13}$ in **total** energy of the periodic bond sum. This is a same-state, same-Hamiltonian check, not a Monte Carlo comparison. Neither calculation uses a many-body basis.

The deterministic NetKet statistics field `variance=0` is a placeholder for a non-sampled expectation, not the physical variance used here. On the [pinned experimental determinant implementation](https://github.com/netket/netket/blob/d9ade7da1a38e628ecd6ad3f8f0d40683030cf3e/netket/_src/vqs/fermion_mf/expectation.py#L188-L200), do not obtain the variance by squaring the generic fermion operator. With annihilation indices in written order a normal-ordered $k$-body determinant carries sign $(-1)^{k(k-1)/2}$; the pinned code negates all $k\ge2$. For four fully occupied modes we measured $\langle n_0n_1n_2n_3\rangle=-1$ instead of $+1$. The energy check above uses only one- and two-body terms, for which the signs agree.
