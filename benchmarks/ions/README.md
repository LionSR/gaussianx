# Open ion chain: free modes and frozen-state checks

[Knörzer et al., arXiv:2108.13730v2](https://arxiv.org/abs/2108.13730v2) · [JAX module](../../src/flowngs/models/ions.py) · [calculated panels](free.pdf)

From the repository root with FlowNGS and its figures extra installed:

~~~sh
MPLBACKEND=Agg .venv/bin/python -B benchmarks/ions/reproduce.py
~~~

## What matches the figures?

We use 48 sites, open ends, $β=10^ξ$, $ω_z=1$ and $2m=1$. The last choice reports g in oscillator length units, consistent with the color scales, not a measured mass. For the graph Laplacian L with weights $1/r^3$, S13 gives $K=I+2βL$. Its center of mass has frequency one throughout. The opposite longitudinal sign in S4 gives a negative squared frequency at ξ = 3 (about −8400). The largest absolute eigen-equation residual was 4.55e−12.

| ξ | maximum Ω, S13 | maximum absolute g, S7 | largest eigenvalue of I + βL |
|---:|---:|---:|---:|
| −3 | 1.00419 | 0.22018 | 1.0042 |
| 0 | 3.06629 | 0.20619 | 5.2006 |
| 3 | 91.66872 | 0.14434 | 4201.6 |

- **Fig. 1(b)**: the published log axis appears to end near 4000 for the soft branch and around 5 for the middle branch. The diagnostic middle panel uses the eigenvalues in the last column, **not frequencies**. This suggests a different plotting convention; neither S13 frequencies nor using natural logs (maximum Ω about 13 at β = exp(3)) explains the soft endpoint. Decimal logs are a working calibration, not proof of the original implementation.
- **Fig. 1(c), S2**: bottom panels use $g_{in}=M_{in}/\sqrt{2mΩ_n}$, with the first site positive for each eigenvector. The arbitrary mode signs can reverse entire columns. The soft matrix is dominated by the uniform mode, $1/\sqrt{48}$. We test $2m g\operatorname{diag}(Ω)g^T=I$ and the uniform-force shift S9–11 including its scalar and field.
- **S1**: positive ratios from one-based site 24 to its right. Solid colored lines use S4 transverse I + βL, dashed colors show I + 2βL for comparison. S8 with unit prefactor gives **negative** off-diagonal entries for the printed transverse sign. At transverse β = 0.1, 0.01, 0.001, J(2)/J(1) = 0.21109, 0.13523, 0.12604, approaching 1/8. The upper published curve looks closer to the doubled-coefficient result (about 0.27 at distance two). These are graphical checks, not fits to raw data. The normalized shape does not establish an absolute sign or prefactor.

## Interacting conventions and limits

Use the main Eq. 1 **ordered** Pauli sum: pass positive hopping $4J_{dd}$ times the dipolar matrix, not the signed S8 inverse. Setting $J=J_{dd}=ω_z=1$ gives $t_0=4$; in S15 hopping units $ω_z/t_0=1/4$. Keep all inputs in one system of units. With $x=\sqrt{2m}r$, $\bar F_z=F_z/\sqrt{2m}$ the signed coupling is $-2\bar F_z$. The energy includes zero point and $B\sum n_i$; subtract half the frequency sum for Eq. 1 at B = 0 or subtract NB/2 for S12. A frozen four-site completion of the square gives −0.7439494523225871 after vacuum subtraction.

## Jordan–Wigner strings in paired states

[strings.py](../../src/flowngs/gaussian/strings.py) · [pfaffian.py](../../src/flowngs/gaussian/pfaffian.py) · [tests](../../test/operator/test_strings.py) · [profile](profile.csv)

With S14, $\sigma_i^+\sigma_j^-=c_i^\dagger P_{ij}c_j$ for either order of $i\ne j$ and $\sigma_i^-\sigma_j^-=P_{ij}c_jc_i$ for $i<j$, where $P_{ij}$ is the parity of the sites strictly between. The second identity is S39 with its factor $\operatorname{sgn}(m-n)$. Each interior factor is $1-2n_l=(c_l^\dagger+c_l)(c_l^\dagger-c_l)$, so a string of length $d$ is one ordered product of $2d$ linear forms and its Gaussian average is **one Pfaffian** of the $2d\times2d$ table of ordered contractions. Nothing is divided by $\langle P_{ij}\rangle$, unlike S29–S33.

The Pfaffian is a pivoted Parlett–Reid elimination to tridiagonal form. Its derivative is the Pfaffian adjugate assembled from products of the tridiagonal entries, so it stays exact where the Pfaffian itself vanishes. This matters at the atomic limit: in a Fock state every transfer $\langle\sigma_i^+\sigma_j^-\rangle$ is zero and every bordered matrix has two zero rows, yet the slope decides whether hopping develops. The earlier bordered determinant used `jax.numpy.linalg.det`, whose derivative is the determinant times an inverse.

| Check | Reference | Largest deviation |
|---|---|---:|
| $\langle\sigma^+_i\sigma^-_j\rangle$, $\langle\sigma^-_i\sigma^-_j\rangle$, $\langle P_{ij}\rangle$, all pairs of six sites, complex paired pure and thermal states | Traces of $64\times64$ tensor products of Pauli matrices | $1.2\times10^{-16}$ |
| One interior site at $\langle P\rangle=0$ with a finite anomalous transfer: value and slope | The three contractions of $\langle c_i^\dagger c_l^\dagger c_lc_j\rangle$ written out | relative $10^{-12}$ |
| Slopes of all three tables in a Fock state, where all transfers vanish | $i\langle[Q,O]\rangle$ with spin matrices | $10^{-13}$ |
| Number-conserving mixed state, seven sites | Bordered determinant with rows $[i,I]$, columns $[j,I]$ | $10^{-14}$ |
| Pfaffian value, sign and phase, real and complex, order 30 | Fermix 0.2.0; Laplace expansion at order 8 | relative $10^{-11}$ |
| Pfaffian gradient at rank $n-2$ and $n-4$, and at a zero pivot | Signed Pfaffian minors; the [sparse case in which Fermix returns 0](../pfaffian/README.md#exact-zero-known-failure) | $10^{-12}$ |

The tolerances are those asserted in the tests. First derivatives only: second derivatives differentiate the elimination and are not certified at a zero pivot.

**Cost.** All intervals of one length are one batch of $N-d$ Pfaffians of order $2d$: total work $\sum_d (N-d)(2d)^3\approx0.4N^5$. `python -B -m benchmarks.ions.profile` times the dipolar sum $\sum_{i\ne j}|i-j|^{-3}\langle\sigma_i^+\sigma_j^-\rangle$ of a random pure paired state and its gradient (Apple M5, shared CPU, x64, best of three after compilation):

| $N$ | Value (s) | Value and gradient (s) | Compilation of the gradient (s) | Largest batch (MiB) | Peak resident memory (GiB) |
|---:|---:|---:|---:|---:|---:|
| 16 | 0.003 | 0.010 | 8 | 0.04 | 0.9 |
| 24 | 0.016 | 0.018 | 10 | 0.13 | 1.0 |
| 32 | 0.058 | 0.093 | 15 | 0.30 | 1.2 |
| 48 | 0.42 | 0.51 | 18 | 1.0 | 1.7 |
| 64 | 2.2 | 3.0 | 26 | 2.4 | 2.2 |

The largest batch is at $d\approx2N/3$ and holds $16(N-d)(2d)^2$ bytes; it is negligible. Resident memory is dominated by the $N-1$ compiled loops, one per distance, and is cumulative over the sizes run in one process. From 48 to 64 sites the time grows by 5.3 to 5.8, more than $(4/3)^5=4.2$: the larger matrices leave the cache. Extrapolating with $N^5$ from 64 sites gives at least 25 s per gradient at 96 sites and 8 hours at 400; a scan to 400 sites needs a nested update of the interior instead of independent Pfaffians, which is not implemented.

The module supplies frozen observables, **not optimized phases**. Main Eq. 7 is $2Π^T/\sqrt{2m}$ from S41. S43 requires subtracting half per mode for zero vacuum fluctuations. Adjacent pairs cancel JW strings, so main Eq. 6 uses a dressed two-by-two minor, not anomalous S38. S44 returns the real part; S46 needs a supplied wall center.

Remaining: paired NGS strings S32–40 (including S39 orientation), constrained ground-state and thermal flows, size convergence up to 400 sites, Fig. 2 boundaries and S3 energies. At quarter filling compare S4 NGS to **independent** main Fig. 3 DMRG at (Fz, ξ) = (1.6, 2.1), (0.6, −2.1), (1.2, −2.1), (1.5, −2.1). DMRG needs displaced S9–11, phonon cutoff, bond and sweep convergence, seeded and unseeded runs. S5 structure peaks, S45 staggered phonons and S6 wall widths need converged states.
