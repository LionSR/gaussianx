# Open ion chain: free modes, paired strings, and ground states

- **Target:** [Knörzer et al., arXiv:2108.13730v2](https://arxiv.org/abs/2108.13730v2) for an open 1D trapped-ion chain ([src/gaussianx/models/ions.py](../../src/gaussianx/models/ions.py)), covering free phonon modes, Jordan–Wigner strings via real Pfaffians, and Lang–Firsov Gaussian ground states up to $N = 96$.
- **Key result:** Real-Pfaffian strings match exact Pauli traces to $1.2\times 10^{-16}$ (11–25× faster than complex Pfaffians), reproduce S3(a) phase-separated energies within 1 pixel ($\le 0.001$) and 3 of 4 Fig. 3 DMRG phonon counts, and place Slater phase-separation crossings at $F_z \approx 4.62$ ($N = 48$) and $2.68$ ($N = 96$).
- **Reproduce free-mode panels** from the repository root (`gaussianx` with `benchmarks` extra):

```sh
MPLBACKEND=Agg .venv/bin/python -B benchmarks/ions/reproduce.py
```

[JAX module](../../src/gaussianx/models/ions.py) · [free-mode panels](free.pdf) · [ground-state panels](ground.pdf)

## Free-mode figures (Fig. 1 and S1–S2)

Calculations use 48 open-chain sites, $\beta = 10^\xi$, $\omega_z = 1$, and $2m = 1$ (expressing $g$ in oscillator length units consistent with the published color scales). For the graph Laplacian $L$ with weights $1/r^3$, S13 gives $K = I + 2\beta L$ with center-of-mass frequency $1$ throughout; the opposite longitudinal sign in S4 yields a negative squared frequency near $-8400$ at $\xi = 3$. The largest absolute eigen-equation residual is $4.55\times 10^{-12}$.

| $\xi$ | maximum $\Omega$, S13 | maximum absolute $g$, S7 | largest eigenvalue of $I + \beta L$ |
|---:|---:|---:|---:|
| −3 | 1.00419 | 0.22018 | 1.0042 |
| 0 | 3.06629 | 0.20619 | 5.2006 |
| 3 | 91.66872 | 0.14434 | 4201.6 |

- **Fig. 1(b):** The published logarithmic axis ends near 4000 for the soft branch and near 5 for the middle branch, matching the eigenvalues of $I + \beta L$ (squared frequencies) in the last column. Neither S13 frequencies nor natural logarithms (maximum $\Omega \approx 13$ at $\beta = e^3$) match the soft endpoint; base-10 logarithms serve as an empirical calibration of the axis labels.
- **Fig. 1(c) and S2:** Bottom panels plot $g_{in} = M_{in}/\sqrt{2m\Omega_n}$ with the first site fixed positive for each eigenvector (arbitrary mode signs can flip entire columns). The soft matrix is dominated by the uniform mode $1/\sqrt{48}$. Unit tests verify $2m g\,\mathrm{diag}(\Omega)\,g^T = I$ and the uniform-force shift S9–S11, including its scalar and linear field terms.
- **S1:** Positive ratios are plotted from 1-based site 24 to its right, with solid lines for transverse S4 ($I + \beta L$) and dashed lines for $I + 2\beta L$. S8 with unit prefactor gives negative off-diagonal entries for the printed transverse sign. At transverse $\beta = 0.1, 0.01, 0.001$, $J(2)/J(1) = 0.21109, 0.13523, 0.12604$, approaching $1/8$; the upper published curve lies closer to the doubled-coefficient ratio (about $0.27$ at distance 2). These graphical checks compare normalized profiles and leave the absolute sign and prefactor unconstrained.

## Interacting conventions and limits

In the main-text Eq. 1 ordered Pauli sum, pass positive hopping $4J_{dd}$ times the dipolar matrix (distinct from the signed S8 inverse). Setting $J = J_{dd} = \omega_z = 1$ gives $t_0 = 4$ and $\omega_z/t_0 = 1/4$ in S15 hopping units, whereas reproducing the published S3 energies requires $t_0 = 2$ (see [Calibration from the source](#calibration-from-the-source)).

Keep all inputs in one unit system. With $x = \sqrt{2m}\,r$ and $\bar F_z = F_z/\sqrt{2m}$, the signed coupling is $-2\bar F_z$. The total energy includes the zero-point energy and $B\sum n_i$; subtract half the frequency sum for Eq. 1 at $B = 0$, or subtract $NB/2$ for S12. A frozen four-site completion of the square gives $-0.7439494523225871$ after vacuum subtraction.

## Jordan–Wigner strings in paired states

[strings.py](../../src/gaussianx/gaussian/strings.py) · [pfaffian.py](../../src/gaussianx/gaussian/pfaffian.py) · [tests](../../test/operator/test_strings.py) · [profile](profile.csv)

By S14, $\sigma_i^+\sigma_j^- = c_i^\dagger P_{ij} c_j$ for $i \neq j$ and $\sigma_i^-\sigma_j^- = P_{ij} c_j c_i$ for $i < j$ (matching S39 with $\mathrm{sgn}(m - n)$), where $P_{ij}$ is the parity of all sites strictly between $i$ and $j$. Each interior factor writes as $1 - 2n_l = (c_l^\dagger + c_l)(c_l^\dagger - c_l)$, so a string of length $d$ is an ordered product of $2d$ linear forms whose Gaussian expectation is one Pfaffian of the $2d\times 2d$ contraction table, avoiding division by $\langle P_{ij}\rangle$ (cf. S29–S33).

The Pfaffian uses pivoted Parlett–Reid elimination to tridiagonal form, and its gradient assembles the Pfaffian adjugate from tridiagonal products so it stays finite and exact when the Pfaffian vanishes. In the atomic limit (a Fock state), every transfer $\langle\sigma_i^+\sigma_j^-\rangle$ vanishes and every bordered matrix has two zero rows, yet the derivative determines whether hopping develops—a case where `jax.numpy.linalg.det` (which multiplies the determinant by its inverse) breaks down.

| Check | Reference | Largest deviation |
|---|---|---:|
| $\langle\sigma^+_i\sigma^-_j\rangle$, $\langle\sigma^-_i\sigma^-_j\rangle$, $\langle P_{ij}\rangle$, all pairs of six sites, complex paired pure and thermal states | Traces of $64\times 64$ tensor products of Pauli matrices | $1.2\times 10^{-16}$ |
| One interior site at $\langle P\rangle = 0$ with a finite anomalous transfer: value and slope | The three contractions of $\langle c_i^\dagger c_l^\dagger c_l c_j\rangle$ written out | relative $10^{-12}$ |
| Slopes of all three tables in a Fock state, where all transfers vanish | $i\langle[Q,O]\rangle$ with spin matrices | $10^{-13}$ |
| Number-conserving mixed state, seven sites | Bordered determinant with rows $[i,I]$, columns $[j,I]$ | $10^{-14}$ |
| Pfaffian value, sign and phase, real and complex, order 30 | Fermix 0.2.0; Laplace expansion at order 8 | relative $10^{-11}$ |
| Pfaffian gradient at rank $n-2$ and $n-4$, and at a zero pivot | Signed Pfaffian minors; the [sparse case in which Fermix returns 0](../pfaffian/README.md#exact-zero-known-failure) | $10^{-12}$ |

The tolerances above match the test suite assertions. This certification covers first derivatives only; second derivatives differentiate through the elimination and remain uncertified at zero pivots.

**Cost and scaling.** Contractions run in the Majorana basis where the covariance is real; each complex end operator ($c$ or $c^\dagger$) splits into two Majorana operators, giving four real Pfaffians of order $2d$ per insertion (two for real $\Gamma_f$). Equal-length intervals form one batch for total work $\sum_d 4(N - d)(2d)^3 \approx 1.6N^5$, using LAPACK Hessenberg reduction on CPU and pivoted elimination on GPU or for second derivatives.

Running `python -B -m benchmarks.ions.profile` times $\sum_{i\ne j}|i - j|^{-3}\langle\sigma_i^+\sigma_j^-\rangle$ and its gradient for a random pure paired state (Apple M5, shared CPU, x64, best of three after compilation):

| $N$ | Value (s) | Value and gradient (s) | Compilation of the gradient (s) | Largest batch (MiB) | Peak resident memory (GiB) |
|---:|---:|---:|---:|---:|---:|
| 16 | 0.001 | 0.003 | 1.5 | 0.07 | 0.5 |
| 24 | 0.004 | 0.006 | 2.6 | 0.25 | 0.7 |
| 32 | 0.010 | 0.011 | 3.2 | 0.59 | 0.9 |
| 48 | 0.039 | 0.045 | 5.9 | 2.0 | 1.4 |
| 64 | 0.13 | 0.12 | 12 | 4.7 | 2.4 |
| 96 | 1.0 | 0.96 | 16 | 16 | 5.7 |

Compared with the earlier complex-Pfaffian `scan` kernel (0.51 s at 48 sites and 3.0 s at 64 sites), the real-Pfaffian kernel runs 11× faster at $N = 48$ and 25× faster at $N = 64$, with energies agreeing to 12 digits. Resident memory is dominated by the $N - 1$ compiled distance batches and accumulates across sizes run in one process.

Extrapolating $N^5$ from $N = 96$ gives 20 minutes per gradient at $N = 400$; reaching $N = 400$ would require nested interior updates, which remain unimplemented. **Optimization times and iteration counts quoted below were recorded with the earlier version.**

## Ground states

[solve.py](solve.py) · [ground.py](ground.py) · [small.py](small.py) · [compare.py](compare.py) · [digitize.py](digitize.py) · [panels](ground.pdf)

The variational family is $U_S|\mathrm{GS}\rangle$ with $U_S = \exp(i\,p^T\lambda\,n)$ acting on a product of a phonon Gaussian and a Jordan–Wigner fermion Gaussian, evaluated by [`ions.energy`](../../src/gaussianx/models/ions.py) with every full string $\langle\sigma_i^+\sigma_j^-\rangle$.

The fermionic reference is a Slater determinant (QR-parameterized orbitals) or a paired state (real Majorana rotation of a Slater covariance); $\Gamma_{pp}$ is the square of a free matrix, $\Gamma_{xx} = \Gamma_{pp}^{-1}$, and phonon displacement is eliminated analytically. [`minimizers.lbfgs`](../../src/gaussianx/minimizers/lbfgs.py) minimizes energy in one compiled Optax loop with zoom line search (see [the minimizer](#the-minimizer)), locating stationary points within this family.

```sh
JAX_PLATFORMS=cpu .venv/bin/python -B -m benchmarks.ions.small                       # limits.csv, exact.csv, pairing.csv; 36 minutes on 16 cores with the earlier SciPy routines
JAX_PLATFORMS=cpu .venv/bin/python -B -m benchmarks.ions.ground --N 48 --N-e 12 --xi -2.1 --F-z 0.6 --paired --maxiter 10000 --output RESULTS/runs
MPLBACKEND=Agg .venv/bin/python -B -m benchmarks.ions.compare --results RESULTS      # starts.csv, families.csv, energies.csv, sizes.csv, panels.csv, ground.pdf
.venv/bin/python -B -m benchmarks.ions.digitize --figure SM_Figure3.pdf              # s3.csv; needs pymupdf and the arXiv source
```

Because one 48-site point with ten starts took one to seven hours on eight cores, each table entry below ran as one Slurm array task; `compare` aggregates all `RESULTS/*/*.csv` and matching `.npz` files.

### The minimizer

All stored tables in this section were produced by the earlier host-driven SciPy L-BFGS-B driver and ARPACK for truncated diagonalization. Scripts now use compiled [`minimizers.lbfgs`](../../src/gaussianx/minimizers/lbfgs.py) (30 curvature pairs), compiled augmented-Lagrangian rounds in `solve.constrained`, and matrix-free LOBPCG (`jax.experimental.sparse.linalg.lobpcg_standard`).

Short-chain tables were kept unchanged. The 24-, 48-, and 96-site tables ([starts.csv](starts.csv) and derived tables) were regenerated on 2026-12-16 with SciPy on the real-Pfaffian kernel at $4\times$ the budget (10,000 iterations; 6,000 at 96 sites), shifting the lowest energy per point by at most $5\times 10^{-5}$ per site (paired, downward) without changing any conclusion. Re-running the compiled loop on a shared Apple M5 CPU (x64, identical seeds) gives:

| Check | Stored (SciPy) | Compiled L-BFGS |
|---|---|---|
| Lowest of 15 Slater starts, all 18 rows of [exact.csv](exact.csv) | | energies within $2.5\times 10^{-13}$; same number of distinct minima in every row |
| Largest gradient of the lowest state, same rows | $5\times 10^{-9}$ to $1.7\times 10^{-6}$ | $1.4\times 10^{-9}$ to $2.7\times 10^{-8}$ |
| Starts of those rows reaching $10^{-8}$ | | 267 of 270; the other three stop on rounding at $2.7$ to $7.3\times 10^{-8}$ |
| [limits.csv](limits.csv), three rows | | within $1.3\times 10^{-14}$ |
| [pairing.csv](pairing.csv), paired energy, four rows | gradients $6\times 10^{-8}$ to $2.5\times 10^{-6}$ | within $2\times 10^{-7}$ at gradients below $10^{-8}$; the SciPy driver re-run differs from the stored rows by up to $4.5\times 10^{-7}$, the multiplier loop stopping at a number mismatch of $10^{-6}$ |
| 24 sites, $\xi=3$, $F_z=2$, `free` start: $E/2N$ | $8.326148912304$ at gradient $2.8\times 10^{-6}$, 423 iterations | $8.326148912304$ ($6\times 10^{-14}$ lower) at $9.1\times 10^{-8}$, 549 iterations |
| 48 sites, $\xi=-2.1$, $F_z=0.6$, `cdw` start at half shift: $E/2N$ | $-0.235367106826$ at $9.0\times 10^{-8}$, 184 iterations | $-0.235367106826$ ($1.1\times 10^{-14}$ lower) at $9.5\times 10^{-8}$, 199 iterations |
| Truncated exact energy, 4 sites at 16 and 24 levels, 6 sites at 10 levels and one row at 14 | ARPACK, tolerance $10^{-10}$ | LOBPCG within $4.4\times 10^{-12}$ of the stored values |

The SciPy entries for the 24- and 48-site rows come from re-running SciPy on the same machine and match [starts.csv](starts.csv) to stored precision, aside from the 24-site iteration count (409 in `starts.csv`). Under either driver, the three 24-site starts agree within $10^{-12}$ in $E/2N$.

- **Stopping criteria:** The compiled loop exits on the target gradient, at the iteration limit, or on a rounding-limited line search, setting `converged = True` only in the first case. SciPy also set `converged = True` on flat energy plateaus, leaving some stored rows with `converged = True` at gradients near $10^{-5}$. Because Optax accepts steps via the Hager–Zhang slope test even when energies agree in float64, it reaches gradients 1–2 orders lower; stiff chains require up to 53 trial steps per search (the default of 20 fails when steps near $10^{-6}$ are needed).
- **Basin sensitivity:** In the glassy row $(N, \xi, F_z) = (4, -2, 1.6)$, both drivers locate five distinct minima and the same ground energy, while the highest start ends at $-18.5451$ under Optax vs. $-18.4492$ under SciPy.
- **Timing ratios (back-to-back on a busy CPU):** For 15 starts on short chains, eliminating the host round trip cuts per-iteration time from 1.5 ms to 0.38 ms ($N = 4$), 1.9 ms to 0.49 ms ($N = 6$), and 3.0 ms to 0.71 ms ($N = 8$), and total convergence time from 1.3 s to 0.35 s, 1.6 s to 0.42 s, and 7.8 s to 2.4 s, at gradients 10–40× smaller. The four paired rows drop from 29 s to 18 s. At $N = 24$ (14–19 ms vs. 20–22 ms per iteration) and $N = 48$ (146 ms vs. 161 ms), the string kernel dominates; the 24-site start takes 7.5–10 s vs. 8.6–9.3 s because Optax continues past SciPy's energy plateau.
- **Batched starts:** `ground --batch` vectorizes all Slater starts with `vmap` for accelerators. On CPU, batching runs slower than sequential starts (72 s vs. 28 s for the three 24-site starts) because all lanes run until the slowest start terminates and LAPACK gains nothing from the batch axis; GPU execution was untested.
- **Exact reference solver:** Single-vector LOBPCG requires 200–960 Hamiltonian applications and runs 2–7× slower than ARPACK on these rows (4 sites, 24 levels: 3–12 s vs. 0.6–1.7 s; 6 sites, 10 levels: 31–145 s vs. 22–35 s; 6 sites, 14 levels with 8 million amplitudes: 118 s), reflecting the absence of a native JAX Lanczos eigensolver.

### Calibration from the source

Because the paper omits explicit values for the ion mass and plotted energy units, each convention below was tested against printed numbers or digitized panels (rejected alternatives are retained in [energies.csv](energies.csv)):

| Quantity | Used here | Evidence | Rejected alternative |
|---|---|---|---|
| Trap parameter | $\beta=10^{\xi}$, $\omega_z=1$ | Fig. 1(b) axis, see above | natural logarithm |
| Mass | $2m=1$, so $\bar F_z=F_z$ | S3(a) slope; main-text phonon numbers | $m=1$ with half filling: $E/2N$ off by $-0.59$ to $-1.62$ at $\xi=3$ |
| Stiffness | $K=I+\beta L$ | S3(b) level: zero point alone is $\mathrm{tr}\,\sqrt K/2N$ | S13 as printed, $I+2\beta L$: $E/2N$ off by $+4.65$ |
| Exchange | $2/r^3$ on each directed pair, i.e. $H_s=\sum_{i<j}(\sigma^x_i\sigma^x_j+\sigma^y_i\sigma^y_j)/\vert i-j\vert^3$ | S3(a) at $F_z\le 2.8$, S3(b) | $4/r^3$: off by $-0.12$ at $(\xi,F_z)=(-3,1.9)$ and by $-0.37$ at $\xi=3$ |
| Filling of S3 | $\nu=1/4$, 12 fermions on 48 sites | S3(a) at $F_z\ge 2.9$ within one pixel | $\nu=1/2$, as above |
| Plotted energy | $E/2N$ with the zero point | S3(b) level near 10 | |
| Phonon numbers | $n_c=\sum_n\vert \langle b_n\rangle\vert^2/N$; quoted $n_s$ contains the vacuum $1/2$ | panel $(0.6,-2.1)$ below | |
| Structure factor | plotted curve is S44 divided by 4, i.e. of the density | vertical scale of S5(b) | |

This calibration is inferred from the published figures; two remaining energy residuals (detailed below) were left unadjusted.

### Limits and short chains

In [limits.csv](limits.csv) (six sites, $\xi = 0$, including the zero-point energy):

| Limit | Fermions | Exact | Variational | Excess |
|---|---:|---:|---:|---:|
| $F_z=0$ | 1 | 1.6093810 | 1.6093810 | $-2\times 10^{-15}$ |
| $F_z=0$ | 3 | $-1.7478772$ | $-1.7392417$ | $8.6\times 10^{-3}$ |
| No exchange, $F_z=0.8$ | 3 | $-11.2680398$ | $-11.2680398$ | $-2\times 10^{-14}$ |

Both the one-particle limit and the atomic limit are exact. At $F_z = 0$ with three particles, the Jordan–Wigner strings of the long-range $XY$ chain induce effective fermion interactions, leaving a $0.5\%$ fermionic-Gaussian variational gap.

[exact.csv](exact.csv) compares the lowest Slater start (five seeds each at full, half, and zero polaron shift) against truncated exact diagonalization in the normal-mode basis (the uniform mode decouples at fixed particle number; `truncation` is the change from the coarser phonon cutoff):

| $N$, $N_e$ | $\xi$ | $F_z$ | Exact | Truncation | Variational excess | Distinct minima of the starts |
|---|---:|---:|---:|---:|---:|---:|
| 4, 2 | $-2$ | 0.4 | $-3.07573$ | $<10^{-14}$ | 0.0044 | 1 |
| 4, 2 | $-2$ | 0.8 | $-5.51835$ | $7\times 10^{-12}$ | 0.0259 | 1 |
| 4, 2 | $-2$ | 1.2 | $-10.47285$ | $3\times 10^{-5}$ | 0.0143 | 3 |
| 4, 2 | $-2$ | 1.6 | $-18.7875$ | **0.023** | 0.0011 | 5 |
| 4, 2 | 0 | 0.4 to 1.2 | | $<10^{-11}$ | 0.0034 to 0.0099 | 1 |
| 4, 2 | 0 | 1.6 | $-12.89225$ | $9\times 10^{-7}$ | 0.0686 | 1 |
| 4, 2 | 2 | 0.4 to 1.6 | | $<10^{-12}$ | 0.0035 to 0.0036 | 1 |
| 6, 2 and 6, 3 | $-2$ | 0.8 | $-5.41530$, $-8.46408$ | $<10^{-5}$ | 0.046, 0.053 | 1 |
| 6, 2 and 6, 3 | 0 | 0.8 | $-2.91885$, $-5.97631$ | $<10^{-9}$ | 0.010, 0.009 | 1 |
| 6, 2 and 6, 3 | 2 | 0.8 | 28.97814, 25.90966 | $<10^{-12}$ | 0.004, 0.009 | 1 |

Every variational excess is positive and peaks around $0.5\%$–$1\%$ of the energy at intermediate coupling in the stiff chain, between the delocalized and localized limits. The bold row ($4, 2, \xi = -2, F_z = 1.6$) is unconverged at 24 levels per mode, so its excess is only a lower bound. At all minima, the maximum gradient component stays below $2\times 10^{-6}$ and the maximum projected imaginary-time velocity (S20–S23) stays below $2\times 10^{-5}$.

**Pairing at fixed mean number.** After the Lang–Firsov shift, the phonon-mediated attraction $-4\bar F_z^2\,n^T K^{-1} n$ is concave in particle number, so a chemical potential alone fails to stabilize filling in a paired state (an initial test drifted from 2 to 8 particles). `solve.constrained` therefore adds an augmented-Lagrangian penalty $8\bar F_z^2 + 8$. On eight sites ([pairing.csv](pairing.csv)), starting from the lowest Slater state rotated by a random Majorana generator gives:

| $N_e$ | $\xi$ | $F_z$ | Slater | Paired | Gain | $\mathrm{Var}\,N$ | $4F_z^2\mathrm{Var}\,N/N$ | Largest $\lvert\langle\sigma^-_i\sigma^-_j\rangle\rvert$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 2 | 1.0 | 33.817594 | 33.817593 | $6\times 10^{-7}$ | $4\times 10^{-7}$ | $2\times 10^{-7}$ | $4\times 10^{-5}$ |
| 4 | 2 | 1.6 | 21.2901 | 20.6534 | 0.637 | 1.51 | 1.93 | $7\times 10^{-9}$ |
| 2 | 2.1 | 1.6 | 45.4924 | 44.3814 | 1.111 | 1.78 | 2.28 | 0.0098 |
| 4 | $-2$ | 1.0 | $-15.368258$ | $-15.368258$ | $5\times 10^{-11}$ | $3\times 10^{-11}$ | $10^{-11}$ | $2\times 10^{-7}$ |

Whenever the paired state lowers the energy (in the soft chain), the gain comes from particle-number variance via the uniform-mode term $-4\bar F_z^2\,\mathrm{Var}\,N/N$ (which exceeds the measured gain), while the pair amplitude stays small. Because this grand-canonical gain has no fixed-number counterpart (such as fixed-sector DMRG), Slater and paired results are reported separately below. In the stiff chain and at weak coupling, the paired search recovers the Slater state.

### Initial-state dependence and residuals at 48 sites

Each parameter point is initialized from Slater frames `free` (lowest exchange eigenvectors), `cdw` (every fourth site), `ps` (leftmost sites), `half` (alternate sites of one half, giving a polarized staggered texture), and `random` where listed, paired with $\lambda$ at full and half polaron shift ([starts.csv](starts.csv), lowest per point and spreads in [families.csv](families.csv)):

| Points | Starts | L-BFGS converged | Median largest gradient | Largest |
|---|---:|---:|---:|---:|
| $\xi=-3$, $\nu=1/4$, $F_z=1.9$ to $3.5$ (and $4/r^3$) | 151 | 75% | $1.5\times 10^{-7}$ | 0.67 |
| $\xi=3$, $\nu=1/4$, all calibrations | 46 | 93% | $2\times 10^{-6}$ | $2\times 10^{-5}$ |
| $\xi=-2.1$, $F_z=0.6$ and $1.5$ | 22 | 82% | $10^{-7}$ | $5\times 10^{-5}$ |
| $\xi=-2.1$, $F_z=1.2$ | 11 | 18% | $2\times 10^{-6}$ | $1.6\times 10^{-5}$ |
| $\xi=2.1$, $F_z=1.6$ | 11 | 91% | $8\times 10^{-7}$ | $6\times 10^{-4}$ |
| $\xi=-2.4$, $\nu=1/2$, $F_z=2.1$ | 11 | 64% | $3\times 10^{-7}$ | $1.5\times 10^{-4}$ |
| $\xi=3$, $\nu=1/2$, 24 and 48 sites | 57 | 46% | $5\times 10^{-6}$ to $2\times 10^{-5}$ | 0.012 |
| $\xi=3$, $\nu=1/2$, 96 sites (6000 iterations) | 14 | 64% | $4\times 10^{-6}$ | 0.008 |

Here `"L-BFGS converged"` records the SciPy L-BFGS-B exit flag at target gradient $10^{-7}$ within 10,000 iterations (which also triggers on flat energy plateaus). Across all 323 starts, 95% end with gradient below $10^{-4}$; the maximum gradient (`0.67`) comes from one random stiff-chain start that terminated on a failed line search.

- **Soft chain:** At $(F_z, \xi) = (1.6, 2.1)$, all ten Slater starts agree within $6\times 10^{-4}$ in $E/2N$ (and within $10^{-6}$ among starts with gradient $< 10^{-5}$). At $\xi = 3, \nu = 1/2$, the `free`, `cdw`, and `ps` starts agree to $10^{-9}$ below phase separation. S3(b) points at $\nu = 1/4$ used only the `free` start, leaving start dependence untested there.
- **Stiff chain ($\xi \le -2.1$):** At intermediate and strong coupling, every localized particle pattern forms its own minimum. At $\xi = -3$, each coupling yields 5–7 distinct energies (to $10^{-5}$) spanning $0.009$–$0.033$ in $E/2N$; at $(1.5, -2.1)$, all ten starts differ with a spread of $0.039$. Half-polaron-shift starts find lower energies than full-shift starts, which freeze within 15–30 iterations. Reported energies are the lowest found among tested starts.
- **Projected velocity:** In delocalized minima, the largest imaginary-time velocity component (S20–S23) is $10^{-5}$–$10^{-3}$. In localized states, dividing by the near-singular density covariance pushes the projected velocity to $10$–$10^5$, making the chart gradient the meaningful stationarity residual.

### Energies against Supplementary Fig. 3

Reference points were digitized from the arXiv vector figure ([s3.csv](s3.csv)), with one rendering pixel equal to $0.0025$ in panel (a) and $0.00075$ in panel (b) (marker-center uncertainty ~1 pixel; DMRG crosses sit inside the NGS disks). Both Published NGS and Published DMRG columns quote digitized literature data; all local calculations below are variational Gaussian states.

| $\xi$ | $F_z$ | Published NGS | Published DMRG | Slater | Slater − NGS | Paired, fixed $\langle N\rangle$ | Paired − NGS | $\mathrm{Var}\,N$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| $-3$ | 1.9 | $-1.5677$ | $-1.5786$ | $-1.5862$ | $-0.0185$ | $-1.5862$ | $-0.0185$ | $10^{-7}$ |
| $-3$ | 2.2 | $-2.1778$ | $-2.1838$ | $-2.1909$ | $-0.0131$ | | | |
| $-3$ | 2.5 | $-2.8775$ | $-2.8811$ | $-2.8884$ | $-0.0109$ | | | |
| $-3$ | 2.8 | $-3.6693$ | $-3.6730$ | $-3.6776$ | $-0.0083$ | | | |
| $-3$ | 2.9 | $-3.9532$ | $-3.9556$ | $-3.9541$ | $-0.0010$ | | | |
| $-3$ | 3.2 | $-4.8695$ | $-4.8695$ | $-4.8690$ | $+0.0005$ | | | |
| $-3$ | 3.5 | $-5.8730$ | $-5.8766$ | $-5.8739$ | $-0.0009$ | $-5.8739$ | $-0.0009$ | $10^{-7}$ |
| $3$ | 1.9 | 10.2453 | 10.2409 | 10.2871 | $+0.0418$ | 10.2829 | $+0.0377$ | 2.95 |
| $3$ | 2.2 | 10.0906 | 10.0849 | 10.1331 | $+0.0424$ | 10.1251 | $+0.0344$ | 4.05 |
| $3$ | 2.5 | 9.9091 | 9.9044 | 9.9565 | $+0.0474$ | 9.9424 | $+0.0333$ | 5.49 |
| $3$ | 2.8 | 9.7029 | 9.6986 | 9.7574 | $+0.0544$ | 9.7341 | $+0.0312$ | 6.97 |
| $3$ | 3.1 | 9.4714 | 9.4660 | 9.5357 | $+0.0644$ | 9.5001 | $+0.0287$ | 8.20 |
| $3$ | 3.5 | 9.1180 | 9.1133 | 9.2051 | $+0.0871$ | 9.1478 | $+0.0297$ | 9.54 |

All 17 stiff and 17 soft couplings are stored in [energies.csv](energies.csv), revealing three regimes:

1. **Stiff, $F_z \ge 2.9$ (agreement within digitization):** The phase-separated Slater state matches the published NGS energy within $\le 0.001$ (under one pixel) across seven couplings, fixing $2m = 1$, $\nu = 1/4$, and the zero-point convention.
2. **Stiff, $F_z \le 2.8$ (lower than both published curves):** Our lowest state—a polarized staggered texture with staggered order $-0.245$ to $-0.249$—sits $0.008$–$0.018$ (3–7 pixels) below published NGS and $0.005$–$0.008$ (2–3 pixels) below published DMRG. At $F_z = 2.0$, the phase-separated start gives $-1.7494$, above published NGS ($-1.7620$), so the published state differs from both branches. Falling below a DMRG curve implies either unconverged DMRG or a ~0.4% calibration difference (such as exchange strength or range); because the figure cannot distinguish the two, parameters were left unadjusted.
3. **Soft, $\xi = 3$ (unexplained offset):** Slater energies sit $0.041$–$0.087$ above published NGS, widening with $F_z$. The fixed-$\langle N\rangle$ paired state matches the published slope across all 17 couplings while staying $0.027$–$0.038$ (~40 pixels) higher, with its gain again driven by number variance ($\mathrm{Var}\,N$ from 3 to 9.5 for 12 particles). This unexplained $0.03$ offset is $0.3\%$ of a zero-point-dominated energy ($\mathrm{tr}\,\sqrt K/2N$), consistent with a small mode-spectrum discrepancy. Published DMRG lies $0.004$–$0.006$ below published NGS.

Start independence of the paired minimum was tested only at $N = 20$ (two noise amplitudes reached the same energy).

### Textures, phonons, and structure factors (Fig. 3 and S4–S5)

Reference columns quote the main-text DMRG phonon numbers for the four states of Fig. 3; local columns report our lowest Slater state at $\nu = 1/4$, 48 sites ([panels.csv](panels.csv)), with $n_s$ including the vacuum $1/2$:

| $(F_z,\xi)$ | $n_c$ DMRG | $n_c$ here | $n_s$ DMRG | $n_s$ here | State found | Starts agree? |
|---|---:|---:|---:|---:|---|---|
| $(1.6, 2.1)$ | 0.64 | 0.6401 | 0.51 | 0.5014 (paired: 0.5149) | uniform, Friedel oscillations at the ends | yes |
| $(0.6, -2.1)$ | 0.093 | 0.0936 | 0.52 | 0.5234 | weak period-4 density wave | yes, one minimum |
| $(1.2, -2.1)$ | 0.65 | **1.119** | 0.75 | **0.529** | localized period-4 wave with one defect | no, nine energies |
| $(1.5, -2.1)$ | 2.06 | 2.072 | 0.50 | 0.5007 | half the chain empty, the other half staggered | no, ten energies |

- **Three matching panels:** $(1.6, 2.1)$, $(0.6, -2.1)$, and $(1.5, -2.1)$ reproduce the printed DMRG phonon numbers to all given digits. The polarized staggered state of Fig. 3(d)/S4(h) is reached only from `half` and `cdw` starts at half polaron shift.
- **Disagreement at $(1.2, -2.1)$:** Our lowest Slater state ($E/2N = -0.5489$, `free` at half polaron shift) localizes particles on single sites (peak density $0.91$), yielding nearly twice DMRG's coherent phonon count and a third of its squeezing excess. This indicates either Gaussian over-localization at intermediate coupling (matching the short-chain excess) or L-BFGS missing a delocalized branch.
- **Start spread at $(1.2, -2.1)$:** The other nine Slater starts sit $0.0015$–$0.078$ higher, and only two reach gradient $< 10^{-7}$. A paired search from the lowest state drops $0.0013$ to $-0.5502$ with $\mathrm{Var}\,N = 4\times 10^{-13}$—an even more localized Slater state ($n_c = 1.163$, $n_s = 0.505$) stopping at the iteration limit with gradient $2\times 10^{-6}$.
- **Structure factors (S5):** Panel (b) at $(0.6, -2.1)$ reproduces the published plateau with peaks at $q = \pi/2$ and $3\pi/2$; panel (c) at $(1.2, -2.1)$ shows sharper peaks at the same momenta on the over-localized state above. For panel (a) at $\nu = 1/2, (2.1, -2.4)$, our lowest state is a uniform staggered wave across the full chain (order $-0.493$) with one peak of height $11.7$ at $q = \pi$, whereas the published panel shows three peaks below 3 (a modulated or domain-wall state that none of our starts produced).
- **S4 panels and pairing correlations:** S4(a–d) $\Pi_{ji}$ and S4(e–h) densities are plotted in [ground.pdf](ground.pdf) for visual comparison without digitization. Pairing correlations (S38–S40) are computed by `ions.pair_correlations` and `ions.pair_order` and saved in each `.npz`, without a published-panel comparison.

### Size sequence

At $\nu = 1/2$ and $\xi = 3$, the paper quotes a phase-separation transition near $F_z = 4.5$ ($N = 48$) and $F_z = 2.6$ ($N = 96$). Comparing Slater energies from `free`, `cdw`, and `ps` starts ([sizes.csv](sizes.csv)):

| $N$ | $F_z$ | $E/2N$, `free` | $E/2N$, `ps` | `ps` − `free` | $n_c$, `ps` |
|---:|---:|---:|---:|---:|---:|
| 24 | 8 | $-21.6884$ | $-21.6712$ | $+0.0172$ | 64.08 |
| 24 | 10 | $-39.8962$ | $-39.8962$ | 0 (all starts separate) | 100.18 |
| 48 | 4.25 | 1.52339 | 1.52339 | 0 (`ps` start melts) | 18.06 |
| 48 | 4.5 | 0.4291 | 0.4483 | $+0.0193$ | 20.40 |
| 48 | 4.75 | $-0.7278$ | $-0.7482$ | $-0.0204$ | 22.76 |
| 48 | 5 | $-1.9472$ | $-2.0138$ | $-0.0666$ | 25.24 |
| 96 | 2.2 | 8.25398 | 8.25398 | 0 (`ps` start melts, gradient 0.0015) | 4.84 |
| 96 | 2.4 | 7.79374 | 7.79378 | $+0.00003$ (`ps` start melts, gradient 0.008) | 5.76 |
| 96 | 2.6 | 7.2935 | 7.3157 | $+0.0222$ | 7.03 |
| 96 | 2.7 | 7.0283 | 7.0237 | $-0.0047$ | 7.61 |
| 96 | 2.8 | 6.7532 | 6.7182 | $-0.0350$ | 8.21 |
| 96 | 2.9 | 6.4681 | 6.3999 | $-0.0681$ | 8.82 |
| 96 | 3.0 | 6.1729 | 6.0692 | $-0.1037$ | 9.45 |

A uniform state satisfies $n_c = 4F_z^2\nu^2$ exactly ($16.00$ at $F_z = 4$), so excess $n_c$ signals phase separation. The Slater branches cross between $F_z = 8$ and $10$ at $N = 24$, between $4.5$ and $4.75$ at $N = 48$ (linear interpolation: $4.62$, close to the published $4.5$), and between $2.6$ and $2.7$ at $N = 96$ (linear interpolation: $2.68$, close to the published $2.6$).

The $N = 96$ bracket uses seven couplings with two starts each and 6,000 iterations: for $F_z \ge 2.6$, all ten states finish with gradients $2\times 10^{-6}$–$6\times 10^{-6}$ (seven flagged converged by L-BFGS), whereas below $2.6$ the `ps` start melts into the uniform state at the iteration limit. Paired states were omitted at half filling beyond $F_z = 3.5$, leaving the paired crossing undetermined.

### Out of scope

- **S6 and scaling to 400 sites:** Independent per-interval Pfaffians scale as $1.6N^5$ (see the cost table); domain-wall widths (S46) were unmeasured.
- **Fig. 2 phase diagram:** Only the single phase-separation crossing in the size sequence was mapped.
- **Finite temperature:** Thermal flows from the paper remain unimplemented here.
- **Independent DMRG:** Would require displaced oscillators (S9–S11), a phonon cutoff, and bond/sweep convergence checks with seeded and unseeded runs.
- **Second-order optimization or imaginary-time flow at 48 sites:** Several L-BFGS starts stopped at the iteration limit and are marked `converged = False`.
