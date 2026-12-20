# Open ion chain: free modes, paired strings and ground states

[Knörzer et al., arXiv:2108.13730v2](https://arxiv.org/abs/2108.13730v2) · [JAX module](../../src/gaussianx/models/ions.py) · [free-mode panels](free.pdf) · [ground-state panels](ground.pdf)

From the repository root with gaussianx and its `benchmarks` extra installed:

~~~sh
MPLBACKEND=Agg .venv/bin/python -B benchmarks/ions/reproduce.py
~~~

## Figure comparisons

We use 48 sites, open ends, $β=10^ξ$, $ω_z=1$ and $2m=1$. The last choice reports g in oscillator length units, consistent with the color scales, not a measured mass. For the graph Laplacian L with weights $1/r^3$, S13 gives $K=I+2βL$. Its center of mass has frequency one throughout. The opposite longitudinal sign in S4 gives a negative squared frequency at ξ = 3 (about −8400). The largest absolute eigen-equation residual was 4.55e−12.

| ξ | maximum Ω, S13 | maximum absolute g, S7 | largest eigenvalue of I + βL |
|---:|---:|---:|---:|
| −3 | 1.00419 | 0.22018 | 1.0042 |
| 0 | 3.06629 | 0.20619 | 5.2011 |
| 3 | 91.66872 | 0.14434 | 4202.1 |

- **Fig. 1(b)**: the published log axis appears to end near 4000 for the soft branch and around 5 for the middle branch. The diagnostic middle panel uses the eigenvalues in the last column, **not frequencies**. This suggests a different plotting convention; neither S13 frequencies nor using natural logs (maximum Ω about 13 at β = exp(3)) explains the soft endpoint. Decimal logs are a working calibration, not proof of the original implementation.
- **Fig. 1(c), S2**: bottom panels use $g_{in}=M_{in}/\sqrt{2mΩ_n}$, with the first site positive for each eigenvector. The arbitrary mode signs can reverse entire columns. The soft matrix is dominated by the uniform mode, $1/\sqrt{48}$. We test $2m g\operatorname{diag}(Ω)g^T=I$ and the uniform-force shift S9–11 including its scalar and field.
- **S1**: positive ratios from one-based site 24 to its right. Solid colored lines use S4 transverse I + βL, dashed colors show I + 2βL for comparison. S8 with unit prefactor gives **negative** off-diagonal entries for the printed transverse sign. At transverse β = 0.1, 0.01, 0.001, J(2)/J(1) = 0.21109, 0.13523, 0.12604, approaching 1/8. The upper published curve looks closer to the doubled-coefficient result (about 0.27 at distance two). These are graphical checks, not fits to raw data. The normalized shape does not establish an absolute sign or prefactor.

## Interacting conventions and limits

Use the main Eq. 1 **ordered** Pauli sum: pass positive hopping $4J_{dd}$ times the dipolar matrix, not the signed S8 inverse. Setting $J=J_{dd}=ω_z=1$ gives $t_0=4$; in S15 hopping units $ω_z/t_0=1/4$. The published S3 energies are reproduced with $t_0=2$ instead; see the calibration below. Keep all inputs in one system of units. With $x=\sqrt{2m}r$, $\bar F_z=F_z/\sqrt{2m}$ the signed coupling is $-2\bar F_z$. The energy includes zero point and $B\sum n_i$; subtract half the frequency sum for Eq. 1 at B = 0 or subtract NB/2 for S12. A frozen four-site completion of the square gives −0.7439494523225871 after vacuum subtraction.

## Jordan–Wigner strings in paired states

[strings.py](../../src/gaussianx/gaussian/strings.py) · [pfaffian.py](../../src/gaussianx/gaussian/pfaffian.py) · [tests](../../test/operator/test_strings.py) · [profile](profile.csv)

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

**Cost.** The contractions are taken in the Majorana basis, where the covariance is real for every state: an end form $c$ or $c^\dagger$ is a complex pair of Majorana operators, so one insertion is a fixed combination of four real Pfaffians of order $2d$ (two for a real $\Gamma_f$). All intervals of one length are one batch, and the total work is $\sum_d 4(N-d)(2d)^3\approx1.6N^5$. A real Pfaffian is one LAPACK Hessenberg reduction, which is tridiagonal for a skew matrix; on a GPU, and for second derivatives, the pivoted elimination is used. `python -B -m benchmarks.ions.profile` times the dipolar sum $\sum_{i\ne j}|i-j|^{-3}\langle\sigma_i^+\sigma_j^-\rangle$ of a random pure paired state and its gradient (Apple M5, shared CPU, x64, best of three after compilation):

| $N$ | Value (s) | Value and gradient (s) | Compilation of the gradient (s) | Largest batch (MiB) | Peak resident memory (GiB) |
|---:|---:|---:|---:|---:|---:|
| 16 | 0.001 | 0.003 | 1.5 | 0.07 | 0.5 |
| 24 | 0.004 | 0.006 | 2.6 | 0.25 | 0.7 |
| 32 | 0.010 | 0.011 | 3.2 | 0.59 | 0.9 |
| 48 | 0.039 | 0.045 | 5.9 | 2.0 | 1.4 |
| 64 | 0.13 | 0.12 | 12 | 4.7 | 2.4 |
| 96 | 1.0 | 0.96 | 16 | 16 | 5.7 |

The earlier version took one complex Pfaffian per interval by column elimination in a `scan`; its gradient cost 0.51 s at 48 sites and 3.0 s at 64, so the reduction is a factor of 11 and 25 on this machine. The energies agree to twelve digits. Resident memory is dominated by the $N-1$ compiled batches, one per distance, and is cumulative over the sizes run in one process. Extrapolating with $N^5$ from 96 sites gives 20 minutes per gradient at 400; a scan to 400 sites still needs a nested update of the interior instead of independent Pfaffians, which is not implemented. **The optimization times and iteration counts quoted below were measured with the earlier version.**

## Ground states

[solve.py](solve.py) · [ground.py](ground.py) · [small.py](small.py) · [compare.py](compare.py) · [digitize.py](digitize.py) · [panels](ground.pdf)

The trial state is $U_S|\mathrm{GS}\rangle$ with $U_S=\exp(i\,p^T\lambda\,n)$ and a product of a phonon Gaussian and a fermionic Gaussian of the Jordan–Wigner fermions. The energy is [`ions.energy`](../../src/gaussianx/models/ions.py): every transfer $\langle\sigma_i^+\sigma_j^-\rangle$ carries its full string, evaluated as above. The fermionic reference is either a Slater determinant (orbitals through a QR factorization) or a paired state (a real Majorana rotation of a Slater covariance); $\Gamma_{pp}$ is the square of a free matrix, $\Gamma_{xx}=\Gamma_{pp}^{-1}$ and the displacement is eliminated exactly. L-BFGS minimizes the energy in this chart: [`minimizers.lbfgs`](../../src/gaussianx/minimizers/lbfgs.py), Optax updates with a zoom line search in one compiled loop, see [the minimizer](#the-minimizer). **The result is a stationary point of one variational family, not a certified ground state.**

~~~sh
JAX_PLATFORMS=cpu .venv/bin/python -B -m benchmarks.ions.small                       # limits.csv, exact.csv, pairing.csv; 36 minutes on 16 cores with the earlier SciPy routines
JAX_PLATFORMS=cpu .venv/bin/python -B -m benchmarks.ions.ground --N 48 --N-e 12 --xi -2.1 --F-z 0.6 --paired --maxiter 10000 --output RESULTS/runs
MPLBACKEND=Agg .venv/bin/python -B -m benchmarks.ions.compare --results RESULTS      # starts.csv, families.csv, energies.csv, sizes.csv, panels.csv, ground.pdf
.venv/bin/python -B -m benchmarks.ions.digitize --figure SM_Figure3.pdf              # s3.csv; needs the digitize extra and the arXiv source
~~~

One 48-site point with ten starts took one to seven hours on eight cores, so the points of the tables below ran as one Slurm array task each; `compare` reads every `RESULTS/*/*.csv` and the matching `.npz`.

### The minimizer

**Every stored table of this section was produced by the earlier driver**: SciPy L-BFGS-B on the host, one device round trip per energy, and ARPACK for the truncated diagonalization. The scripts now run [`minimizers.lbfgs`](../../src/gaussianx/minimizers/lbfgs.py) (30 curvature pairs) and the augmented-Lagrangian rounds of `solve.constrained` as compiled loops, and `fock.ground_state` (ARPACK through SciPy) on the matrix-free Hamiltonian. The tables of the short chains were **not** regenerated. Those at 24, 48 and 96 sites ([starts.csv](starts.csv) and the tables derived from it) were regenerated on 2026-12-16 with the same SciPy driver on the real-Pfaffian kernel and four times the iteration budget (10,000; 6,000 at 96 sites); they too predate the compiled loop. Against the earlier tables the lowest energy per point moved by at most $5\times10^{-5}$ per site (paired, downward) and no conclusion changed. Re-run of the compiled loop on a shared Apple M5 CPU, x64, same seeds:

| Check | Stored (SciPy) | Compiled L-BFGS |
|---|---|---|
| Lowest of 15 Slater starts, all 18 rows of [exact.csv](exact.csv) | | energies within $2.5\times10^{-13}$. The number of distinct minima and the highest start depend on the machine (which start lands in which local minimum); a later cluster run of the same code differs in both |
| Largest gradient of the lowest state, same rows | $5\times10^{-9}$ to $1.7\times10^{-6}$ | $1.4\times10^{-9}$ to $2.7\times10^{-8}$ |
| Starts of those rows reaching $10^{-8}$ | | 267 of 270; the other three stop on rounding at $2.7$ to $7.3\times10^{-8}$ |
| [limits.csv](limits.csv), three rows | | within $1.3\times10^{-14}$ |
| [pairing.csv](pairing.csv), paired energy, four rows | gradients $6\times10^{-8}$ to $2.5\times10^{-6}$ | within $2\times10^{-7}$ at gradients below $10^{-8}$; the SciPy driver re-run differs from the stored rows by up to $4.5\times10^{-7}$, the multiplier loop stopping at a number mismatch of $10^{-6}$ |
| 24 sites, $\xi=3$, $F_z=2$, `free` start: $E/2N$ | $8.326148912304$ at gradient $2.8\times10^{-6}$, 423 iterations | $8.326148912304$ ($6\times10^{-14}$ lower) at $9.1\times10^{-8}$, 549 iterations |
| 48 sites, $\xi=-2.1$, $F_z=0.6$, `cdw` start at half shift: $E/2N$ | $-0.235367106826$ at $9.0\times10^{-8}$, 184 iterations | $-0.235367106826$ ($1.1\times10^{-14}$ lower) at $9.5\times10^{-8}$, 199 iterations |
| Truncated exact energy, 4 sites at 24 levels, 6 sites at 10 levels (one row) | ARPACK, tolerance $10^{-10}$ | `fock.ground_state` within $9\times10^{-14}$ of the stored values |

The SciPy column of the 24- and 48-site rows is that driver re-run on the same machine; it agrees with [starts.csv](starts.csv) to the stored digits, apart from the iteration count of the 24-site row (420 there). The three 24-site starts end within $10^{-12}$ of one another in $E/2N$ with either driver.

- **Stopping.** The compiled loop ends at the requested gradient, at the iteration limit, or when a line search fails in rounding, and `converged` is true only in the first case (for the paired search, also only if the number mismatch is below $10^{-6}$). SciPy's flag was also true when the energy stopped changing, which is why stored rows have `converged = True` at gradients of $10^{-5}$. Optax accepts a step on the Hager–Zhang slope test where the energies no longer differ, so it reaches gradients one to two orders below the SciPy end points; it needs up to 53 trial steps per search, since the default of 20 fails in the stiff chain where steps near $10^{-6}$ are required.
- **Different minima.** In the glassy row $(N,\xi,F_z)=(4,-2,1.6)$ both drivers find five distinct energies and the same lowest one, but the highest start ends at $-18.5451$ instead of $-18.4492$. Individual starts are not reproducible between drivers there; the lowest state is.
- **Time.** Back-to-back runs on a CPU that other jobs kept busy, so read ratios. For the 15 starts of a short chain one iteration takes 0.38 ms instead of 1.5 ms at 4 sites, 0.49 instead of 1.9 at 6 and 0.71 instead of 3.0 at 8, because the host round trip was the cost; to convergence 0.35 s instead of 1.3 s, 0.42 instead of 1.6 and 2.4 instead of 7.8, at gradients ten to forty times smaller. The four paired rows take 18 s instead of 29 s. At 24 sites one iteration takes 14 to 19 ms instead of 20 to 22 ms and at 48 sites 146 instead of 161 ms: there the string kernel is the cost and the gain is small. The 24-site start runs 7.5 to 10 s instead of 8.6 to 9.3 s, since it continues past the energy plateau where SciPy stopped.
- **Batches.** `ground --batch` runs all Slater starts of a point as one `vmap` of the loop, for an accelerator. On this CPU it is slower than the starts in turn (72 s against 28 s for the three 24-site starts above), because the batch iterates until its slowest start stops and LAPACK gains nothing from the extra axis. It was not run on a GPU.
- **Exact reference.** On four threads `fock.ground_state` takes 0.5 to 0.8 s per row at 4 sites and 24 levels, and 6 s for the row at 6 sites, two electrons and 10 levels.

### Calibration from the source

The source fixes neither the mass nor the plotted units. The following choices were each tested against a printed number or a digitized panel, and the rejected alternatives are kept in [energies.csv](energies.csv):

| Quantity | Used here | Evidence | Rejected alternative |
|---|---|---|---|
| Trap parameter | $\beta=10^{\xi}$, $\omega_z=1$ | Fig. 1(b) axis, see above | natural logarithm |
| Mass | $2m=1$, so $\bar F_z=F_z$ | S3(a) slope; main-text phonon numbers | $m=1$ with half filling: $E/2N$ off by $-0.59$ to $-1.62$ at $\xi=3$ |
| Stiffness | $K=I+\beta L$ | S3(b) level: zero point alone is $\operatorname{tr}\sqrt K/2N$ | S13 as printed, $I+2\beta L$: $E/2N$ off by $+4.65$ |
| Exchange | $2/r^3$ on each directed pair, i.e. $H_s=\sum_{i<j}(\sigma^x_i\sigma^x_j+\sigma^y_i\sigma^y_j)/\lvert i-j\rvert^3$ | S3(a) at $F_z\le2.8$, S3(b) | $4/r^3$: off by $-0.12$ at $(\xi,F_z)=(-3,1.9)$ and by $-0.37$ at $\xi=3$ |
| Filling of S3 | $\nu=1/4$, 12 fermions on 48 sites | S3(a) at $F_z\ge2.9$ within one pixel | $\nu=1/2$, as above |
| Plotted energy | $E/2N$ **with** the zero point | S3(b) level near 10 | |
| Phonon numbers | $n_c=\sum_n\lvert\langle b_n\rangle\rvert^2/N$ with vacuum offset $1/2$ in $n_s$ | Panel $(0.6,-2.1)$ below | |
| Structure factor | S44 divided by four, using $n_i-1/2$ | Vertical scale of S5(b) | |

The calibration is a reading of the figures, not of the original code: mass, filling, exchange coefficient, stiffness and zero point were each chosen by comparing with the same S3 panels that the energy comparison below then uses. Agreement with those panels is therefore not an independent test of the choices fitted to them. Two residuals remain and were **not** tuned away; see the energy comparison.

### Limits and short chains

[limits.csv](limits.csv), six sites, $\xi=0$ (energies include the zero point):

| Limit | Fermions | Exact | Variational | Excess |
|---|---:|---:|---:|---:|
| $F_z=0$ | 1 | 1.6093810 | 1.6093810 | $-2\times10^{-15}$ |
| $F_z=0$ | 3 | $-1.7478772$ | $-1.7392417$ | $8.6\times10^{-3}$ |
| No exchange, $F_z=1.3$ | 3 | $-11.2680398$ | $-11.2680398$ | $-2\times10^{-14}$ |

One particle and the atomic limit are exact. Three uncoupled particles are not: a Slater determinant of Jordan–Wigner fermions is not an eigenstate of the long-range $XY$ chain, whose strings make the fermions interact. That $0.5\%$ gap is the error of the fermionic Gaussian alone.

[exact.csv](exact.csv) compares the lowest Slater start (five seeds at the full, half and zero polaron shift) with a truncated diagonalization in the normal-mode basis (the uniform mode decouples at fixed number; the reference is variational in the cutoff, and `truncation` is the change from the coarser cutoff):

| $N$, $N_e$ | $\xi$ | $F_z$ | Exact | Truncation | Variational excess | Distinct minima of the starts |
|---|---:|---:|---:|---:|---:|---:|
| 4, 2 | $-2$ | 0.4 | $-3.07573$ | $<10^{-14}$ | 0.0044 | 1 |
| 4, 2 | $-2$ | 0.8 | $-5.51835$ | $7\times10^{-12}$ | 0.0259 | 1 |
| 4, 2 | $-2$ | 1.2 | $-10.47285$ | $3\times10^{-5}$ | 0.0143 | 3 |
| 4, 2 | $-2$ | 1.6 | $-18.7875$ | **0.023** | 0.0011 | 5 |
| 4, 2 | 0 | 0.4 to 1.2 | | $<10^{-11}$ | 0.0034 to 0.0099 | 1 |
| 4, 2 | 0 | 1.6 | $-12.89225$ | $9\times10^{-7}$ | 0.0686 | 1 |
| 4, 2 | 2 | 0.4 to 1.6 | | $<10^{-12}$ | 0.0035 to 0.0036 | 1 |
| 6, 2 and 6, 3 | $-2$ | 0.8 | $-5.41530$, $-8.46408$ | $<10^{-5}$ | 0.046, 0.053 | 1 |
| 6, 2 and 6, 3 | 0 | 0.8 | $-2.91885$, $-5.97631$ | $<10^{-9}$ | 0.010, 0.009 | 1 |
| 6, 2 and 6, 3 | 2 | 0.8 | 28.97814, 25.90966 | $<10^{-12}$ | 0.004, 0.009 | 1 |

The excess is positive everywhere, as it must be. It is largest, about $0.5\%$ to $1\%$ of the energy, at intermediate coupling in the stiff chain, where the polaron is neither free nor localized. The row in bold is not converged in the cutoff (24 levels per mode), so its excess is a lower bound only. At the minima the largest gradient component is below $2\times10^{-6}$ and the largest projected imaginary-time velocity (S20–S23) below $2\times10^{-5}$.

**Pairing at fixed mean number.** The phonons attract: after the Lang–Firsov shift the energy contains $-4\bar F_z^2\,n^TK^{-1}n$, which is concave in the particle number, so a chemical potential alone does not hold the filling of a paired state (a first attempt ran from 2 to 8 particles). `solve.constrained` therefore uses an augmented Lagrangian with penalty $8\bar F_z^2+8$. [pairing.csv](pairing.csv), eight sites, paired search started from the lowest Slater state rotated by a random Majorana generator:

| $N_e$ | $\xi$ | $F_z$ | Slater | Paired | Gain | $\operatorname{Var}N$ | $4F_z^2\operatorname{Var}N/N$ | Largest $\lvert\langle\sigma^-_i\sigma^-_j\rangle\rvert$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 2 | 1.0 | 33.817594 | 33.817593 | $6\times10^{-7}$ | $4\times10^{-7}$ | $2\times10^{-7}$ | $4\times10^{-5}$ |
| 4 | 2 | 1.6 | 21.2901 | 20.6534 | 0.637 | 1.51 | 1.93 | $7\times10^{-9}$ |
| 2 | 2.1 | 1.6 | 45.4924 | 44.3814 | 1.111 | 1.78 | 2.28 | 0.0098 |
| 4 | $-2$ | 1.0 | $-15.368258$ | $-15.368258$ | $5\times10^{-11}$ | $3\times10^{-11}$ | $10^{-11}$ | $2\times10^{-7}$ |

Where a paired state wins, it does so in the soft chain and by spreading the particle number: the uniform mode gives $-4\bar F_z^2\operatorname{Var}N/N$ to **any** state of indefinite number, and the measured gain is smaller than that term. The pair amplitude itself stays small. This gain is a property of the grand-canonical family and has no counterpart in a calculation at fixed number, such as DMRG in a number sector; the two families are therefore reported separately everywhere below. In the stiff chain and at weak coupling the paired search returns the Slater state.

### Initial-state dependence and residuals at 48 sites

Each point starts from Slater frames `free` (lowest levels of the exchange matrix), `cdw` (every fourth site), `ps` (leftmost sites), `half` (alternate sites of one half, the polarized staggered texture) and, where listed, `random`, each with $\lambda$ at the full and at half of the polaron shift. [starts.csv](starts.csv) holds every start and [families.csv](families.csv) the lowest per point with the spread over starts.

| Points | Starts | L-BFGS converged | Median largest gradient | Largest |
|---|---:|---:|---:|---:|
| $\xi=-3$, $\nu=1/4$, $F_z=1.9$ to $3.5$ (and $4/r^3$) | 151 | 75% | $1.5\times10^{-7}$ | 0.67 |
| $\xi=3$, $\nu=1/4$, all calibrations | 46 | 93% | $2\times10^{-6}$ | $2\times10^{-5}$ |
| $\xi=-2.1$, $F_z=0.6$ and $1.5$ | 22 | 82% | $10^{-7}$ | $5\times10^{-5}$ |
| $\xi=-2.1$, $F_z=1.2$ | 11 | 18% | $2\times10^{-6}$ | $1.6\times10^{-5}$ |
| $\xi=2.1$, $F_z=1.6$ | 11 | 91% | $8\times10^{-7}$ | $6\times10^{-4}$ |
| $\xi=-2.4$, $\nu=1/2$, $F_z=2.1$ | 11 | 64% | $3\times10^{-7}$ | $1.5\times10^{-4}$ |
| $\xi=3$, $\nu=1/2$, 24 and 48 sites | 57 | 46% | $5\times10^{-6}$ to $2\times10^{-5}$ | 0.012 |
| $\xi=3$, $\nu=1/2$, 96 sites (6000 iterations) | 14 | 64% | $4\times10^{-6}$ | 0.008 |

"Converged" is the flag of SciPy L-BFGS-B at a requested gradient of $10^{-7}$ within 10,000 iterations; it is also set when the energy stops changing, so some converged rows have a larger gradient. 95% of the 323 starts end below $10^{-4}$. The largest gradient, 0.67, is one random start of the stiff chain that stopped in a failed line search.

- **Soft chain.** At $(1.6, 2.1)$ the ten Slater starts agree to $6\times10^{-4}$ in $E/2N$, and those with a gradient below $10^{-5}$ to $10^{-6}$. At $\xi=3$, $\nu=1/2$ the `free`, `cdw` and `ps` starts agree to $10^{-9}$ below the separation transition. The $\nu=1/4$ points of S3(b) were run from the `free` start **only**, so their start dependence is not tested.
- **Stiff chain** ($\xi\le-2.1$) at intermediate and strong coupling: the landscape is glassy. At $\xi=-3$ each coupling gives five to seven distinct energies (to $10^{-5}$) with a spread of 0.009 to 0.033 in $E/2N$; at $(1.5,-2.1)$ all ten starts differ, spread 0.039. Each localized arrangement of the particles is its own minimum. Starts at half of the polaron shift find lower states than starts at the full shift, which freeze immediately (15 to 30 iterations). The lowest state reported is the lowest **found**, and a lower one may exist.
- **Projected velocity.** In delocalized states the largest component of the imaginary-time right-hand side (S20–S23) is $10^{-5}$ to $10^{-3}$ at the minima. In localized states it is large or undefined (10 to $10^5$): the $\lambda$ equation divides by the density covariance, which is singular in a Fock state. There the chart gradient is the residual to read.

### Energies against Supplementary Fig. 3

The [published points](s3.csv) were digitized from the Fig. S3 images. One pixel is $0.00249$ in panel (a) and $0.00075$ in panel (b). Marker centers have an uncertainty of about one pixel. In some cases the NGS discs cover the DMRG crosses. The DMRG values below come from the paper. We did not run DMRG.

| $\xi$ | $F_z$ | Published NGS | Published DMRG | Slater | Slater − NGS | Paired, fixed $\langle N\rangle$ | Paired − NGS | $\operatorname{Var}N$ |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| $-3$ | 1.9 | $-1.5677$ | $-1.5786$ | $-1.5862$ | $-0.0185$ | $-1.5862$ | $-0.0185$ | $2.05\times10^{-6}$ |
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

All 17 stiff and 17 soft couplings are in [energies.csv](energies.csv). Three statements, in decreasing strength:

1. **Stiff, $F_z\ge2.9$: agreement within the digitization, after calibration on these points.** The phase-separated Slater state reproduces the published NGS energy to $\le0.001$, less than one pixel, at seven couplings. These seven points are the ones used to fix $2m=1$, $\nu=1/4$ and the zero point (see the calibration table), so the agreement shows that one consistent set of conventions exists, not that the energies are reproduced without adjustment.
2. **Stiff, $F_z\le2.8$: our energy is lower than both published curves.** The lowest state found is the polarized staggered texture (staggered order $-0.245$ to $-0.249$) and lies 0.008 to 0.018 below the published NGS, three to seven pixels, and 0.005 to 0.008 below the published DMRG, two to three pixels. The phase-separated start gives $-1.7494$ at $F_z=2.0$, **above** the published NGS ($-1.7620$), so the published state is neither of the two. A variational energy below a DMRG energy of the same Hamiltonian is possible only if that DMRG is not converged; a calibration difference of this size (0.4% of the energy; the exchange coefficient or its range) explains it as well. We cannot decide between these from the figure and did not adjust anything.
3. **Soft: an offset remains.** The Slater energy is 0.041 to 0.087 above the published NGS, growing with $F_z$. The paired state at fixed mean number is 0.027 to 0.038 above at all 17 couplings, with a slope that matches the published one, and its gain is again the number variance ($\operatorname{Var}N$ from 3 to 9.5 for 12 particles). The remaining 0.03 is 40 pixels and is **not explained**. It is 0.3% of an energy dominated by the zero point, $\operatorname{tr}\sqrt K/2N$, so a small difference in the mode spectrum (range or form of the Coulomb coupling) would produce it. The published DMRG lies 0.004 to 0.006 below the published NGS.

The independence of the paired minimum from its start was checked at 20 sites only (two noise amplitudes, same energy).

### Textures, phonons and structure factors against Fig. 3 and S4–S5

The reference numbers are the DMRG values printed in the main text for the four states of Fig. 3; they are DMRG, taken from the paper. Ours are from the lowest Slater state at $\nu=1/4$, 48 sites ([panels.csv](panels.csv)); $n_s$ includes the vacuum $1/2$.

| $(F_z,\xi)$ | $n_c$ DMRG | $n_c$ here | $n_s$ DMRG | $n_s$ here | State found | Starts agree? |
|---|---:|---:|---:|---:|---|---|
| $(1.6, 2.1)$ | 0.64 | 0.6401 | 0.51 | 0.5014 (paired: 0.5149) | uniform, Friedel oscillations at the ends | yes |
| $(0.6, -2.1)$ | 0.093 | 0.0936 | 0.52 | 0.5234 | weak period-4 density wave | yes, one minimum |
| $(1.2, -2.1)$ | 0.65 | **1.119** | 0.75 | **0.529** | localized period-4 wave with one defect | no, nine energies |
| $(1.5, -2.1)$ | 2.06 | 2.072 | 0.50 | 0.5007 | half the chain empty, the other half staggered | no, ten energies |

- The phonon numbers helped [set the mass convention](#calibration-from-the-source) and panel (b) set the vacuum offset. Three of the four pairs lie close to the printed values. In panel (d), for example, $n_c=2.0717$ versus $2.06$ in the paper.
- **Panel (c), $F_z=1.2$, $\xi=-2.1$.** The selected Slater state has $E/(2N)=-0.5489$, $n_c=1.119$ and $n_s=0.529$. The [paired search](starts.csv#L104) from this state ended at $E/(2N)=-0.5502$ with $\operatorname{Var}N=2.40\times10^{-14}$, $n_c=1.163$ and $n_s=0.505$. It records 2,854 iterations, a gradient of $2.55\times10^{-7}$ and `converged=False`. The archive gives no termination reason. Both solutions are more localized than the published DMRG state.
- **Fig. S5.** We calibrated the vertical scale with (b). In [the saved structure factors](s5_structure.nc), the two maxima in the displayed interval of (b) occur at $25\pi/48$ and $71\pi/48$ with height $0.298$. At $\pi/2$ and $3\pi/2$ the height is $0.274$. The largest peaks in (c) reach $0.698$ at $31\pi/48$ and $65\pi/48$. In (a) the staggered wave gives one main peak of height $11.68$ at $q=\pi$, whereas the paper shows three below $3$.
- **S4(a–d)** $\Pi_{ji}$ and **S4(e–h)** densities are drawn in [ground.pdf](ground.pdf) for visual comparison; no published values were digitized from them. Pairing correlations (S38–S40) are available as `ions.pair_correlations` and `ions.pair_order` and saved in each `.npz`, but were not compared with a published panel.

### Size sequence

The text quotes, at $\nu=1/2$ and $\xi=3$, a transition to phase separation near $F_z=4.5$ for 48 sites and near 2.6 for 96 sites. [sizes.csv](sizes.csv) compares the Slater energies reached from the `free`, `cdw` and `ps` starts:

| $N$ | $F_z$ | $E/2N$, `free` | $E/2N$, `ps` | `ps` − `free` | $n_c$, `ps` |
|---:|---:|---:|---:|---:|---:|
| 24 | 8 | $-21.6884$ | $-21.6712$ | $+0.0172$ | 64.08 |
| 24 | 10 | $-39.8962$ | $-39.8962$ | $-1.06\times10^{-9}$ | 100.18 |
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

At 48 sites the two branches cross between $F_z=4.5$ and $4.75$, giving a linear estimate of $4.62$. At 96 sites the interval is $2.6$ to $2.7$, giving $2.68$. The corresponding published values are $4.5$ and $2.6$. At 24 sites the difference is $0.0172$ at $F_z=8$. From $F_z=10$ through $16$ it fluctuates in sign with magnitude below $10^{-8}$. This scan leaves the crossing unresolved. These are Slater energies. We did not determine the paired-state crossing.

### Standalone 1-to-1 figures, Fig. 2 boundaries, and Fig. S6 domain-wall scaling

[compute_2108_figures.py](compute_2108_figures.py) · [compute_figS6_and_fig2.py](compute_figS6_and_fig2.py) · [plot_2108_figures.py](plot_2108_figures.py) · [s6_domain_wall.csv](s6_domain_wall.csv) · [fig2_starts.csv](fig2_starts.csv) · [fig2_points.csv](fig2_points.csv) · [fig2_boundaries.csv](fig2_boundaries.csv)

- **Bug fix in `solve.vacuum_root(H)`:** `vacuum_root` previously returned `(M * sqrt(sqrt(omega))) @ M.T`, which produced $\Gamma_{pp} = M \sqrt{\Omega} M^T$ instead of $M \Omega M^T$ (adding $+29.75$ per site initial error at $\xi = 3$). Fixing it to `(M * sqrt(omega)) @ M.T` cuts initial error by $>150\times$ in the soft limit.
- **Standalone 1-to-1 PDFs:** `fig1_2108_modes.pdf`, `fig2_2108_phase_diagram.pdf`, `fig3_2108_textures.pdf`, `figS1_2108_exchange.pdf`, `figS2_2108_couplings.pdf`, `figS3_2108_energies.pdf`, `figS4_2108_textures.pdf`, `figS5_2108_structure.pdf`, and `figS6_2108_domain_wall.pdf` match the published layouts of all nine figures of arXiv:2108.13730v2.
- **Fig. S6 domain-wall widths.** At $N=48$, $F_z=5$, the [arrow in (a)](plot_2108_figures.py#L481-L492) spans the 18-site interval from the first to the last site with $0.03<n_i<0.97$. This schematic threshold interval differs from the width in (b), $\sqrt{W_{z,\mathrm{S46}}}=9.51$ sites for the same [profile](s6_profile.nc) (`converged_profile=True`). Taking the square root is an inferred convention. Across all 34 points of `S6_POINTS` ($N=32,48,64,96$: $5,13,9,7$ points), [s6_domain_wall.csv](s6_domain_wall.csv) gives $\sqrt{W_{z,\mathrm{S46}}}=2.99,1.58,1.10,0.72$ at $F_z=8$ and $9.51,5.53,3.30$ at $F_z=5$ ($N=48,64,96$). All 34 points report SciPy `L-BFGS-B` `converged=True` in 28–128 iterations under `ftol=1e-11`, `gtol=1e-5`, but 33 of 34 stopped on `ftol` above `gtol=1e-5` and 19 of 34 exceed $10^{-4}$ (max $8.81\times10^{-4}$ at $N=96, F_z=10$).
- **Fig. 2 phase diagram at 48 ions.** [fig2_starts.csv](fig2_starts.csv) holds $4{,}248$ Slater starts (`gtol=1e-6`, cap $10{,}000$, extended to $17{,}000$ for $22$ `ps` starts via the prototype at `423cd181`): $3{,}755$ `converged`, $476$ `max_steps`, $17$ `line_search`. [fig2_points.csv](fig2_points.csv) tabulates all $672$ grid points ($21$ $\xi\in[-3,3]$, $16$ log-spaced $F_z\in[0.8,5.0]$, $\nu\in\{1/2,1/4\}$): $415/672$ complete ($224/336$ at $\nu=1/2$, $191/336$ at $\nu=1/4$), of which $397$ have a converged lowest start and $18$ do not ($17$ `max_steps` `ps:0.5` starts already PS at their lowest converged start, plus $\nu=1/2, \xi=3.0, F_z=5.000$ where both `ps` starts exhaust the line search at $4{,}635$ and $4{,}840$ steps, with total energy $E$ $6.397$ below the six converged uniform starts ($0.06664$ in $E/(2N)$)). [fig2_boundaries.csv](fig2_boundaries.csv) records $29$ adjacent complete label changes ($28/29$ converged at both endpoints): $16$ `uniform`–`PS` lines at $\nu=1/2$ ($7$ converged linear crossings) and $11$ `uniform`–`pCDW` plus $2$ `pCDW`–`PS` lines at $\nu=1/4$.

### Still out of scope

- **Thermodynamic extrapolation to $N = 400$.** Independent all-interval Pfaffians scale as $1.6N^5$ (~20 min per gradient at $N = 400$ without nested interior updates).
- **Finite temperature** (the thermal flows of the paper).
- **An independent DMRG.** It would need the displaced oscillators S9–S11, a phonon cutoff, and bond and sweep convergence with seeded and unseeded runs.
- **Second-order optimization or imaginary-time flow at 48 sites.** L-BFGS stopped at the iteration limit for many starts; those rows are marked `converged = False`.
