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

For real number-conserving Gaussian $C_{ij}=\langle c_i^\dagger c_j\rangle$, expand the parity product over the **strict** interior I. Wick minors sum to the determinant with first row $(C_{ij},C_{iI})$ and remaining rows $(-2C_{Ij},1-2C_{II})$. All directed six-site insertions agreed with an independent full-space counting determinant to 4.9e−17. At zero parity the three-site Slater example gives 1/4 and the mixed example gives 0.06 with derivative 0.30. This does not certify derivatives at every singular bordered matrix. No Pfaffian is used.

The module supplies frozen observables, **not optimized phases**. Main Eq. 7 is $2Π^T/\sqrt{2m}$ from S41. S43 requires subtracting half per mode for zero vacuum fluctuations. Adjacent pairs cancel JW strings, so main Eq. 6 uses a dressed two-by-two minor, not anomalous S38. S44 returns the real part; S46 needs a supplied wall center.

Remaining: paired NGS strings S32–40 (including S39 orientation), constrained ground-state and thermal flows, size convergence up to 400 sites, Fig. 2 boundaries and S3 energies. At quarter filling compare S4 NGS to **independent** main Fig. 3 DMRG at (Fz, ξ) = (1.6, 2.1), (0.6, −2.1), (1.2, −2.1), (1.5, −2.1). DMRG needs displaced S9–11, phonon cutoff, bond and sweep convergence, seeded and unseeded runs. S5 structure peaks, S45 staggered phonons and S6 wall widths need converged states.
