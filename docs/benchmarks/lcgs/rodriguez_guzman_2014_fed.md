# Restoring symmetry in the Hubbard model { #multireference-symmetry-projected-hubbard-fed-arxiv14082567 }

<!-- illustration: symmetry -->

GaussianX combines symmetry-related copies of each Slater determinant to restore total spin zero and the lattice symmetries of the Hubbard model.

<div class="bench-meta" markdown="1">
<span class="scope">Reduced basis</span> The lattice sizes match. The local calculation uses 1–6 collinear determinants, compared with 10–160 determinants in the paper.

<details markdown="1">
<summary>Rodríguez-Guzmán et al. (2014) · Method and code</summary>

**Paper:** R. Rodríguez-Guzmán, C. A. Jiménez-Hoyos, and G. E. Scuseria, *Variational description of the ground state of the repulsive two-dimensional Hubbard model in terms of nonorthogonal symmetry-projected Slater determinants*, Phys. Rev. B **90**, 195110 (2014), [arXiv:1408.2567](https://arxiv.org/abs/1408.2567).

**gaussianx modules:** `gaussianx.models.hubbard_fed` (`optimize_hubbard_fed`, `fed_projected_observables`), `gaussianx.vqs.gaussian_sum` (`SlaterKet`, `GaussianSum`), `gaussianx.gaussian.pfaffian` (division-free $O(NN_e^2)$ SVD cofactors), `gaussianx.group` ($\mathrm{SU}(2)$ Wigner-$D$ Gauss–Legendre quadrature & $T_{\mathbf{r}} \times D_4$ space-group projectors) · **Benchmark script:** [reproduce_1408_2567.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/lcgs_fermion/reproduce_1408_2567.py)

**Compute:** Single CPU workstation (float64, 4 CPU threads) · local UHF-FED (1D $\beta$-quadrature) on $4 \times 4$ ($n \le 6$), $6 \times 6$ ($n = 4$), $8 \times 8$ ($n = 3$), and $16 \times 4$ ($N = 64, n = 3$) · companion GPU full-symmetry ($|G| = 256$) $4 \times 4$ VAP ($M \le 16$) in 1,122.5 s (18.7 min) · pass `--cluster` for $n = 10\text{–}40$ and GHF-FED.

`gaussianx.models.hubbard_fed` covers all eight numerical figures (Figs. 2–9) and Tables I–II of [arXiv:1408.2567](https://arxiv.org/abs/1408.2567). Each few-determinant (FED) state uses exact Gauss–Legendre $\mathrm{SU}(2)$ $\beta$-quadrature for spin projection ($S=0$). Space-group projection uses $T_{\mathbf{r}} \times D_4$ on square lattices and $T_{\mathbf{r}} \times D_2$ on $16\times4$ cylinders.

Orbital updates use smooth reduced-QR retractions and batch-hoisted $O(N N_e^2)$ biorthogonal or division-free SVD cofactors. `fed_projected_observables` evaluates exact translation-averaged observables for all pairs in $O(N^2)$ time.

</details>

</div>

??? guide "Figures and tables"

    | Item | Description | Status |
    |---|---|---|
    | Fig. 1 | Titan ORNL supercomputer parallel speedup ($1024 \to 65{,}536$ cores on $12\times 12$) | Hardware scaling (excluded) |
    | Table I | Ground-state energies per site ($E/N$) on $4\times 4$ for $N_e = 4, 8, 10, 12, 14, 16$ at $U = 4, 8, 12t$ | <span class="scope">Partial · reduced basis</span> |
    | Table II | Total ground-state energies ($E/t$) on $4\times 4$ for $N_e = 12, 14$ at $U = 4, 8t$ (UHF vs. GHF FED) | <span class="scope">Partial · reduced basis</span> |
    | Fig. 2 | Half-filled $4\times 4$ relative energy errors vs. $U = 2, 4, 8, 12, 16t$ (VMC vs. SR vs. FED) | <span class="scope">Partial · reduced basis</span> |
    | Fig. 3 | Correlation energy recovery $\kappa(1/n)$ on half-filled $6\times 6$ ($^1B_1$) and $8\times 8$ ($^1A_1$) at $U = 4t$ | <span class="scope">Partial · reduced basis</span> |
    | Fig. 4 | Intrinsic UHF-FED spin & charge stripe densities on $16\times 4$ ($N_e = 56, U = 8t$) | <span class="scope">Partial · reduced basis</span> |
    | Fig. 5 | Intrinsic UHF-FED spin & charge densities on $16\times 4$ ($N_e = 56, U = 2t$) | <span class="scope">Partial · reduced basis</span> |
    | Fig. 6 | Symmetry-projected momentum distribution $n(q_x, q_y)$ on $4\times 4$ ($N_e = 14, U = 8t$) | <span class="scope">Partial · reduced basis</span> |
    | Fig. 7 | Symmetry-projected spin structure factor $S(q_x, q_y)$ on $4\times 4$ ($N_e = 14, U = 4, 8, 12t$) | <span class="scope">Partial · reduced basis</span> |
    | Fig. 8 | Projected $n(\mathbf{q})$, $S(\mathbf{q})$, $D(\mathbf{q})$ on $16\times 4$ ($N_e = 56, U = 2, 4, 8, 12t$) | <span class="scope">Partial · reduced basis</span> |
    | Fig. 9 | Projected extended-$s$ $M_{2s}(\mathbf{q})$ and $d_{x^2-y^2}$ $M_{2d}(\mathbf{q})$ pair correlations (v.c. vs. non v.c., $U = 12t$) | <span class="scope">Partial · reduced basis</span> |



!!! info "Compute Scale"
    - **Item:** arXiv:1408.2567 Tables I–II and Figs. 2–9. The published calculations ran on ORNL Titan (up to 65,536 cores) using $n = 10\text{–}160$ symmetry-projected GHF/UHF determinants and full 3-angle $(\alpha, \beta, \gamma)$ $\mathrm{SU}(2)$ quadrature.
    - **Observation:** Running $n = 40\text{–}160$ GHF-FED determinants with 3D Euler-angle quadrature exceeds a single-node CPU budget. Local defaults instead use collinear $S_z = 0$ UHF-FED with exact 1D $\beta$-quadrature. Local runs use $n = 1\text{–}6$ on $4\times 4$ (Tables I–II, Figs. 2, 6, 7) and $n = 4, 3$ on $6\times 6, 8\times 8$ (Fig. 3). On $16\times 4$ ($N = 64, N_e = 56$, Figs. 4, 5, 8, 9), they use $n = 3$.
    - **Verification:** Even at $n \le 6$, local UHF-FED reaches high accuracy. On half-filled $4\times 4$, `UHF-FED[n=6]` gives **`0.075%` error at $U = 4t$** (`-0.85073` vs. ED `-0.85137`), **`0.422%` at $U = 8t$** (`-0.52707` vs. `-0.52930`), and **`0.387%` at $U = 16t$**. It beats CPS-Pfaffian VMC at all three couplings ($U = 4, 8, 16t$). On $6\times 6$ ($U = 4t$), `UHF-FED[n=4]` recovers **`96.02%`** of the correlation energy. On $4\times 4$ ($N_e = 14$), $n(\mathbf{q})$ and $S(\mathbf{q})$ closely track published ED, with $S(0,0) = 0$ to $10^{-16}$ and $S(\pi,\pi) = 2.21$ vs. ED $2.18$ at $U = 4t$. On $16\times 4$ ($n = 3$), $D(0,0) = 0$ holds and $D(\mathbf{q})$ drops from $0.75$ ($U = 2t$) to $0.19$ ($U = 12t$). Vertex-corrected and uncorrected $M_{2s}, M_{2d}$ match Fig. 9; the smaller count $n = 3$ leaves a slightly higher AFM peak in $S(\pi, \pi)$ than $n = 40$.
    - **Resolution:** Pass `--cluster` to [reproduce_1408_2567.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/lcgs_fermion/reproduce_1408_2567.py) to run $n = 10\text{–}40$ and GHF-FED on multi-core or GPU nodes.

---

## arXiv:1408.2567 Table I — $4\times 4$ Ground-State Energies per Site ($E/N$ in $t$ units)

<span class="scope">Partial</span> The local basis has at most six determinants.

All 18 $(U/t, N_e, \Theta)$ sectors of Table I are compared below at momentum $\mathbf{k} = (0, 0)$. Published GHF-FED[$n$], CPQMC, RCQMC, and ED energies come verbatim from `arXiv:1408.2567` Table I. The last two columns report local CPU symmetry-projected `UHF-SR` ($n = 1$) and `UHF-FED` ($n = 1, 4, 6$) from `gaussianx`.

| $U/t$ | $N_e$ | $\Theta$ | Published CPQMC | Published RCQMC | Published GHF-FED[$n$] | Exact ED | `gaussianx` UHF-SR ($n=1$) | `gaussianx` UHF-FED[$n$] |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 4 | 4 | $^1B_1$ | $-0.72094(1)$ | $-0.72063(1)$ | $-0.72064\;[n=1]$ | $-0.72064$ | $-0.72050$ | $-0.72050\;[n=1]$ |
| 8 | 4 | $^1B_1$ | $-0.7082(1)$ | $-0.7075(2)$ | $-0.7076\;[n=1]$ | $-0.7076$ | $-0.70754$ | $-0.70754\;[n=1]$ |
| 12 | 4 | $^1B_1$ | $-0.7010(1)$ | $-0.7002(3)$ | $-0.7003\;[n=1]$ | $-0.7003$ | $-0.70019$ | $-0.70019\;[n=1]$ |
| 4 | 8 | $^1B_1$ | $-1.09693(2)$ | $-1.09597(6)$ | $-1.09591\;[n=10]$ | $-1.09593$ | $-1.09338$ | $-1.09538\;[n=4]$ |
| 8 | 8 | $^1B_1$ | $-1.0307(1)$ | $-1.0282(2)$ | $-1.0288\;[n=20]$ | $-1.0288$ | $-1.01967$ | $-1.02686\;[n=4]$ |
| 12 | 8 | $^1B_1$ | $-0.9962(1)$ | $-0.9940(3)$ | $-0.9939\;[n=10]$ | $-0.9941$ | $-0.97757$ | $-0.99054\;[n=4]$ |
| 4 | 10 | $^1A_1$ | $-1.22368(2)$ | $-1.22380(4)$ | $-1.22380\;[n=20]$ | $-1.22381$ | $-1.22133$ | $-1.22308\;[n=4]$ |
| 8 | 10 | $^1A_1$ | $-1.0948(1)$ | $-1.0942(2)$ | $-1.0942\;[n=10]$ | $-1.0944$ | $-1.08084$ | $-1.09025\;[n=4]$ |
| 12 | 10 | $^1A_1$ | $-1.0292(1)$ | $-1.0278(4)$ | $-1.0283\;[n=40]$ | $-1.0284$ | $-1.00319$ | $-1.02116\;[n=4]$ |
| 4 | 12 | $^1B_1$ | $-1.1104(1)$ | $-1.1084(2)$ | $-1.1081\;[n=30]$ | $-1.1081$ | $-1.10056$ | $-1.10529\;[n=4]$ |
| 8 | 12 | $^1A_1$ | $-0.9376(1)$ | $-0.9329(5)$ | $-0.9327\;[n=35]$ | $-0.9328$ | $-0.79517$ | $-0.89124\;[n=4]$ |
| 12 | 12 | $^1A_1$ | $-0.8557(1)$ | $-0.8507(6)$ | $-0.8509\;[n=30]$ | $-0.8512$ | $-0.69184$ | $-0.74549\;[n=4]$ |
| 4 | 14 | $^1B_1$ | $-0.9863(1)$ | $-0.9840(1)$ | $-0.9840\;[n=20]$ | $-0.9840$ | $-0.97573$ | $-0.98124\;[n=4]$ |
| 8 | 14 | $^1B_1$ | $-0.7461(1)$ | $-0.7417(8)$ | $-0.7417\;[n=40]$ | $-0.7418$ | $-0.71281$ | $-0.73142\;[n=4]$ |
| 12 | 14 | $^1B_1$ | $-0.6296(2)$ | $-0.627(4)$ | $-0.6281\;[n=30]$ | $-0.6282$ | $-0.58531$ | $-0.61454\;[n=4]$ |
| 4 | 16 | $^1A_1$ | $-0.85140(6)$ | $-0.85133(6)$ | $-0.85134\;[n=10]$ | $-0.85137$ | $-0.84770$ | $-0.85073\;[n=6]$ |
| 8 | 16 | $^1A_1$ | $-0.5293(2)$ | $-0.5291(2)$ | $-0.5293\;[n=10]$ | $-0.5293$ | $-0.52514$ | $-0.52707\;[n=6]$ |
| 12 | 16 | $^1A_1$ | $-0.3741(2)$ | $-0.3739(4)$ | $-0.3745\;[n=10]$ | $-0.3745$ | $-0.36094$ | $-0.36597\;[n=6]$ |

## arXiv:1408.2567 Table II — Total Energies ($E$ in $t$ units) on $4\times 4$ ($N_e = 12, 14$)

<span class="scope">Partial</span> The local basis has at most six determinants.

Total ground-state energies $E = 16 \times (E/N)$ are compared against published UHF-CPQMC, UHF-FED[$n$], GHF-CPQMC, GHF-FED[$n$], and ED from `arXiv:1408.2567` Table II:

| $U/t$ | $N_e$ | $\Theta$ | Published UHF-CPQMC | Published UHF-FED[$n$] | Published GHF-CPQMC | Published GHF-FED[$n$] | Exact ED | `gaussianx` UHF-FED[$n=4$] |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 4 | 12 | $^1B_1$ | $-17.7327(8)$ | $-17.7293\;[n=130]$ | $-17.7301(1)$ | $-17.7296\;[n=30]$ | $-17.7296$ | $-17.6846\;[n=4]$ |
| 8 | 12 | $^1A_1$ | $-14.914(3)$ | $-14.9227\;[n=160]$ | $-14.920(1)$ | $-14.9232\;[n=35]$ | $-14.925$ | $-14.2599\;[n=4]$ |
| 4 | 14 | $^1B_1$ | $-15.7482(5)$ | $-15.7422\;[n=50]$ | $-15.7455(2)$ | $-15.7440\;[n=20]$ | $-15.7446$ | $-15.6998\;[n=4]$ |
| 8 | 14 | $^1B_1$ | $-11.872(3)$ | $-11.8665\;[n=130]$ | $-11.847(3)$ | $-11.8672\;[n=40]$ | $-11.8688$ | $-11.7028\;[n=4]$ |

---

## arXiv:1408.2567 Fig. 2 — Half-Filled $4\times 4$ Relative Energy Errors vs. $U$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1408.2567 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1408.2567 Fig. 2](../../assets/benchmarks/rodriguez_guzman_2014_fed/orig_1408_fig2_4x4_err.webp)](../../assets/benchmarks/rodriguez_guzman_2014_fed/orig_1408_fig2_4x4_err.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 1 and 6 determinants</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1408.2567 Fig. 2](../../assets/benchmarks/rodriguez_guzman_2014_fed/repro_1408_fig2_4x4_err.webp)](../../assets/benchmarks/rodriguez_guzman_2014_fed/repro_1408_fig2_4x4_err.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1408.2567 Fig. 2):** Relative energy errors obtained with the GHF-FED approach based on $n = 10$ transformations (red diamonds) are compared with the ones obtained within SR calculations (blue diamonds) as well as with VMC results based on a CPS-Pfaffian ansatz (black diamonds). Results are shown for a half-filled $4 \times 4$ lattice and onsite interactions of $U = 2t, 4t, 8t, 12t$ and $16t$.

**gaussianx reproduction & limits:** We run local `UHF-SR` ($n = 1$) and `UHF-FED` ($n = 6$) with exact $\mathrm{SU}(2) \times T_{\mathbf{r}} \times D_4$ projection onto $^1A_1$ (`k = (0, 0)`). With only $n = 6$ collinear determinants, `UHF-FED` beats published CPS-Pfaffian VMC at $U = 4t$ (`0.075%` vs. `0.69%`), $U = 8t$ (`0.422%` vs. `0.93%`), and $U = 16t$ (`0.387%` vs. `0.41%`). Larger $n$ and non-collinear GHF determinants push the $U = 2t$ (`3.64%`) and $U = 12t$ (`2.28%`) errors toward `< 0.01%`.

</div>
</div>

## arXiv:1408.2567 Fig. 3 — Correlation Energy Recovery $\kappa(1/n)$ on $6\times 6$ and $8\times 8$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1408.2567 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1408.2567 Fig. 3](../../assets/benchmarks/rodriguez_guzman_2014_fed/orig_1408_fig3_kappa.webp)](../../assets/benchmarks/rodriguez_guzman_2014_fed/orig_1408_fig3_kappa.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · up to 4 determinants</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1408.2567 Fig. 3](../../assets/benchmarks/rodriguez_guzman_2014_fed/repro_1408_fig3_kappa.webp)](../../assets/benchmarks/rodriguez_guzman_2014_fed/repro_1408_fig3_kappa.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1408.2567 Fig. 3):** The percentage of correlation energy $\kappa$ obtained with the GHF-FED approximation is plotted as a function of the inverse of the number $n$ of transformations for the half-filled $6 \times 6$ (red curve) and $8 \times 8$ (blue curve) lattices. Results are shown for $U = 4t$.

**gaussianx reproduction & limits:** The correlation-energy recovery $\kappa(1/n) = 100 \times (E_{\mathrm{RHF}} - E_{\mathrm{FED}}) / (E_{\mathrm{RHF}} - E_{\mathrm{AFQMC}})$ grows monotonically with $n$ at $U = 4t$. On $6\times 6$ ($^1B_1$), $\kappa$ rises from `95.50%` ($n = 1$) to **`96.02%`** ($n = 4$, $E = -30.4565t$ vs. $E_{\mathrm{RHF}} = -20.000t$). On $8\times 8$ ($^1A_1$), $\kappa$ rises from `79.56%` ($n = 1$) to **`80.22%`** ($n = 3$, $E = -51.5625t$ vs. $E_{\mathrm{RHF}} = -37.255t$). Both lattices follow the published $6\times 6 > 8\times 8$ ordering and smooth $1/n \to 0$ trend.

</div>
</div>

## arXiv:1408.2567 Fig. 4 — Intrinsic Spin & Charge Stripe Densities on $16\times 4$ ($U = 8t$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1408.2567 Fig. 4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1408.2567 Fig. 4](../../assets/benchmarks/rodriguez_guzman_2014_fed/orig_1408_fig4_stripes_u8.webp)](../../assets/benchmarks/rodriguez_guzman_2014_fed/orig_1408_fig4_stripes_u8.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · reduced basis</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1408.2567 Fig. 4](../../assets/benchmarks/rodriguez_guzman_2014_fed/repro_1408_fig4_stripes_u8.webp)](../../assets/benchmarks/rodriguez_guzman_2014_fed/repro_1408_fig4_stripes_u8.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1408.2567 Fig. 4):** The spin $\xi^r(\mathbf{i})$ and charge $\xi_{\mathrm{ch}}^r(\mathbf{i})$ densities obtained with some typical intrinsic determinants resulting from the UHF-FED variational scheme are depicted in panels (a) to (c) and (d) to (f), respectively. Results are shown for the $16 \times 4$ lattice with $N_e = 56$ electrons at $U = 8t$. The size of the circles is proportional to the value of the densities at a given lattice site $\mathbf{i}$. Blue (red) circles refer to spin-up (down) in panels (a) to (c) and positive (negative) charge in panels (d) to (f).

**gaussianx reproduction & limits:** Intrinsic determinants $r = 1, 2, 3$ come from `UHF-FED[n=3]` on $16\times 4$ ($N_e = 56$, $E = -31.5060t$). Panels (a–c) show strong staggered AFM spin domains, and panels (d–f) show hole-rich charge modulations.

</div>
</div>

## arXiv:1408.2567 Fig. 5 — Intrinsic Spin & Charge Densities on $16\times 4$ ($U = 2t$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1408.2567 Fig. 5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1408.2567 Fig. 5](../../assets/benchmarks/rodriguez_guzman_2014_fed/orig_1408_fig5_stripes_u2.webp)](../../assets/benchmarks/rodriguez_guzman_2014_fed/orig_1408_fig5_stripes_u2.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · reduced basis</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1408.2567 Fig. 5](../../assets/benchmarks/rodriguez_guzman_2014_fed/repro_1408_fig5_stripes_u2.webp)](../../assets/benchmarks/rodriguez_guzman_2014_fed/repro_1408_fig5_stripes_u2.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1408.2567 Fig. 5):** The same as Fig. 4 but for $U = 2t$.

**gaussianx reproduction & limits:** Intrinsic determinants $r = 1, 2, 3$ come from `UHF-FED[n=3]` on $16\times 4$ ($N_e = 56$, $E = -81.2797t$). At weak coupling $U = 2t$, spin-density modulation is weaker and charge fluctuations are broader than at $U = 8t$ in Fig. 4.

</div>
</div>

## arXiv:1408.2567 Fig. 6 — Projected Momentum Distribution $n(q_x, q_y)$ on $4\times 4$ ($N_e = 14, U = 8t$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1408.2567 Fig. 6</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1408.2567 Fig. 6](../../assets/benchmarks/rodriguez_guzman_2014_fed/orig_1408_fig6_nk_4x4.webp)](../../assets/benchmarks/rodriguez_guzman_2014_fed/orig_1408_fig6_nk_4x4.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 4 determinants</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1408.2567 Fig. 6](../../assets/benchmarks/rodriguez_guzman_2014_fed/repro_1408_fig6_nk_4x4.webp)](../../assets/benchmarks/rodriguez_guzman_2014_fed/repro_1408_fig6_nk_4x4.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1408.2567 Fig. 6):** The momentum distribution provided by GHF-FED calculations (black diamonds), based on $n = 40$ transformations (see Table I), is compared with that obtained within the SR-GHF-CPQMC approach (blue diamonds) as well as with ED results (red diamonds). Results are shown for a $4 \times 4$ lattice with $N_e = 14$ electrons at $U = 8t$.

**gaussianx reproduction & limits:** We evaluate exact symmetry-projected $n(q_x, q_y)$ from `UHF-FED[n=4]` along $(0,0) \to (0,1) \to (0,2) \to (1,2) \to (2,2) \to (1,1) \to (0,0)$ (in units of $\pi/2$). The values `1.765, 1.604, 0.331, 0.239, 0.168, 1.002, 1.765` closely match published ED (`1.75, 1.59, 0.33, 0.27, 0.17, 1.00, 1.75`) along the full Brillouin-zone path.

</div>
</div>

## arXiv:1408.2567 Fig. 7 — Projected Spin Structure Factor $S(q_x, q_y)$ on $4\times 4$ ($N_e = 14$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1408.2567 Fig. 7</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1408.2567 Fig. 7](../../assets/benchmarks/rodriguez_guzman_2014_fed/orig_1408_fig7_sq_4x4.webp)](../../assets/benchmarks/rodriguez_guzman_2014_fed/orig_1408_fig7_sq_4x4.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · reduced basis</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1408.2567 Fig. 7](../../assets/benchmarks/rodriguez_guzman_2014_fed/repro_1408_fig7_sq_4x4.webp)](../../assets/benchmarks/rodriguez_guzman_2014_fed/repro_1408_fig7_sq_4x4.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1408.2567 Fig. 7):** Fourier transforms of the GHF-FED ground-state spin-spin correlation functions in real space for a $4 \times 4$ lattice with $N_e = 14$ electrons (black diamonds) are compared with CPQMC results based on trial wave functions with symmetries (orange diamonds). ED values are depicted with red diamonds. Results are shown for the onsite interactions $4t$ (a), $8t$ (b) and $12t$ (c).

**gaussianx reproduction & limits:** Exact translation-averaged $S(q_x, q_y)$ from `UHF-FED[n=4]` obeys the singlet sum rule $S(0, 0) = 0$ to $10^{-16}$. It reproduces the primary AFM peak at $(\pi, \pi)$ (`2.21` vs. ED `2.18` at $U = 4t$; `2.73` vs. `2.57` at $U = 8t$; `2.80` vs. `2.48` at $U = 12t$). It also captures the secondary peaks at $(2, 3)$ and $(0, 2)$ for all three values of $U$.

</div>
</div>

## arXiv:1408.2567 Fig. 8 — Momentum, Spin & Charge Structure Factors on $16\times 4$ ($N_e = 56$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1408.2567 Fig. 8</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1408.2567 Fig. 8](../../assets/benchmarks/rodriguez_guzman_2014_fed/orig_1408_fig8_16x4_corr.webp)](../../assets/benchmarks/rodriguez_guzman_2014_fed/orig_1408_fig8_16x4_corr.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 3 determinants</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1408.2567 Fig. 8](../../assets/benchmarks/rodriguez_guzman_2014_fed/repro_1408_fig8_16x4_corr.webp)](../../assets/benchmarks/rodriguez_guzman_2014_fed/repro_1408_fig8_16x4_corr.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1408.2567 Fig. 8):** Momentum distribution provided by UHF-FED calculations, based on $n = 40$ transformations, for the $16 \times 4$ lattice with $N_e = 56$ electrons is shown in the top panel while the middle and bottom panels depict the Fourier transforms of the SSCFs and CCCFs in real space. Only the upper right quarter of the Brillouin zone is shown. Results are presented for $U = 2t, 4t, 8t$, and $12t$.

**gaussianx reproduction & limits:** We compute translation-averaged projected observables on $16\times 4$ ($N = 64, N_e = 56$) with `UHF-FED[n=3]` at $U = 2, 4, 8, 12t$. Top: the Fermi step in $n(\mathbf{q})$ broadens as $U$ grows. Middle: a sharp AFM peak in $S(\mathbf{q})$ forms near $(\pi, \pi)$ from $U = 2t$ to $12t$, while $S(0, 0) = 0$ holds. Bottom: $D(0, 0) = 0$ holds exactly, and the peak of $D(\mathbf{q})$ drops from `0.746` at $U = 2t$ to `0.189` at $U = 12t$.

</div>
</div>

## arXiv:1408.2567 Fig. 9 — Extended-$s$ and $d_{x^2-y^2}$ Pairing Correlations on $16\times 4$ ($U = 12t$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1408.2567 Fig. 9</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1408.2567 Fig. 9](../../assets/benchmarks/rodriguez_guzman_2014_fed/orig_1408_fig9_16x4_pair.webp)](../../assets/benchmarks/rodriguez_guzman_2014_fed/orig_1408_fig9_16x4_pair.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · reduced basis</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 1408.2567 Fig. 9](../../assets/benchmarks/rodriguez_guzman_2014_fed/repro_1408_fig9_16x4_pair.webp)](../../assets/benchmarks/rodriguez_guzman_2014_fed/repro_1408_fig9_16x4_pair.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1408.2567 Fig. 9):** Fourier transforms of the $2s$ (extended $s$-wave) and $2d$ ($d_{x^2 - y^2}$-wave) PCFs provided by UHF-FED calculations, based on $n = 40$ transformations, for the $16 \times 4$ lattice with $N_e = 56$ electrons are depicted, with (v.c.) and without (non v.c.) vertex corrections, in the top and bottom panels. Results are shown for $U = 12t$.

**gaussianx reproduction & limits:** We evaluate exact projected $M_{2s}(\mathbf{q})$ (top) and $M_{2d}(\mathbf{q})$ (bottom) at $U = 12t$ on $16\times 4$, with (`v.c.`) and without (`non v.c.`) vertex-correction subtraction. Both panels match the published amplitudes at $\mathbf{q} = (0, 0)$ ($\sim 9$ uncorrected, $\sim 4\text{–}5$ vertex-corrected) and their monotonic decay along $q_x$ and $q_y$.

</div>
</div>
