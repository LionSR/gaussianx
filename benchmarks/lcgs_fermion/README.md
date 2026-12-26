# Lattice fermions with sums and mixtures of Slater determinants

Three scripts compute ground states and thermal states of small fermion lattices with a few Slater determinants:

- [run_fermion_lcgs.py](run_fermion_lcgs.py): sums and mixtures of up to 16 determinants on clusters with exact reference energies (section 1). The page [Gaussian superpositions and mixtures](../../docs/benchmarks/lcgs/gaussian_superpositions.yml) describes these results.
- [reproduce_2611_19313.py](reproduce_2611_19313.py): Figs. 1–14 of E. Cruz, J. I. Cirac and D. S. Wild, `arXiv:2611.19313` (section 2).
- [reproduce_1408_2567.py](reproduce_1408_2567.py): Figs. 2–9 and Tables I and II of R. Rodríguez-Guzmán, C. A. Jiménez-Hoyos and G. E. Scuseria, `arXiv:1408.2567`, Phys. Rev. B **90**, 195110 (2014) (section 3).

Finished calculations are kept in `runs/`, so a repeated command only computes what is missing. `--stage collect` writes the tables or data files and draws the figures, and `--stage plot` draws the figures from the stored files.

## 1. Clusters with exact reference energies

```sh
# All calculations (about 19 hours in total, divided among the workers), then the tables and the figure
.venv/bin/python benchmarks/lcgs_fermion/run_fermion_lcgs.py --workers 4
.venv/bin/python benchmarks/lcgs_fermion/run_fermion_lcgs.py --stage collect
```

The models are the $t$–$V$ ring with $L = 8$ and $10$ sites and the Hubbard model on $2 \times 4$ and $4 \times 4$ sites, both with periodic boundaries at half filling and with $t = 1$:

$$
H_{tV} = -t \sum_i \left(c_i^\dagger c_{i+1} + c_{i+1}^\dagger c_i\right) + V \sum_i n_i n_{i+1},
\qquad
H_U = -t \sum_{\langle i, j\rangle, \sigma} \left(c_{i\sigma}^\dagger c_{j\sigma} + c_{j\sigma}^\dagger c_{i\sigma}\right)
+ U \sum_i n_{i\downarrow} n_{i\uparrow}.
$$

The interactions $V/t = 1.5$ and $2.5$ lie on the two sides of the transition of the infinite chain at $V/t = 2$, between a Luttinger liquid and a charge density wave. On $2 \times 4$ sites the two neighbors along the short axis are the same site, and their bond counts once.

| Table | States |
|---|---|
| [tv_ground_state.csv](tv_ground_state.csv) | ground state of the ring as a sum of $M = 1, 2, 4, 8$ determinants |
| [hubbard_2d.csv](hubbard_2d.csv) | the same for the Hubbard model with $U/t = 4$ and $8$, without a projection and projected onto momentum zero |
| [hubbard4x4_fed.csv](hubbard4x4_fed.csv) | up to 16 determinants on $4 \times 4$ sites, projected onto momentum zero, the representation $A_1$ of the point group and spin zero |
| [tv_thermal.csv](tv_thermal.csv) | mixtures of $M = 1, 2, 4, 8$ determinants on the ring with $L = 8$, $V/t = 1.5$ at six temperatures |

- **Sums**, `minimize_gaussian_sum` and `minimize_projected_gaussian_sum`: the coefficients and the orbitals of all determinants are minimized together. Starting from one determinant, the number is doubled three times. The new determinants are rotated copies of the old ones. They are minimized one after the other before the joint minimization, or not at all. Each way runs with three seeds, and the lowest of the six results is minimized further. `n_starts`, `n_converged` and `start_spread` describe the six results, `converged` and `residual` the final one.
- **Projection onto all symmetries**, `models.hubbard_fed.greedy_fed_hubbard`: the determinants are added one after the other, and the earlier ones stay fixed (section 3). The table keeps the lowest of three starts for each $M$.
- **Mixtures**, `minimize_gaussian_mixture`: the von Neumann (`vn`) or the Rényi-2 (`renyi2`) free energy of $\rho = \sum_a p_a |\phi_a\rangle\langle\phi_a|$ is minimized from eight starts near the lowest states of the hopping. The entropy of a mixture is at most $\ln M$. `F_rank_M_ED` is the lowest von Neumann free energy of all states of rank $M$, `F_ED` that of the Gibbs state, and `F_2_opt_ED` the lowest Rényi-2 free energy, which another state has.
- **Variance of the energy**, `operator.contraction.energy_variance`: Wick contractions give $\langle H^2\rangle - \langle H\rangle^2$ without a Fock basis, also for orthogonal determinants.

All energies and variances in the tables are per site. The exact energies come from `gaussianx.ed`.

### Stored results and present code

The stored tables come from an earlier version of the script, which used other starts, and are kept because the benchmark pages quote them. The present code gives:

- **Mixtures:** the same free energies within $6 \times 10^{-9}$ per site.
- **Rings:** the same energies, except that those for $L = 10$ and $M = 8$ are lower by up to $6 \times 10^{-7}$ per site.
- **Hubbard model:** lower energies at 10 of 32 points, by up to $2.0 \times 10^{-3}$ per site, and a higher one at one point, by $3.8 \times 10^{-4}$. Both extremes are on $2 \times 4$ sites with $U/t = 8$ and the projection ($M = 8$ and $4$). For $M = 2$ and $4$ the minimization does not converge there: the energy still decreases when the determinants become linearly dependent and their coefficients diverge.
- **Projection onto all symmetries:** the same energies for one determinant and lower ones for 2 to 16, by up to $2.0 \times 10^{-4}$ per site.

The stored tables also contain the rounded exact energies $-0.85137$ and $-0.52931$ for $4 \times 4$ sites instead of $-0.851366$ and $-0.529305$.

## 2. Figures of `arXiv:2611.19313`

[reproduce_2611_19313.py](reproduce_2611_19313.py) computes Figs. 1–14 of E. Cruz, J. I. Cirac and D. S. Wild: spinless fermions at half filling on the periodic $L \times L$ lattice with the hopping $J = 1$ and the interaction $V \sum_{\langle i, j\rangle} (n_i - \tfrac{1}{2})(n_j - \tfrac{1}{2})$ for $V = 1$ and $2$. The results are in `data_2611/`, and [figures_2611.py](figures_2611.py) draws them.

```sh
# All calculations (about 3 hours in total, divided among the workers), then the data files and the figures
.venv/bin/python benchmarks/lcgs_fermion/reproduce_2611_19313.py --workers 4
.venv/bin/python benchmarks/lcgs_fermion/reproduce_2611_19313.py --stage collect
```

The methods are in `gaussianx.models.tv_beyond_mf`:

- **Determinants with a small variance of the energy** (Figs. 1 and 2), `minimize_variance`: the variance is minimized at a fixed mean energy. The starts are random determinants after an evolution in imaginary time.
- **Superpositions along a trajectory** (Figs. 3, 4 and 8–10), `tdvp_real_time_orbitals` and `select_krylov_orbitals`: a determinant evolves in real time, and the variance is minimized in the space of the determinants that it passes. Those that nearly depend linearly on earlier ones are left out, and at most 160, 80 and 64 are kept for $L = 4$, $6$ and $8$.
- **Finite temperature** (Figs. 5–7 and 11–14): mean-field theory with `thermal_mf_tv`, sampling of product states with weights from their evolution in imaginary time with `igasampling_tv`, and for $L = 4$ sampling with the spaces of real-time trajectories with `rgasampling_tv_exact_or_mcmc`.

The sampling with `igasampling_tv` stops at $L = 10$ after 440 or 580 steps in each of 12 chains. They are not in equilibrium: split $\hat R$ is between 1.04 and 1.4 for $L = 4$ and up to 11 for $L = 10$. Figs. 5(b), 6, 12(b) and 14 therefore do not give a transition temperature. `--cluster` selects lattices up to $L = 18$ and 20,000 steps, and these results are only collected if split $\hat R$ is at most 1.05 at every temperature.

### Stored results and present code

The files in `data_2611/` come from an earlier version of the script and are kept because the benchmark page describes them. The present code gives other values in the following places:

- **Fig. 7, sampling with real-time trajectories.** The stored curves `fig7_rga_*` for trajectories up to $Jt = 2$, $4$, $8$ and $16$ were computed with the wrong sign of the hopping in the projected Hamiltonian. They lie up to 27% below the exact result, and still up to 18% for $Jt = 16$. The library has since been corrected, and the script uses the times $4$, $8$, $16$ and $32$ of the paper. For $Jt = 16$ and $32$ the deviation is now at most 1.8% for $T/J \leq 1.2$ and 2.4% at $T/J = 1.5$.
- **Mean-field theory.** The stored iterations stopped after 2,000 steps. Next to the transition, converged ones change $M_2$ by up to $1.2\times 10^{-4}$ and $U_4$ by up to $9\times 10^{-4}$.
- **Small variances.** The stored starts were computed with larger steps in imaginary time. For $L = 4$ and $6$ all states are reproduced, with energies within $1.3\times 10^{-5}$ and variances within $1.9\times 10^{-5}$. For $L = 8$ and $10$, 7 of the 49 states end in another local minimum, where the variance differs by up to 10%.
- **Sampling with imaginary-time evolution.** The random numbers are different, and the results agree within their statistical errors.
- **Single eigenstates for $L = 4$** (Figs. 2 and 4). The eigenvectors within a degenerate level are arbitrary, so $M_2$, the entropy and the overlaps with product states differ for single states. The sums of $M_2$ over each level agree.

## 3. Figures and tables of `arXiv:1408.2567`

The paper approximates ground states of the Hubbard model by $\hat P \sum_i f_i |\mathcal{D}^i\rangle$ with a few Slater determinants $|\mathcal{D}^i\rangle$, where $\hat P$ projects onto the total spin, the momentum and a representation of the point group. The determinants are added one after the other, and the earlier ones stay fixed. The method is in `gaussianx.models.hubbard_fed`, [figures_1408.py](figures_1408.py) draws the figures from `data_1408/`, and [published_tables.csv](data_1408/published_tables.csv) contains Tables I and II of the paper.

```sh
# Figs. 2-9 (about 2 hours in total, divided among the workers), then the data files and the figures
.venv/bin/python benchmarks/lcgs_fermion/reproduce_1408_2567.py --workers 4
.venv/bin/python benchmarks/lcgs_fermion/reproduce_1408_2567.py --stage collect

# One basis of Tables I and II: rows 0 to 17 of Table I, 18 to 21 for the collinear ones of Table II
.venv/bin/python benchmarks/lcgs_fermion/reproduce_1408_2567.py --basis-row 4
# published_basis.csv, when all 22 rows are there
.venv/bin/python benchmarks/lcgs_fermion/reproduce_1408_2567.py --cluster --stage collect
```

- **Figs. 2–9** use fewer and simpler determinants than the paper: collinear ones (UHF), at most six on $4 \times 4$ sites, four on $6 \times 6$ and three on $8 \times 8$ and $16 \times 4$, each after 35 to 45 iterations. The paper has 10 to 120, which are noncollinear (GHF) in Figs. 2, 3, 6 and 7. `--cluster` selects 10 to 20 collinear determinants and up to 120 iterations.
- **Tables I and II** have the determinants of the paper: the same kind, the same number (1 to 160), and at most 200 iterations for each. A V100 needs 4 to 38 minutes for a row of Table I with 10 to 20 determinants. The energies agree with the printed ones within their rounding or are lower, except for one collinear basis, which ends $2.2 \times 10^{-5}$ per site higher.

### Stored results and present code

The files in `data_1408/` and the figures come from earlier versions of the code and are kept because the benchmark page describes them. The following is wrong or outdated:

- **Fig. 2, exact energies.** The stored picture was drawn with the exact energies $-1.1684$ and $-0.2877$ per site for $U = 2$ and $16$. Exact diagonalization gives $-1.126098$ and $-0.288241$. The errors with one and six determinants are therefore $0.087\%$ and $0.019\%$ for $U = 2$ instead of $3.70\%$ and $3.64\%$, and $4.48\%$ and $0.57\%$ for $U = 16$ instead of $4.30\%$ and $0.39\%$. [table1_4x4.csv](data_1408/table1_4x4.csv) has the right values.
- **Figs. 6–9, point group.** The stored correlations are averaged over translations only, and therefore differ between equivalent momenta. The right values are the averages over the equivalent momenta. They differ from the stored ones by up to $0.05$ in $n(\mathbf q)$, $0.07$ in $S(\mathbf q)$, $0.009$ in $D(\mathbf q)$ and $0.02$ in the pair correlations.
- **Fig. 9, vertex corrections.** The stored `M2s_vc_q_U12` and `M2d_vc_q_U12` lack one of the two contractions that have to be subtracted. With both, the values at $\mathbf q = 0$ are $3.10$ and $2.85$ instead of $5.67$ and $5.72$, and none is negative.
- **Figs. 3–5, 8 and 9, large lattices.** The stored states are far from converged. On $8 \times 8$ sites they contain 80% of the correlation energy, hardly more than the 77% that the paper quotes for one determinant without a projection. The present code reaches 94%. The minimization has improved since, and the growth has been repaired: a further determinant often gained nothing, because random determinants hardly overlap with the earlier ones, so the energy is flat there and the minimization stopped at once. Now a determinant starts from a rotated copy of the previous one, and the square root of the energy gain is minimized (`minimizers.lcgs.negative_root_gain`). The total energies are:

| Lattice | $N_e$ | $U$ | $n$ | Stored | Present code | Paper |
|---|---:|---:|---:|---:|---:|---:|
| $6 \times 6$ | 36 | 4 | 4 | $-30.4565$ | $-30.6369$ | $-30.8316$ ($n = 10$, GHF) |
| $8 \times 8$ | 64 | 4 | 3 | $-51.5625$ | $-54.0493$ | $-54.7157$ ($n = 10$, GHF) |
| $16 \times 4$ | 56 | 2 | 3 | $-81.2797$ | $-81.5879$ | $-82.1476$ ($n = 40$) |
| $16 \times 4$ | 56 | 4 | 3 | $-50.2985$ | $-62.7732$ | $-64.5369$ ($n = 40$) |
| $16 \times 4$ | 56 | 8 | 3 | $-31.5060$ | $-40.1044$ | $-44.4349$ ($n = 40$) |
| $16 \times 4$ | 56 | 12 | 3 | $-22.9587$ | $-33.0381$ | $-35.8096$ ($n = 40$) |

  The spin correlations change with the states. $S(\pi, \pi)$ is $8.6$, $14.3$ and $15.6$ for $U = 4$, $8$ and $12$ in the stored data, and $2.5$, $10.8$ and $6.3$ with the present code. In the paper this peak is weak at $U = 4$, and for larger $U$ there is one at $(7\pi/8, \pi)$ instead, which three determinants do not reproduce.

- **Tables I and II.** The stored bases were computed before this change. 21 of the 22 were computed again and end between $2.2 \times 10^{-5}$ per site below and $1.2 \times 10^{-5}$ above the stored energies.
