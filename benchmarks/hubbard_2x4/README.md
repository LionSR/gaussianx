# Open $2 \times 4$ Hubbard: Exact-Entropy Fock Estimator Benchmark

Benchmark of three exact-entropy variational force estimators for `NonGaussian(ref, SpinControlledRotation)` on the open $2 \times 4$ repulsive Hubbard lattice ($L = 8$, $t = 1$, $pbc = \text{False}$, half filling $n_\downarrow = n_\uparrow = 4$, sector dimension $\binom{8}{4}^2 = 4900$) at $U/t \in \lbrace4, 8\rbrace$ and $T/t \in \lbrace0, 1\rbrace$.

- Script: [`benchmark_estimators.py`](benchmark_estimators.py) (typed `gaussianx.experiment` `Config` / `Run` / `cache_or_run` / `run_cli`).

```sh
python benchmarks/hubbard_2x4/benchmark_estimators.py
python benchmarks/hubbard_2x4/benchmark_estimators.py --force
python -m gaussianx.experiment list --root benchmarks/hubbard_2x4/runs
```

## 1. Hamiltonian, Variational Ansatz, and Exact References

The open $2 \times 4$ square-lattice Hubbard Hamiltonian (`operator.Hubbard.square((2, 4), U=U, t=1.0, pbc=False)`) has $L = 8$ sites (indexed $x L_y + y$, $x \in \lbrace0, 1\rbrace$, $y \in \lbrace0, 1, 2, 3\rbrace$) and $10$ undirected nearest-neighbor bonds:

$$
H = -t \sum_{\langle i, j \rangle, \sigma \in \lbrace\downarrow, \uparrow\rbrace} \bigl(c_{i\sigma}^\dagger c_{j\sigma} + \mathrm{h.c.}\bigr) + U \sum_{i=0}^{7} n_{i\downarrow} n_{i\uparrow}.
$$

The variational state is $\rho(\theta) = U(\theta)\thinspace\rho_0(\theta)\thinspace U(\theta)^\dagger$ (`vqs.NonGaussian(ref, SpinControlledRotation)`):

- **Ground state ($T = 0$):** $\rho_0 = |\Phi_0\rangle\langle\Phi_0|$ with `vqs.SpinSlater` occupied frames $W_\sigma = \exp(A_\sigma)\thinspace W_{\sigma,0} \in \mathbb{R}^{8 \times 4}$ and $A_\sigma \in \mathfrak{so}(8)$, exact von Neumann entropy $S = 0$, $308$ real parameters (`a_dn`, `a_up`, `b0` of length 28 each; `bk` of shape (8, 28)).
- **Finite temperature ($T/t = 1$):** `vqs.CanonicalSpinSlater` with $V_\sigma = V_{\sigma,0}\exp(A_\sigma) \in SO(8)$, zero-centered mode costs $x_\sigma \in \mathbb{R}^8$, exact canonical entropy $S(\rho) = S(\rho_0)$ preserved identically by unitarity of $U$, $324$ real parameters.
- **Unitary layer:** `SpinControlledRotation` with real skew-symmetric $B_0, B_k \in \mathfrak{so}(8)$, supporting both the itinerant chart $R_\uparrow(d) = \exp\bigl(B_0 + \sum_{k=0}^{7} d_k B_k\bigr) \in SO(8)$ (`mode="linear"`) and the strong-coupling Mott chart $R_\uparrow(d) = \exp\bigl(B_0 + \sum_{k=0}^{7} d_k B_k\bigr)\thinspace P(d) \in O(8)$ (`mode="conditional_permutation"`), where $P(d)$ maps up-orbital slots `0..n_dn-1` onto occupied down sites and `n_dn..L-1` onto empty down sites.
- **Variational chart selection (no ED input):** For $T > 0$, `select_initial_chart(..., chart="auto")` delegates to `operator.fock_hubbard.select_spin_controlled_chart`, comparing the exact variational free energy of the converged Gaussian baseline (`mode="linear"`) against the exact atomic-limit Mott reference (`CanonicalSpinSlater.atomic_mott` with `mode="conditional_permutation"`, $V_\downarrow = V_\uparrow = I_8$, $x_\downarrow = 0$, $x_\uparrow = (\beta U,\dots,\beta U,0,\dots,0)$ zero-centered, where $\langle H_{\mathrm{hop}} \rangle = 0$ identically and $T F_{\mathrm{atomic}}(\beta U) = F_{\mathrm{Mott}}$). At $(U=4, T=1)$, $F_{\mathrm{Gauss}} = -5.12094 < F_{\mathrm{Mott}} = -4.51487$, selecting `mode="linear"`; at $(U=8, T=1)$, $F_{\mathrm{Mott}} = -4.25385 < F_{\mathrm{Gauss}} = -2.40769$, selecting `mode="conditional_permutation"` automatically.

The exact references diagonalize all $4900$ states with `gaussianx.ed` (QuSpin, `gaussianx[quspin]`) in the eight sectors of the two reflections and the spin flip ($R_x$, $R_y$, $Z_{\mathrm{spin}}$), of dimensions $661$, $591$ and six times $608$. The same levels and eigenvectors give the $T = 0$ and $T = 1$ rows. The ground-state energies agree with matrix-free Lanczos (`fock.ground_state`) to $10^{-14}$.

- Gaussian baselines: unrestricted `SpinSlater` via `minimizers.minimize` at $T = 0$, and `CanonicalSpinSlater` via `minimizers.lbfgs` at $T = 1$.

| $(U/t, T/t)$ | Exact $E$ | Exact $F$ | Exact $S$ | Exact $\overline{D}$ | Exact $\overline{C}_{zz}^{\mathrm{NN}}$ | Gaussian $E$ | Gaussian $F$ | Gaussian $S$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| $(4, 0)$ | $-5.012503$ | $-5.012503$ | $0.00000$ | $0.09851$ | $-0.09500$ | $-4.297618$ | $-4.297618$ | $0.00000$ |
| $(4, 1)$ | $-2.808233$ | $-7.586076$ | $4.77784$ | $0.09961$ | $-0.05070$ | $-0.194282$ | $-5.120941$ | $4.92666$ |
| $(8, 0)$ | $-3.025923$ | $-3.025923$ | $0.00000$ | $0.03864$ | $-0.12643$ | $-2.396341$ | $-2.396341$ | $0.00000$ |
| $(8, 1)$ | $-1.713447$ | $-5.843860$ | $4.13041$ | $0.02682$ | $-0.05534$ | $-2.306302$ | $-2.407693$ | $0.10139$ |

Here $\overline{D} = \frac{1}{L}\sum_i \langle n_{i\downarrow} n_{i\uparrow}\rangle$ is the mean doublon density and $\overline C_{zz}^{\mathrm{NN}} = \frac{1}{|E|}\sum_{\langle i,j\rangle} \langle S_i^z S_j^z\rangle$ with $S_i^z = \frac{1}{2}(n_{i\uparrow} - n_{i\downarrow})$.

## 2. Paired Frozen-Snapshot Agreement Across All Three Estimators

On one frozen active snapshot per $(U, T)$ in the same pre-layer frame evaluating the same transformed $H$ (`b0_scale = bk_scale = 0.08`, `a_scale = 0.04` around the selected chart reference), we draw $N_{\text{paired}} = 512$ exact uncorrelated Born samples via `SpinControlledRotation.sample_joint` (the sampler is exact and has no accept/reject step; `rejected_moves = 0` is a constant written by the script, not a measured rate) and evaluate:

1. **Joint physical/eigenlabel samples:** score-function covariance `fock_covariance_force` (`joint_cov`) and division-free `fock_connected_ket_force(..., mode="sampled")` (`joint_conn_ket`).
2. **Physical rows with eigenlabels summed:** `fock_collapsed_kernel_force(..., kernel="full_fock", mode="sampled")` (`collapsed_full_fock`).
3. **Down-only marginalization:** `fock_collapsed_kernel_force(..., kernel="down_marginal", mode="sampled")` (`collapsed_down_marginal`).

Two explicit force coordinates are tracked in `real_chart`: a **changed-control** coupling (`bk[0, bond(0,1)]`, flat index 84) and a **layer-angle** generator (`b0[bond(0,1)]`, flat index 56). Paired energy SEs use sample-by-sample differences $e_i^{(A)} - e_i^{(B)}$; paired force SEs use $K = 16$ disjoint paired chunks of size $32$ evaluated with the same library functions (with finite-chunk Bessel correction $m/(m-1)$ on `joint_cov`). Wall time is post-JIT execution time for one full $N = 512$ call on CPU; peak host memory (`tracemalloc`) measures materialized Python/NumPy output buffers (`joint_cov` materializes the full $(N, P)$ score array, whereas the collapsed kernels return only $(N,)$ local energies and $(P,)$ force vectors).

Training updates in Section 4 are gated programmatically: all pairwise $z$-scores on energy, changed-control force, and layer-angle force must satisfy $|z| \le 3.5$ (automatically doubling $N_{\text{paired}}$ up to $2048$ if unresolved). All four regimes pass on the initial $N_{\text{paired}} = 512$ draw with $\max |z| \le 1.43$.

### Per-Estimator Measurements ($N_{\text{paired}} = 512$, `rejected_moves = 0`)

| $(U, T)$ | Estimator | Energy $\pm$ SE | $g(\text{ctrl}) \pm \text{SE}$ | $g(\text{angle}) \pm \text{SE}$ | $\max \mathrm{Var}(g)$ | $\text{med} \mathrm{Var}(g)$ | Time (s) | Host mem (MB) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| $(4, 0)$ | `joint_cov` | $-1.72299 \pm 0.17645$ | $+0.32357 \pm 0.15452$ | $-1.77574 \pm 0.48145$ | $9.81 \times 10^{3}$ | $43.37$ | $0.135$ | $1.225$ |
| $(4, 0)$ | `joint_conn_ket` | $-1.72299 \pm 0.17645$ | $+0.10272 \pm 0.10147$ | $-2.27062 \pm 0.35734$ | $1.22 \times 10^{2}$ | $22.81$ | $1.460$ | $0.026$ |
| $(4, 0)$ | `collapsed_full_fock` | $-1.72299 \pm 0.17645$ | $+0.21315 \pm 0.08027$ | $-2.02318 \pm 0.38164$ | $2.90 \times 10^{3}$ | $31.36$ | $1.430$ | $0.020$ |
| $(4, 0)$ | `collapsed_down_marginal` | $-1.88341 \pm 0.04299$ | $+0.20865 \pm 0.02642$ | $-1.90557 \pm 0.05651$ | $9.74 \times 10^{1}$ | $0.18$ | $1.147$ | $0.020$ |
| $(4, 1)$ | `joint_cov` | $+0.67637 \pm 0.17781$ | $+0.39003 \pm 0.20487$ | $-0.94950 \pm 0.28485$ | $1.83 \times 10^{2}$ | $25.65$ | $0.094$ | $1.290$ |
| $(4, 1)$ | `joint_conn_ket` | $+0.67637 \pm 0.17781$ | $+0.42669 \pm 0.15763$ | $-1.10863 \pm 0.28233$ | $1.06 \times 10^{2}$ | $24.23$ | $1.654$ | $0.029$ |
| $(4, 1)$ | `collapsed_full_fock` | $+0.70600 \pm 0.14045$ | $+0.34356 \pm 0.06422$ | $-0.71245 \pm 0.13695$ | $2.71 \times 10^{1}$ | $2.73$ | $1.477$ | $0.023$ |
| $(4, 1)$ | `collapsed_down_marginal` | $+0.86138 \pm 0.03294$ | $+0.27772 \pm 0.02095$ | $-0.72754 \pm 0.05371$ | $6.89 \times 10^{0}$ | $0.18$ | $9.990$ | $0.023$ |
| $(8, 0)$ | `joint_cov` | $+1.65437 \pm 0.23084$ | $+0.09803 \pm 0.06610$ | $-3.81661 \pm 0.36081$ | $5.37 \times 10^{2}$ | $23.62$ | $0.104$ | $1.225$ |
| $(8, 0)$ | `joint_conn_ket` | $+1.65437 \pm 0.23084$ | $+0.10315 \pm 0.04107$ | $-3.54209 \pm 0.51377$ | $4.36 \times 10^{2}$ | $21.06$ | $1.027$ | $0.026$ |
| $(8, 0)$ | `collapsed_full_fock` | $+1.65437 \pm 0.23084$ | $+0.10059 \pm 0.04047$ | $-3.67935 \pm 0.42804$ | $4.49 \times 10^{2}$ | $17.49$ | $0.942$ | $0.020$ |
| $(8, 0)$ | `collapsed_down_marginal` | $+1.90291 \pm 0.04446$ | $+0.08927 \pm 0.02450$ | $-3.35499 \pm 0.05064$ | $3.87 \times 10^{2}$ | $0.07$ | $0.800$ | $0.020$ |
| $(8, 1)$ | `joint_cov` | $+4.32174 \pm 0.26204$ | $-1.78679 \pm 0.46536$ | $-2.16446 \pm 0.54417$ | $7.49 \times 10^{3}$ | $66.58$ | $0.054$ | $1.290$ |
| $(8, 1)$ | `joint_conn_ket` | $+4.32174 \pm 0.26204$ | $-1.57185 \pm 0.25402$ | $-2.04021 \pm 0.45667$ | $4.98 \times 10^{2}$ | $30.75$ | $0.382$ | $0.028$ |
| $(8, 1)$ | `collapsed_full_fock` | $+4.32684 \pm 0.25685$ | $-1.61323 \pm 0.31818$ | $-2.03846 \pm 0.44109$ | $1.11 \times 10^{3}$ | $35.82$ | $0.396$ | $0.022$ |
| $(8, 1)$ | `collapsed_down_marginal` | $+4.27791 \pm 0.06159$ | $-1.54852 \pm 0.12063$ | $-2.10503 \pm 0.11574$ | $1.39 \times 10^{1}$ | $1.40$ | $3.369$ | $0.022$ |

Note on `collapsed_down_marginal` runtime: the unaggregated $N = 512$ call above evaluates $512 \times 20$ canonical `exterior_trace_fourier` overlaps at $T = 1$. Because at most $\binom{8}{4} = 70$ distinct spin-down configurations exist, lossless empirical-count aggregation (`dedup_down_samples`, verified to agree with the unaggregated call to $< 10^{-15}$) reduces per-step training runtime by $7.3\times$ without altering the estimator. Across all four regimes, `collapsed_down_marginal` reduces median force variance by **$48\times$ to $337\times$** relative to `joint_cov` and energy variance by **$17\times$ to $29\times$**.

### Paired Differences & $z$-Scores Across Estimator Pairs ($N_{\text{paired}} = 512$)

| $(U, T)$ | Estimator pair | $\Delta E \pm \text{SE}_ {\text{pair}}$ ($\vert z\vert$) | $\Delta g(\text{ctrl}) \pm \text{SE}_ {\text{pair}}$ ($\vert z\vert$) | $\Delta g(\text{angle}) \pm \text{SE}_ {\text{pair}}$ ($\vert z\vert$) | Gate |
|---|---|---:|---:|---:|:---:|
| $(4, 0)$ | `joint_cov` $-$ `collapsed_full_fock` | $+0.0000 \pm 0.0000$ ($0.00$) | $+0.1104 \pm 0.1062$ ($1.04$) | $+0.2474 \pm 0.1725$ ($1.43$) | Pass |
| $(4, 0)$ | `joint_cov` $-$ `collapsed_down_marginal` | $+0.1604 \pm 0.1687$ ($0.95$) | $+0.1149 \pm 0.1389$ ($0.83$) | $+0.1298 \pm 0.4848$ ($0.27$) | Pass |
| $(4, 0)$ | `collapsed_full_fock` $-$ `collapsed_down_marginal` | $+0.1604 \pm 0.1687$ ($0.95$) | $+0.0045 \pm 0.0795$ ($0.06$) | $-0.1176 \pm 0.3798$ ($0.31$) | Pass |
| $(4, 1)$ | `joint_cov` $-$ `collapsed_full_fock` | $-0.0296 \pm 0.1036$ ($0.29$) | $+0.0465 \pm 0.1688$ ($0.28$) | $-0.2371 \pm 0.1928$ ($1.23$) | Pass |
| $(4, 1)$ | `joint_cov` $-$ `collapsed_down_marginal` | $-0.1850 \pm 0.1769$ ($1.05$) | $+0.1123 \pm 0.2050$ ($0.55$) | $-0.2220 \pm 0.2490$ ($0.89$) | Pass |
| $(4, 1)$ | `collapsed_full_fock` $-$ `collapsed_down_marginal` | $-0.1554 \pm 0.1378$ ($1.13$) | $+0.0658 \pm 0.0571$ ($1.15$) | $+0.0151 \pm 0.1112$ ($0.14$) | Pass |
| $(8, 0)$ | `joint_cov` $-$ `collapsed_full_fock` | $+0.0000 \pm 0.0000$ ($0.00$) | $-0.0026 \pm 0.0414$ ($0.06$) | $-0.1373 \pm 0.1110$ ($1.24$) | Pass |
| $(8, 0)$ | `joint_cov` $-$ `collapsed_down_marginal` | $-0.2485 \pm 0.2252$ ($1.10$) | $+0.0088 \pm 0.0619$ ($0.14$) | $-0.4616 \pm 0.3422$ ($1.35$) | Pass |
| $(8, 0)$ | `collapsed_full_fock` $-$ `collapsed_down_marginal` | $-0.2485 \pm 0.2252$ ($1.10$) | $+0.0113 \pm 0.0335$ ($0.34$) | $-0.3244 \pm 0.4118$ ($0.79$) | Pass |
| $(8, 1)$ | `joint_cov` $-$ `collapsed_full_fock` | $-0.0051 \pm 0.0253$ ($0.20$) | $-0.1736 \pm 0.2038$ ($0.85$) | $-0.1260 \pm 0.1752$ ($0.72$) | Pass |
| $(8, 1)$ | `joint_cov` $-$ `collapsed_down_marginal` | $+0.0438 \pm 0.2524$ ($0.17$) | $-0.2383 \pm 0.3806$ ($0.63$) | $-0.0594 \pm 0.3659$ ($0.16$) | Pass |
| $(8, 1)$ | `collapsed_full_fock` $-$ `collapsed_down_marginal` | $+0.0489 \pm 0.2467$ ($0.20$) | $-0.0647 \pm 0.2061$ ($0.31$) | $+0.0666 \pm 0.2950$ ($0.23$) | Pass |

## 3. Moving-Node Qualification Probe on Open $2 \times 4$ Hubbard

To test estimator behavior across moving Fock nodes directly on the open $2 \times 4$ lattice ($U/t = 4$, $N = 512$ Born draws, `rejected_moves = 0`), we place one bonding orbital on each of the four rungs $(0,4), (1,5), (2,6), (3,7)$ in `SpinSlater` and apply the rung-controlled rotation $A(d) = \sum_{r=0}^{3} (d_r - d_{r+4})(\alpha - \pi/4) J_{r, r+4}$. Analytically:

$$
E(\alpha) = 4\bigl(U \cos^2\alpha - 2t \sin(2\alpha)\bigr), \qquad \frac{\mathrm{d}E}{\mathrm{d}\alpha} = 4\bigl(-U \sin(2\alpha) - 4t \cos(2\alpha)\bigr).
$$

At $\alpha^* = \pi/2$, every single-doublon rung configuration is an exact moving Fock node ($\psi(x_0) = 0$, $\partial_\alpha \psi(x_0) \neq 0$, $(H\psi)(x_0) \neq 0$) carrying the entire exact force $+16t = +16.0$.

| Probe regime | $\alpha$ | Exact $g$ | `joint_cov` | `collapsed_full_fock` | `joint_conn_ket` | `collapsed_down_marginal` | `qualify_node_support` |
|---|---:|---:|---:|---:|---:|---:|:---:|
| `exact_node` | $\pi/2$ | $+16.0000$ | $+0.0000$ | $+8.0000$ | $+16.0000$ | $+16.0000$ | Fail (`ValueError` raised) |
| `near_node` | $\pi/2 - 10^{-2}$ | $+15.6768$ | $+0.0000$ | $+8.0008$ | $+16.0016$ | $+15.6768$ | Fail (diff $= 16.00$) |
| `regular` | $\pi/3$ | $-5.8564$ | $-5.9613$ | $-6.4613$ | $-6.9613$ | $-5.8564$ | Flagged by tolerance at finite $N$ |

Key diagnostic findings at the exact moving node ($\alpha = \pi/2$):

1. `joint_cov` reports `force = 0.0`, `force_var = 3.8e-92`, and `min|psi| = 0.250` on all 512 Born samples—appearing numerically well-conditioned while missing **100%** of the exact force ($+16.0$).
2. `collapsed_full_fock` (`mode="sampled"`) recovers exactly **50%** of the force ($+8.0$): on visited active rows $s$, $\partial_\alpha\thinspace\mathrm{Re}\langle s|H\rho|s\rangle / \rho(s, s)$ captures $\mathrm{Re}[\psi^\ast(s)\thinspace\partial_\alpha(H\psi)(s)]/|\psi(s)|^2 = +8.0$, while the conjugate half $\sum_{x_0}\mathrm{Re}[(\partial_\alpha \psi(x_0))^\ast(H\psi)(x_0)] = +8.0$ sits on unvisited nodal rows $\rho(x_0, x_0) = 0$.
3. Both division-free `joint_conn_ket` (`mode="sampled"`, folding both halves via Hermiticity of $H$) and `collapsed_down_marginal` (analytically tracing over all spin-up configurations including nodal doublons) recover $+16.000000$ to machine precision, and `qualify_node_support(..., strict=True)` catches the moving-node discrepancy (`diff = 16.0`) and raises `ValueError`.

## 4. Twenty Damped Natural-Gradient Updates and 4096-Draw Validation

After passing the Section 2 agreement gate, each $(U, T)$ regime runs **20 damped natural-gradient (SR) updates** across **3 independent seeds** (`42, 43, 44`, $N_{\text{train}} = 512$ Born draws per step, `rejected_moves = 0`) using `fock_collapsed_kernel_force(..., kernel="down_marginal")` (minus exact analytic $T \nabla_\theta S(\rho_0)$ at $T = 1$) preconditioned by the independent lift Gram matrix $M = G + \lambda I$ (`fock_lift_gram(..., mode="sampled", lift="purified")`, $\lambda = 0.125\thinspace U$, imaginary-time schedule $\Delta\tau_0 = 0.6 / [U(1 + U/8)]$, momentum $\beta = 0.45$, metric & Euclidean trust radius $0.25$). Exact Lie-group retractions keep frame orthonormality error $\le 1.78 \times 10^{-15}$ and $R_\uparrow(d)$ unitarity error $\le 1.33 \times 10^{-15}$ across all 12 trained runs.

Each trained seed is evaluated on **4096 fresh independent Born draws** (`rejected_moves = 0`), reporting both `down_marginal` and independent `joint` local-energy cross-checks (mean $\pm$ seed SE across 3 seeds, with pooled 4096-draw MC SE in brackets).

### Energy / Free Energy Convergence

| $(U, T)$ | Exact ED | Gaussian Baseline | Initial ($N_{\text{val}} = 4096$) | Post-20 `down_marginal` (seed SE) [MC SE] | Post-20 `joint` [MC SE] | Bias vs Exact | Gain vs Gauss | Entropy $S$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| $(4, 0)$ | $-5.01250$ | $-4.29762$ | $-4.27049 \pm 0.00283$ | $-4.69990 \pm 0.00322$ $[0.00150]$ | $-4.70017$ $[0.00582]$ | $+0.31261$ | $+0.40228$ | $0.00000$ |
| $(4, 1)$ | $-7.58608$ | $-5.12094$ | $-5.09933 \pm 0.02024$ | $-6.29250 \pm 0.00576$ $[0.00483]$ | $-6.26075$ $[0.02549]$ | $+1.29358$ | $+1.17156$ | $4.87831$ |
| $(8, 0)$ | $-3.02592$ | $-2.39634$ | $-2.35415 \pm 0.00110$ | $-2.45485 \pm 0.00191$ $[0.00169]$ | $-2.45983$ $[0.00767]$ | $+0.57108$ | $+0.05850$ | $0.00000$ |
| $(8, 1)$ | $-5.84386$ | $-2.40769$ | $-4.19827 \pm 0.01291$ | $-4.93409 \pm 0.00187$ $[0.00149]$ | $-4.93385$ $[0.00597]$ | $+0.90978$ | $+2.52639$ | $4.29661$ |

Every regime improves strictly over both its initialization and the converged Gaussian Slater / `CanonicalSpinSlater` baseline, while `down_marginal` and `joint` 4096-draw validation means agree within $1.25\sigma$ everywhere (with $15\times$ to $28\times$ smaller validation variance from `down_marginal`):

- At $(U=4, T=0)$, 20 damped SR updates recover $56.3$% of the UHF correlation energy ($+0.40228$ below UHF).
- At $(U=4, T=1)$, 20 damped SR updates recover $47.5$% of the thermal correlation free energy ($+1.17156$ below `CanonicalSpinSlater`), lowering energy from $-0.194$ to $-1.414$ while steering exact entropy $S$ from $4.927$ toward the exact ED value $4.778$ ($4.878$).
- At $(U=8, T=0)$, 20 local damped SR updates from the broken-symmetry Gaussian Néel minimum lower the energy by $+0.0585$.
- At $(U=8, T=1)$, automatic variational chart selection picks the atomic-limit Mott chart (`mode="conditional_permutation"`, initial exact $F = -4.25385 < F_{\mathrm{Gauss}} = -2.40769$), escaping the low-entropy broken-symmetry Néel Gaussian trap ($S = 0.1014$). Twenty damped SR updates lower the free energy further from $-4.19827$ to **$-4.93409$** ($+2.52639$ below Gaussian), recovering **$73.5$%** of the thermal correlation free energy with exact entropy $S = 4.2966$ (close to exact paramagnetic Mott entropy $S_{\mathrm{ED}} = 4.1304$) and lowering $E$ from $+0.098$ to $-0.637$ via virtual hopping. The remaining $+0.910$ bias reflects the structural cap of a single spin-down-controlled layer ($[U, n_{i\downarrow}] = 0$, which omits coherent spin-flip superexchange).

### Doublons, Spin Correlations, and Same-Spin vs Opposite-Spin Density Covariances

| $(U, T)$ | Method | $\overline{D}$ | $\overline{C}_{zz}^{\mathrm{NN}}$ | $\mathrm{Cov}_{\text{NN}}(\downarrow,\downarrow)$ | $\max_{i\neq j}\mathrm{Cov}(\downarrow,\downarrow)$ | $\mathrm{Cov}_{\text{NN}}(\uparrow,\uparrow)$ | $\max_{i\neq j}\mathrm{Cov}(\uparrow,\uparrow)$ | $\mathrm{Cov}_ {\text{onsite}}(\downarrow,\uparrow)$ | $\mathrm{Cov}_{\text{NN}}(\downarrow,\uparrow)$ |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| $(4, 0)$ | Exact ED | $0.09851$ | $-0.09500$ | $-0.11145$ | $+0.04051$ | $-0.11145$ | $+0.04051$ | $-0.15149$ | $+0.07854$ |
| $(4, 0)$ | Gaussian | $0.09977$ | $-0.16525$ | $-0.03529$ | $-0.00001$ | $-0.03529$ | $-0.00001$ | $0.00000$ | $0.00000$ |
| $(4, 0)$ | Post-20 NG | $0.10463$ | $-0.13635$ | $-0.04907$ | $-0.00008$ | $-0.04947$ | $+0.00197$ | $-0.04090$ | $+0.01674$ |
| $(4, 1)$ | Exact ED | $0.09961$ | $-0.05070$ | $-0.06388$ | $-0.01230$ | $-0.06388$ | $-0.01230$ | $-0.15039$ | $+0.03752$ |
| $(4, 1)$ | Gaussian | $0.23311$ | $-0.04511$ | $-0.05833$ | $-0.01516$ | $-0.05833$ | $-0.01516$ | $0.00000$ | $0.00000$ |
| $(4, 1)$ | Post-20 NG | $0.17864$ | $-0.04372$ | $-0.06039$ | $-0.01643$ | $-0.06021$ | $-0.01071$ | $-0.06672$ | $+0.02013$ |
| $(8, 0)$ | Exact ED | $0.03864$ | $-0.12643$ | $-0.13368$ | $+0.06556$ | $-0.13368$ | $+0.06556$ | $-0.21136$ | $+0.11918$ |
| $(8, 0)$ | Gaussian | $0.03438$ | $-0.22098$ | $-0.01321$ | $-0.00001$ | $-0.01321$ | $-0.00001$ | $0.00000$ | $0.00000$ |
| $(8, 0)$ | Post-20 NG | $0.03644$ | $-0.21855$ | $-0.01493$ | $-0.000003$ | $-0.01379$ | $+0.00115$ | $-0.00179$ | $+0.00116$ |
| $(8, 1)$ | Exact ED | $0.02682$ | $-0.05534$ | $-0.06010$ | $-0.01469$ | $-0.06010$ | $-0.01469$ | $-0.22318$ | $+0.05057$ |
| $(8, 1)$ | Gaussian | $0.03582$ | $-0.21971$ | $-0.01357$ | $-0.00002$ | $-0.01357$ | $-0.00002$ | $0.00000$ | $0.00000$ |
| $(8, 1)$ | Post-20 NG | $0.00975$ | $-0.03460$ | $-0.03571$ | $-0.03571$ | $-0.03671$ | $-0.02563$ | $-0.23981$ | $+0.03272$ |

Physical correlation structure:

- **Opposite-spin Wick violation:** Every spin-separated Gaussian reference has $\mathrm{Cov}(n_{i\downarrow}, n_{j\uparrow}) = 0$ identically. `SpinControlledRotation` generates strictly negative onsite covariance ($\mathrm{Cov}_ {\text{onsite}} = -0.04090$ at $(4, 0)$, $-0.06672$ at $(4, 1)$, and $-0.23981$ at $(8, 1)$ vs exact $-0.22318$) and positive nearest-neighbor opposite-spin covariance ($+0.01674$, $+0.02013$, and $+0.03272$ vs exact $+0.05057$), directly capturing doublon suppression and antiferromagnetic short-range correlations. At $(4, 1)$, mean doublon density drops from $0.2331$ (Gaussian) to $0.1786$ (toward exact $0.0996$), and at $(8, 1)$ the Mott chart brings $\overline C_{zz}^{\mathrm{NN}}$ from rigid Néel order ($-0.2197$) to the paramagnetic regime ($-0.0346$, vs exact $-0.0553$).
- **Directed same-spin obstruction vs target-spin freedom:** Because `SpinControlledRotation` commutes with all $n_{i\downarrow}$, `exact_density_correlations_down` confirms $\max_{i \neq j}\mathrm{Cov}(n_{i\downarrow}, n_{j\downarrow}) \le 0$ identically in every regime, whereas the rotated spin-up sector can develop positive off-diagonal covariance, $\max_{i \neq j}\mathrm{Cov}(n_{i\uparrow}, n_{j\uparrow}) = +0.00197$ at $(4, 0)$ and $+0.00115$ at $(8, 0)$. Recovering symmetric positive same-spin correlations on both spins requires the disjoint `SpinSymmetricControlLayer` architecture.
