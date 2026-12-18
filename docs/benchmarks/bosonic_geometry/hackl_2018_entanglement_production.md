# Bosonic Entanglement Production: Linear and Logarithmic Growth (arXiv:1710.04279)

<div class="bench-meta" markdown="1">
**Paper:** L. Hackl, E. Bianchi, R. Modak, and M. Rigol, *Entanglement production in bosonic systems: Linear and logarithmic growth*, Phys. Rev. A **97**, 032321 (2018), [arXiv:1710.04279](https://arxiv.org/abs/1710.04279).

**gaussianx modules:** `gaussianx.observable.entanglement`, `gaussianx.models.bosonic_instability`, `gaussianx.gaussian.bosons`, `gaussianx.fock`, `gaussianx.experiment` · **Benchmark scripts:** [benchmarks/bosonic_entanglement](https://github.com/LionSR/gaussianx/tree/main/benchmarks/bosonic_entanglement)

**Coverage (`arXiv:1710.04279`):** **7 / 7** numerical figures reproduced 1-to-1 at full published truncations ($T = 50{,}000$ and $T = 100{,}000$) · **0** numerical tables · **0** excluded figures · **3** verified TeX errata flagged (Eq. (267) bound sign, Sec. II.A free-particle $h$, and Sec. IV printed $h, K$ matrices).

**Compute:** Single ARM64 CPU workstation (JAX CPU, `float64`) · `346.99 s` total compute across all 92 cached trajectories (Figs. 1–7 up to $T = 100{,}000$ and $t = 140$, max norm defect $\le 3.59 \times 10^{-14}$); `14.93 s` plot-only re-render from cache.
</div>

??? info "Figure & Table Coverage Ledger — arXiv:1710.04279 (7 / 7 numerical reproduced)"

    | Item | Description | Status |
    |---|---|---|
    | Fig. 1 | Quadratic $\hat{H}(\Delta, 0)$ with Gaussian $|0,0\rangle$ and non-Gaussian $|1,1\rangle$ ($T = 50{,}000$) | Reproduced (1-to-1, full scale) |
    | Fig. 2 | Non-Gaussian Fock states $|1,1\rangle, |10,10\rangle, |50,50\rangle$ under unstable ($\Delta = 1.5$, $T = 50{,}000$) and metastable ($\Delta = 1.0$, $T = 100{,}000$) quadratic Hamiltonians | Reproduced (1-to-1, full scale) |
    | Fig. 3 | Random non-Gaussian initial state $|\mathrm{ran}\rangle$ under quadratic Hamiltonians with $T \in \{5{,}000, 10{,}000, 25{,}000\}$ | Reproduced (1-to-1, full scale) |
    | Fig. 4 | Gaussian initial state $|0,0\rangle$ under non-quadratic $\hat{H}(\Delta, U)$ with truncation convergence ($T$ up to $20{,}000$) | Reproduced (1-to-1, full scale) |
    | Fig. 5 | Non-quadratic saturation of $|0,0\rangle$ vs. $U$ ($T = 50{,}000$) and logarithmic $S_A^{\max}(U)$ scaling insets | Reproduced (1-to-1, full scale) |
    | Fig. 6 | Non-Gaussian $|1,1\rangle, |10,10\rangle, |50,50\rangle$ under non-quadratic $\hat{H}(\Delta, U)$ ($T = 50{,}000$) | Reproduced (1-to-1, full scale) |
    | Fig. 7 | Random non-Gaussian state $|\mathrm{ran}\rangle$ under non-quadratic $\hat{H}(\Delta, U)$ across truncations $T$ up to $30{,}000$ | Reproduced (1-to-1, full scale) |

!!! danger "Published Errata — Three Verified Formula Typos in arXiv:1710.04279"
    - **Rényi–von Neumann upper bound (Sec. II.E, Eq. (267)):** The manuscript prints $R_A(|G, z\rangle) \le S_A(|G, z\rangle) \le R_A(|G, z\rangle) + (\ln 2 - 1) N_A$. Because $\ln 2 - 1 \approx -0.3069 < 0$, the printed right-hand side lies strictly below $R_A$. Expanding $S(\nu) = \frac{\nu+1}{2}\ln\frac{\nu+1}{2} - \frac{\nu-1}{2}\ln\frac{\nu-1}{2} = \ln\nu + (1 - \ln 2) - \frac{1}{6\nu^2} + O(\nu^{-4})$ gives the true upper bound $R_A \le S_A \le R_A + (1 - \ln 2) N_A$.
    - **Free-particle prototype (Sec. II.A, item (c)):** For $\hat{H} = \frac{1}{2}\hat{p}^2$ in the basis $(\hat{q}, \hat{p})$, the text prints $h = \mathrm{diag}(1, 0)$ and $K = \begin{pmatrix} 0 & 0 \\ -1 & 0 \end{pmatrix}$, which instead generate $\frac{1}{2}\hat{q}^2$. The true matrices for $\frac{1}{2}\hat{p}^2$ are $h = \mathrm{diag}(0, 1)$ and $K = \Omega h = \begin{pmatrix} 0 & 1 \\ 0 & 0 \end{pmatrix}$.
    - **Two-site quadrature generator (Sec. IV, Eq. `(twosite_hamiltonian_qpbasis)`):** For $\hat{H}(\Delta, 0) = (\hat{n}_1 + \hat{n}_2) + \Delta(\hat{a}_1^\dagger \hat{a}_2^\dagger + \hat{a}_1 \hat{a}_2) = \frac{1}{2}(\hat{q}_1^2 + \hat{q}_2^2 + 2\Delta \hat{q}_1 \hat{q}_2) + \frac{1}{2}(\hat{p}_1^2 + \hat{p}_2^2 - 2\Delta \hat{p}_1 \hat{p}_2) - 1$ in the basis $(\hat{q}_1, \hat{q}_2, \hat{p}_1, \hat{p}_2)$, the printed matrix $h$ swaps the signs of $\Delta$ between the $\hat{q}$ and $\hat{p}$ blocks, and the printed generator $K$ places $\Delta$ on the sub-block diagonals and $\mp 1$ off the diagonal. Evaluating $e^{t K_{\mathrm{printed}}}$ gives $S_A(t = 1) = 1.0760$ at $\Delta = 1.0$, whereas the true generator $K = \Omega h$ (with $h_{qq} = I + \Delta \sigma_x$ and $h_{pp} = I - \Delta \sigma_x$) gives $S_A(1) = 2\ln 2 = 1.3863$, matching the authors' own Appendix C solution and published Figs. 1–7.

This benchmark reproduces the analytical symplectic framework and all seven numerical figures of Hackl, Bianchi, Modak, and Rigol (2018) on the two-site bosonic Hamiltonian

$$
\hat{H}(\Delta, U) = (\hat{n}_1 + \hat{n}_2) + \Delta(\hat{a}_1^\dagger \hat{a}_2^\dagger + \hat{a}_1 \hat{a}_2) + \frac{U}{2}(\hat{n}_1^2 + \hat{n}_2^2)
$$

restricted to the conserved $\hat{n}_1 - \hat{n}_2 = 0$ pair sector $\mathrm{span}\{|n, n\rangle : 0 \le n \le T\}$. Every quadratic Hamiltonian splits via the Jordan–Chevalley decomposition of its symplectic generator $K = \sigma h_b$ into hyperbolic ($\Lambda_A > 0$, linear growth), metastable nilpotent Jordan ($\Lambda_A = 0, C_A > 0$, logarithmic growth), and stable elliptic ($\Lambda_A = C_A = 0$, bounded oscillations) parts. In `gaussianx`, Layer 3 (`observable.entanglement`) computes the real Jordan staircase, exact subsystem rates $(\Lambda_A, C_A)$, and overflow-safe log-SVD Gaussian trajectories (tested up to $\lambda t = 150$), while Layer 4 (`models.bosonic_instability`) propagates the $(T + 1)$-dimensional tridiagonal pair sector via an $O(T)$ unitary diagonal Padé$(p, p)$ solver and cross-checks short times against exact 2-mode `gaussianx.fock.BosonFock` diagonalization to $6.4 \times 10^{-15}\text{–}1.2 \times 10^{-13}$.

## Figure 1 — Quadratic Hamiltonians with Gaussian and non-Gaussian initial states

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1710.04279 Fig. 1</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 1](../../assets/benchmarks/hackl_2018_entanglement_production/orig_1710_fig1.webp)](../../assets/benchmarks/hackl_2018_entanglement_production/orig_1710_fig1.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (T = 50,000)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 1](../../assets/benchmarks/hackl_2018_entanglement_production/repro_1710_fig1.webp)](../../assets/benchmarks/hackl_2018_entanglement_production/repro_1710_fig1.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1710.04279 Fig. 1):** Quadratic Hamiltonians with Gaussian and non-Gaussian initial states. We compare numerical (symbols) and analytical (lines) results for the unstable ($\Delta=1.5$), stable ($\Delta=0.5$), and metastable ($\Delta=1.0$) Hamiltonians. (a) Gaussian initial state $|0,0\rangle$. (b) Non-Gaussian state initial state $|1,1\rangle$ compared to analytical results for the Gaussian state $\varrho_{|1,1\rangle}$. The Hilbert space truncation is $T=50,\!000$.

**gaussianx reproduction & limits:**

- **Setup:** Analytical lines come from `observable.boson_gaussian_entanglement_trajectory` on $\Gamma_0 = I_4$ (panel a) and $\Gamma_0(\varrho_{|1,1\rangle}) = 3 I_4$ (panel b). Symbols come from `models.bosonic_instability.evolve_pair_sector_trajectory` at $T = 50{,}000$ (energy-centered unitary Padé(4,4), max norm defect $3.44 \times 10^{-14}$). As in the published plot, the $\Delta = 1.5$ symbols stop at $t = 4.2$ before occupation tails reach $T = 50{,}000$.
- **Agreement:** For $|0,0\rangle$, numerical and analytical $S_A(t)$ match to $1.19 \times 10^{-13}$ ($\Delta = 0.5$, revival period $\pi/\sqrt{1-\Delta^2} = 3.6276$), $9.45 \times 10^{-13}$ ($\Delta = 1.0$, logarithmic coefficient $C_A = 2$), and $3.61 \times 10^{-4}$ at $t = 4.2$ for $\Delta = 1.5$ ($\Lambda_A = h_{\mathrm{KS}} = \sqrt{5} = 2.2361$, where the $n > 50{,}000$ tail first reaches $10^{-4}$). For $|1,1\rangle$, $S_A(|1,1\rangle, t)$ remains strictly below the Gaussian upper bound $S_A(\varrho_{|1,1\rangle}, t)$ everywhere (minimum gap $0.170$ nats).
- **Scope & limits:** Full published truncation $T = 50{,}000$. All three dynamical regimes are independently audited against full 2-mode `gaussianx.fock.BosonFock(2, 24)` on $t \in [0, 0.4]$ to $\le 1.24 \times 10^{-13}$.

</div>
</div>

## Figure 2 — Entanglement production for non-Gaussian Fock states

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1710.04279 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 2](../../assets/benchmarks/hackl_2018_entanglement_production/orig_1710_fig2.webp)](../../assets/benchmarks/hackl_2018_entanglement_production/orig_1710_fig2.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (T = 50,000 & 100,000)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 2](../../assets/benchmarks/hackl_2018_entanglement_production/repro_1710_fig2.webp)](../../assets/benchmarks/hackl_2018_entanglement_production/repro_1710_fig2.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1710.04279 Fig. 2):** Entanglement production for non-Gaussian initial states. We compare analytical (lines) with numerical (symbols) results for: (a) an unstable Hamiltonian ($\Delta=1.5$) for a truncation $T=50,\!000$, and (b) a metastable Hamiltonian ($\Delta=1.0$) for a trunction $T=100,\!000$.

**gaussianx reproduction & limits:**

- **Setup:** Twin-Fock initial states $|1,1\rangle$, $|10,10\rangle$, and $|50,50\rangle$ evolved under $\hat{H}(\Delta, 0)$ with unitary Padé(5,5) at $T = 50{,}000$ (panel a, $t \in [0, 2.5]$) and $T = 100{,}000$ (panel b, $t \in [1, 20]$ on a logarithmic time axis), compared against Gaussian upper bounds $\varrho_{|n,n\rangle}$ with $\Gamma_0 = (2n + 1) I_4$.
- **Agreement:** Every non-Gaussian trajectory stays strictly below its Gaussian bound and approaches the same asymptotic rate: linear slopes on $t \in [1.5, 2.5]$ at $\Delta = 1.5$ are $2.250$ ($|50,50\rangle$), $2.255$ ($|10,10\rangle$), and $2.260$ ($|1,1\rangle$) versus asymptotic $\Lambda_A = \sqrt{5} = 2.2361$; logarithmic slopes on $t \in [10, 20]$ at $\Delta = 1.0$ are $1.9940$, $1.9947$, and $1.9948$ versus exact $C_A = 2$, confirming Conjecture 1 of `1710.04279`.
- **Scope & limits:** Full published truncations ($T = 50{,}000$ and $T = 100{,}000$), with energy-centered Padé(5,5) holding unitarity defect below $1.5 \times 10^{-14}$.

</div>
</div>

## Figure 3 — Random non-Gaussian state under quadratic Hamiltonians

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1710.04279 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 3](../../assets/benchmarks/hackl_2018_entanglement_production/orig_1710_fig3.webp)](../../assets/benchmarks/hackl_2018_entanglement_production/orig_1710_fig3.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (T = 5k, 10k, 25k)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 3](../../assets/benchmarks/hackl_2018_entanglement_production/repro_1710_fig3.webp)](../../assets/benchmarks/hackl_2018_entanglement_production/repro_1710_fig3.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1710.04279 Fig. 3):** Entanglement production for a random non-Gaussian initial state. We compare analytical (lines) with numerical (symbols) results for: (a) an unstable ($\Delta=1.5$), and (b) a metastable ($\Delta=1.0$) Hamiltonian when the Hilbert space truncation $T$ is varied.

**gaussianx reproduction & limits:**

- **Setup:** Normalized random pair state $|\mathrm{ran}\rangle \propto \sum_{n=0}^{100} c_n |n, n\rangle$ with $c_n \sim \mathrm{Uniform}(0, 1)$ (fixed deterministic seed `1710`, yielding $\bar{n} = 48.29$ and anomalous pair correlation $\mu = \langle \hat{a}_1 \hat{a}_2 \rangle = 39.20$) evolved at $T \in \{5{,}000, 10{,}000, 25{,}000\}$, compared to its exact Gaussian-part covariance $\Gamma_0(\varrho_{|\mathrm{ran}\rangle})$ including the nonzero off-diagonal $2\mu$ quadrature blocks.
- **Agreement:** Before cutoff saturation, all three truncations collapse onto one linear ($\Delta = 1.5$) or logarithmic ($\Delta = 1.0$) track parallel to and bounded above by $\varrho_{|\mathrm{ran}\rangle}$. Finite-$T$ saturation plateaus rise systematically with $T$: $8.29, 8.97, 9.86$ nats in panel (a) and $8.24, 9.00, 9.90$ nats in panel (b), matching the published saturation levels.
- **Scope & limits:** Full published truncations. Because the paper does not publish its RNG seed, individual post-saturation fluctuations reflect one deterministic realization of $c_n \sim \mathrm{Uniform}(0, 1)$.

</div>
</div>

## Figure 4 — Gaussian initial state under non-quadratic Hamiltonians (truncation convergence)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1710.04279 Fig. 4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 4](../../assets/benchmarks/hackl_2018_entanglement_production/orig_1710_fig4.webp)](../../assets/benchmarks/hackl_2018_entanglement_production/orig_1710_fig4.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (full T sweep)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 4](../../assets/benchmarks/hackl_2018_entanglement_production/repro_1710_fig4.webp)](../../assets/benchmarks/hackl_2018_entanglement_production/repro_1710_fig4.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1710.04279 Fig. 4):** Entanglement production for a Gaussian initial state ($|0,0\rangle$) evolving under non-quadratic Hamiltonians. The entanglement production under non-quadratic Hamiltonians (symbols) is compared to the one under their quadratic parts (lines). We also vary the Hilbert space truncation $T$. The results for the two largest values of $T$ overlap in each panel.

**gaussianx reproduction & limits:**

- **Setup:** Vacuum $|0,0\rangle$ evolved under $\hat{H}(\Delta, U)$ with $\Delta = 1.5, U = 10^{-4}$ ($T \in \{1{,}000, 10{,}000, 20{,}000\}$, $t \in [0, 5]$) in panel (a) and $\Delta = 1.0, U = 10^{-6}$ ($T \in \{500, 3{,}000, 10{,}000\}$, $t \in [1, 50]$) in panel (b), compared to the exact $U = 0$ Gaussian curves.
- **Agreement:** Both interacting trajectories follow the quadratic $U = 0$ growth at short and intermediate times before turning over smoothly at an interaction-limited peak: $S_A^{\max} = 9.184$ near $t \approx 4.35$ in panel (a) and $S_A^{\max} = 7.496$ near $t \approx 32.5$ in panel (b). The two largest truncations overlap visually ($\max|\Delta S_A| = 0.048$ between $T = 10{,}000$ and $20{,}000$ in panel (a), where the classical turning point sits at $n_{\mathrm{turn}} = 2(\Delta - 1)/U = 10{,}000$; $\max|\Delta S_A| = 9.7 \times 10^{-4}$ between $T = 3{,}000$ and $10{,}000$ in panel (b)).
- **Scope & limits:** Full published truncations and time windows.

</div>
</div>

## Figure 5 — Interaction-dependent saturation and logarithmic scaling of first maxima

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1710.04279 Fig. 5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 5](../../assets/benchmarks/hackl_2018_entanglement_production/orig_1710_fig5.webp)](../../assets/benchmarks/hackl_2018_entanglement_production/orig_1710_fig5.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (T = 50,000 + insets)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 5](../../assets/benchmarks/hackl_2018_entanglement_production/repro_1710_fig5.webp)](../../assets/benchmarks/hackl_2018_entanglement_production/repro_1710_fig5.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1710.04279 Fig. 5):** Entanglement entropy saturation for a Gaussian initial state ($|0,0\rangle$) evolving under non-quadratic Hamiltonians. In each panel, we compare results obtained for different values of $U$. In the insets, we plot the entanglement entropy at the first maximum during the time evolution, $S_A^{\mathrm{max}}$, as a function of $U$. The Hilbert space truncation is $T=50,\!000$.

**gaussianx reproduction & limits:**

- **Setup:** Main trajectories run at $T = 50{,}000$ for $U \in \{10^{-4}, 10^{-3}, 10^{-2}\}$ ($\Delta = 1.5$, panel a) and $U \in \{10^{-6}, 10^{-5}, 10^{-4}\}$ ($\Delta = 1.0$, panel b up to $t = 140$). Each inset evaluates 25 log-spaced $U$ values across three decades and locates the first local maximum $S_A^{\max}(U)$ via `models.bosonic_instability.find_first_entropy_maximum`.
- **Agreement:** Both panels reproduce the $U$-dependent departure from the $U = 0$ curve and subsequent damped oscillations. The insets recover the near-logarithmic scaling of $S_A^{\max}(U)$: in panel (a), $S_A^{\max}$ decreases from $9.186$ at $U = 10^{-4}$ to $2.694$ at $U = 10^{-1}$ with slope $\mathrm{d}S_A^{\max}/\mathrm{d}\ln U = -0.950$ (reflecting $n_{\mathrm{turn}} \propto U^{-1} \implies S_A^{\max} \sim -\ln U$); in panel (b), $S_A^{\max}$ decreases from $7.496$ at $U = 10^{-6}$ to $4.058$ at $U = 10^{-3}$ with slope $-0.498 \approx -1/2$ (reflecting $n_{\mathrm{turn}} \propto U^{-1/2} \implies S_A^{\max} \sim -\frac{1}{2}\ln U$).
- **Scope & limits:** Full $T = 50{,}000$ for all main curves and converged truncations ($T \in [3{,}000, 25{,}000]$, zero boundary weight) across all 50 inset runs.

</div>
</div>

## Figure 6 — Non-Gaussian Fock states under non-quadratic Hamiltonians

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1710.04279 Fig. 6</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 6](../../assets/benchmarks/hackl_2018_entanglement_production/orig_1710_fig6.webp)](../../assets/benchmarks/hackl_2018_entanglement_production/orig_1710_fig6.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (T = 50,000)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 6](../../assets/benchmarks/hackl_2018_entanglement_production/repro_1710_fig6.webp)](../../assets/benchmarks/hackl_2018_entanglement_production/repro_1710_fig6.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1710.04279 Fig. 6):** Entanglement production for non-Gaussian initial states evolving under non-quadratic Hamiltonians. We compare analytical results for dynamics under quadratic Hamiltonians (lines) with numerical results (symbols) for: (a) an unstable ($\Delta=1.5$), and (b) a metastable ($\Delta=1.0$) Hamiltonian. The Hilbert space truncation is $T=50,\!000$.

**gaussianx reproduction & limits:**

- **Setup:** Initial Fock states $|1,1\rangle$, $|10,10\rangle$, and $|50,50\rangle$ evolved at $T = 50{,}000$ under $\hat{H}(1.5, 10^{-4})$ (panel a, $t \in [0, 5]$) and $\hat{H}(1.0, 10^{-6})$ (panel b, $t \in [1, 50]$), plotted alongside the analytical $U = 0$ Gaussian bounds $\varrho_{|n,n\rangle}$.
- **Agreement:** At short and intermediate times, all three Fock states track the linear ($\Delta = 1.5$) and logarithmic ($\Delta = 1.0$) growth bounded above by $\varrho_{|n,n\rangle}$. Higher initial occupation $n$ reaches the quartic turning scale earlier, causing $|50,50\rangle$ to turn over first while all three curves saturate near $S_A \approx 8.6\text{–}8.9$ (panel a) and $7.7\text{–}9.1$ (panel b), matching the published post-saturation oscillations point by point.
- **Scope & limits:** Full published truncation $T = 50{,}000$ across all six interacting trajectories (max norm defect $1.82 \times 10^{-14}$).

</div>
</div>

## Figure 7 — Random non-Gaussian state under non-quadratic Hamiltonians

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1710.04279 Fig. 7</div>
<div class="fig-pane-canvas" markdown="1">

[![Published Fig. 7](../../assets/benchmarks/hackl_2018_entanglement_production/orig_1710_fig7.webp)](../../assets/benchmarks/hackl_2018_entanglement_production/orig_1710_fig7.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced (full T sweep)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 7](../../assets/benchmarks/hackl_2018_entanglement_production/repro_1710_fig7.webp)](../../assets/benchmarks/hackl_2018_entanglement_production/repro_1710_fig7.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1710.04279 Fig. 7):** Entanglement production for a random non-Gaussian initial state evolving under non-quadratic Hamiltonians. We compare the analytical results for dynamics under quadratic Hamiltonians (lines) with the numerical results (symbols) for: (a) an unstable ($\Delta=1.5$), and (b) a metastable ($\Delta=1.0$) Hamiltonian when the Hilbert space truncation $T$ is varied. The results for the two largest values of $T$ overlap in each panel.

**gaussianx reproduction & limits:**

- **Setup:** Deterministic random pair state $|\mathrm{ran}\rangle$ ($n_{\max} = 100$, seed `1710`) evolved under $\hat{H}(1.5, 10^{-4})$ with $T \in \{3{,}000, 10{,}000, 20{,}000\}$ (panel a) and $\hat{H}(1.0, 10^{-6})$ with $T \in \{5{,}000, 20{,}000, 30{,}000\}$ (panel b), compared against the $U = 0$ Gaussian upper bound $\varrho_{|\mathrm{ran}\rangle}$.
- **Agreement:** The converged trajectories reproduce the initial linear/logarithmic growth, the interaction-induced peak ($S_A^{\max} = 8.95$ near $t = 2.2$ in panel a; $9.69$ near $t = 9$ in panel b), and the subsequent saturation envelope. In panel (b), $T = 20{,}000$ and $T = 30{,}000$ overlap to within $0.024$ nats everywhere. In panel (a), because $c_n \in [0, 1]$ gives positive initial energy $E_0 \approx +215$, the exact classical turning point sits slightly above $10{,}000$ at $n_{\mathrm{turn}} \approx 10{,}352$ (`P(n > 10000) = 0.19` at $t = 2.8$, whereas `P(n > 11000) < 1e-28`); consequently $T = 20{,}000$ and $T = 30{,}000$ agree to machine precision while $T = 10{,}000$ shows a small $\le 0.55$-nat cutoff ripple near $t \approx 2.8$.
- **Scope & limits:** Full published truncations; exact post-saturation fluctuations depend slightly on the unpublished random draw of $c_n \sim \mathrm{Uniform}(0, 1)$.

</div>
</div>
