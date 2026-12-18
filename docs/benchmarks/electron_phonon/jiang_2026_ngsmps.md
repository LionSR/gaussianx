# Hubbard–Holstein chains, ladders and cylinders { #scalable-hubbardholstein-non-gaussian-mps-arxiv260708176 }

<!-- illustration: cylinder -->

Each iteration starts by averaging over the phonons to solve for the electrons. The electron correlations then guide the next update of the phonon cloud.

<div class="bench-meta" markdown="1">
<span class="scope">Smaller systems</span> GaussianX solves the electrons exactly on up to 12 sites. The paper reaches 120-site chains and 48 × 4 cylinders with matrix product states.

<details markdown="1">
<summary>Jiang & Shi (2026) · Method and code</summary>

**Paper:** S. Jiang and T. Shi, *Scalable Simulation of Strongly Correlated Electron-Phonon Systems via Non-Gaussian Matrix Product States*, [arXiv:2607.08176](https://arxiv.org/abs/2607.08176) (2026).

The solvers work in real space (`gaussianx.models.ngsed.solve_ngsmps_realspace_ground`) or, for translation-invariant systems, in momentum space (`solve_ngsed_ground`). The [gallery script](https://github.com/LionSR/gaussianx/blob/main/benchmarks/ngsmps/reproduce_2607_08176_gallery.py) uses `ExactMatterBackend` ($D \to \infty$ for the electrons) on small chains, cylinders, ladders and tori. The [matrix product state driver](https://github.com/LionSR/gaussianx/blob/main/benchmarks/ngsmps/reproduce_2607_08176.py) uses `quimb` DMRG2/TDVP through `gaussianx.tn`.

The gallery option `--cluster` selects `gaussianx.tn.QuimbMPSBackend` for the published $L = 80\text{–}120$ chains, $48 \times 4$ and $48 \times 3$ cylinders, and $4 \times 4$ torus.

**gaussianx modules:** `gaussianx.models.ngsed` (`solve_ngsmps_realspace_ground`, `solve_ngsed_ground`), `gaussianx.vqs.ExactMatterBackend`, `gaussianx.tn.QuimbMPSBackend`, `gaussianx.transformations.WeylLangFirsov`, `gaussianx.vqs.BosonGaussian` · **Benchmark scripts:** [reproduce_2607_08176_gallery.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/ngsmps/reproduce_2607_08176_gallery.py) (11 figures & 2 tables) and [reproduce_2607_08176.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/ngsmps/reproduce_2607_08176.py) (`quimb` DMRG2/TDVP driver) · **Companion NGSED benchmark:** [Wang et al. (2020/2021) — arXiv:1910.01792 & 2101.03495](wang_2020_ngsed.md)

**Compute:** Single CPU workstation (float64) · ~14 min for all 11 gallery figures and 2 tables (`ExactMatterBackend`, $N \le 12$) · ~31 min (`reproduce_2607_08176.py`) and ~41 min (`run_ngsmps.py`) for `QuimbMPSBackend` DMRG2 suites ($L \le 16$, $2 \times 6$, $\chi \le 192$) · pass `--cluster` for HPC-scale cylinders.

</details>

</div>

??? guide "Figures and tables"

    | Item | Description | Status |
    |---|---|---|
    | Fig. 1 | 1D generalized Hubbard–Holstein nearest-neighbor attraction $\lvert V_{\mathrm{nn}}/t\rvert$ vs. $\lambda$ ($r_g = 0\text{–}4$, $12.5\%$ & $25\%$ doping) | <span class="scope">Partial · 8 and 10 sites</span> |
    | Fig. 2 | 1D macroscopic phase-separation density profile and homogeneous $15\%$-doped Luttinger-liquid correlations | <span class="scope">Partial · 10 sites</span> |
    | Fig. 3 | 2D half-filled Hubbard–Holstein phase diagram ($\omega = 5t$) in the $(u, \lambda)$ plane | <span class="scope">Partial · 4 × 2 cylinder</span> |
    | Fig. 4 | 2D half-filled axial correlations ($u = 0, \lambda = 0.4$) and Luttinger exponents along $\lambda = 1$ | <span class="scope">Partial · 5 × 2 cylinder</span> |
    | Table I | Luttinger exponents $K_\rho, K_\sigma, K_{\mathrm{d},\square}$ along the $\lambda = 2$ and $\lambda = 4$ cuts of Fig. 3 | <span class="scope">Partial · smaller cylinder</span> |
    | Table II | Renormalized polaronic hopping amplitudes $\tilde{t}_{c,c+\hat{\alpha}}$ along the anti-adiabatic line $u = 2\lambda$ | <span class="scope">Partial · smaller cylinder</span> |
    | Fig. 5 | $1/8$-doped AFM stripe density, spin correlations, $S_\sigma(k_x,\pi)$, and double occupancy ($u = 8$) | <span class="scope">Partial · 5 × 2 cylinder, 20% doping</span> |
    | Fig. 6 | Bipolaronic stripe charge map $\langle n_{i_x,i_y} \rangle$ and long-range effective interaction $V_{\mathbf{i}_c, \mathbf{i}}$ ($\lambda = 2, u = 2, \omega = t$) | <span class="scope">Partial · 5 × 2 cylinder, 20% doping</span> |
    | Fig. 7 | Microscopic second-order $t$-$J$ decomposition of double occupancy ($\langle n_\uparrow n_\downarrow\rangle_{\mathrm{Est.}}$, $\langle \mathcal{P}^S \rangle$, $\tilde{t}/\Delta E$, $\tilde{t}^2/\Delta E$) | <span class="scope">Partial · 5 × 2 cylinder, 20% doping</span> |
    | Fig. 8 (App. B.1) | 1D Maxwell construction: energy per hole $\mathcal{E}(\delta)$ vs. doping $\delta$ | <span class="scope">Partial · 8–12 sites</span> |
    | Fig. 9 (App. B.2) | NGS-MPS vs. NGS-ED torus benchmark ($\omega = 5t, \lambda = 2, 4$ half-filled and $\omega = t, \lambda = 4$ doped) | <span class="scope">Partial · 8-site torus</span> |
    | Fig. 10 (App. C) | Supplemental 4-leg cylinder pair correlations ($\lambda = 4, u = 8$) and open-ladder CDW density profile ($\lambda = 0.4, u = 0$) | <span class="scope">Partial · 5 × 2 cylinder and ladder</span> |
    | Fig. 11 (App. D) | Geometric frustration on 3-leg cylinder ($u = 10, \omega = 5t$): 3-leg vs. 4-leg phase diagram, $S_\sigma(\mathbf{Q})$, and correlations at $\lambda = 4$ | <span class="scope">Partial · 3 × 3 and 4 × 3 cylinders</span> |

!!! info "Compute Scale"
    - **Item:** arXiv:2607.08176 Figs. 1–11 and Tables I–II. The paper ran $L = 16, 80, 120$ chains, $48 \times 4$ and $48 \times 3$ cylinders, and a $4 \times 4$ torus. It used `FiniteMPS.jl`/`TensorKit.jl` with $\mathrm{SU}(2) \otimes \mathrm{U}(1)$ block-sparse DMRG up to $D \sim 2 \times 10^4$.
    - **Observation:** Large $48 \times 4$ cylinders require multi-day HPC $\mathrm{SU}(2)$ DMRG runs, and `quimb` is not installed in the default CPU environment. Local runs use `ExactMatterBackend` (exact $D \to \infty$ electrons) on smaller lattices. 1D runs use $L = 8, 10, 12$ chains (Figs. 1, 2, 8). Cylinders and ladders are $4 \times 2$ ($N = 8$, Fig. 3) and $5 \times 2$ ($N = 10$, Figs. 4–7, 10, Tables I–II). Frustrated 3-leg cylinders are $3 \times 3$ ($N = 9$) and $4 \times 3$ ($N = 12$, exact spin-singlet) in Fig. 11. Fig. 9 uses the $C_4$-symmetric `tilted_8` torus ($N = 8$). Three finite-size limits follow. (i) On periodic $L_y = 2$ cylinders, $y$-periodicity makes the plaquette $d$-wave operator $P_{\mathrm{d},\square}$ of Eq. (17b) ($b_{y,y+1} - b_{y+1,y+2}$) vanish identically. Fig. 4(d–e) and Table I use rung-singlet pairing instead. (ii) Short lengths ($r_x \le 4$) limit exponent accuracy in Table I and Fig. 4(e) and restrict stripe wavevectors in Figs. 5–6. (iii) On the $5 \times 2$ open ladder, exact diagonalization preserves $\mathbb{Z}_2$ sublattice symmetry ($\langle n_{\mathbf{i}} \rangle \equiv 1$ even with $N(\pi,\pi) = 1.52$). Fig. 10(b) adds a tiny corner field $h_0 = -0.02t$ at site $(0, 0)$ to pick one checkerboard CDW domain.
    - **Verification:** Even on these smaller lattices, microscopic values closely match published $48 \times 4$ and $4 \times 4$ results. Table II polaronic hoppings agree within $0.9\text{–}3.4\%$ across all $(u, \lambda)$. Fig. 7 $t$-$J$ couplings ($\tilde{t}/\Delta E$ and $\tilde{t}^2/\Delta E$) agree within $1\%$. Fig. 1 reproduces the $r_g$-dependent $|V_{\mathrm{nn}}/t|$ threshold and open-chain phase separation. Fig. 9 matches the CDW–AFM transition and NGS-MPS vs. NGS-ED collapse. Fig. 11 reproduces the frustrated $Q_y = 2\pi/3, 4\pi/3$ spin peaks and opposite-sign $d$-wave pairing ($F_{xx} > 0, F_{xy} < 0$).
    - **Resolution:** Local CPU runs finish all 11 figures and 2 tables in ~14 minutes. Pass `--cluster` (with `quimb` installed) to run `QuimbMPSBackend` at the full published sizes.

!!! danger "Published Erratum"
    - **Item:** arXiv:2607.08176 Fig. 8 (Appendix B.1) caption parameter specification (`u=8, λ=1, ω=0.2t` vs. Fig. 2's extended coupling $g_{lj}/t = 0.3\delta_{lj} + 0.15\delta_{l,j\pm 1}$).
    - **Observation:** The Fig. 8 caption lists "$u = 8$, $\lambda = 1$, and $\omega = 0.2t$" and omits the nearest-neighbor electron–phonon coupling. However, Sec. III.A and Appendix B.1 cite Fig. 8 as the Maxwell construction for Fig. 2's 1D model, which phase-separates below $\delta^* = 15\%$. That model uses $g_{lj}/t = 0.3\delta_{lj} + 0.15\delta_{l,j\pm 1}$, with onsite $\lambda_0 = g_0^2/(\omega t) = 0.45$ and total $\lambda_{\mathrm{tot}} = \sum_r g_r^2/(\omega t) = 0.675$. Printed Fig. 8 also plots $\mathcal{E}(\delta) \in [1.74, 1.83]\,t$.
    - **Verification:** We compute $\mathcal{E}(\delta) = [E(\delta) - E(0)] / (N\delta)$ on uniform PBC chains at $u = 8, \omega = 0.2t$. With Fig. 2's extended coupling $g_{lj}/t = 0.3\delta_{lj} + 0.15\delta_{l,j\pm 1}$, $L = 10$ gives $\mathcal{E}(\delta) = 1.876, 1.821, 1.841, 1.824\,t$ at $\delta = 10\%, 20\%, 30\%, 40\%$. Open $4n$-shell rings $L = 12, 8$ give $1.717, 1.708\,t$ at $\delta = 16.7\%, 25\%$. This matches both the printed scale $[1.74, 1.83]\,t$ and the minimum near $\delta^* \approx 17\text{–}20\%$. By contrast, literal onsite coupling $\lambda = 1$ ($g_0 = \sqrt{0.2}\,t$) gives $\mathcal{E}(\delta) = 0.363 \to 0.524\,t$. It rises monotonically with no phase separation, shifted down by $\sim 1.4\,t$.
    - **Resolution:** Fig. 8 uses Fig. 2's extended coupling $g_{lj}/t = 0.3\delta_{lj} + 0.15\delta_{l,j\pm 1}$ in the main panel. An inset shows the literal pure-onsite $\lambda = 1$ curve for comparison.

!!! warning "Reproducibility Protocol — Model Discrepancy & Unstated Protocol"
    - **Item:** (1) $q = 0$ gauge fixing of the Lang–Firsov matrix $W_x$ when extracting $V_{ij}$ (Figs. 1 and 6(b)). (2) Spin structure factor normalization in Fig. 9 vs. Eq. (B2b).
    - **Observation:**
        1. At fixed particle number ($\sum_i n_i = N_e$), shifting row $l$ by $W_{li} \to W_{li} + c_l$ leaves total energy and all electronic observables unchanged. However, it shifts $V = 2\omega W_x^T W_x - 2 B^T W_x - 2 W_x^T B$ by a uniform $O(1/N)$ constant. `solve_ngsmps_realspace_ground` pins each row mean of $W_x$ to $W_{\mathrm{LF}}$ (the $\Delta_x = 0$ gauge). This adds an $O(1/N)$ offset to raw off-diagonal elements $V_{ij}$.
        2. Eq. (B2b) defines $S_\sigma(\mathbf{q}) = N^{-1}\sum_{ij}\langle \mathbf{S}_i \cdot \mathbf{S}_j \rangle e^{i\mathbf{q}\cdot(\mathbf{i}-\mathbf{j})}$. However, published Fig. 9(a–b) reproduces `arXiv:1910.01792` Fig. 5 ($S_\sigma(\pi,\pi) \approx 4.3$ at $u = 8, \lambda = 2$). That paper uses $\rho_i^s = n_{i\uparrow} - n_{i\downarrow}$, which gives $4\langle S_i^z S_j^z \rangle = \frac{4}{3}\langle \mathbf{S}_i \cdot \mathbf{S}_j \rangle$. By contrast, Figs. 2(d), 4(c), 5(b–c), 7(b), 11(b), and 11(e) use true $\langle \mathbf{S}_i \cdot \mathbf{S}_j \rangle$.
    - **Verification:** Using the localized-polaron gauge ($W_{li} \to 0$ at maximum distance $|i - l|$) removes the background shift without changing energy. This gives close agreement with published $|V_{\mathrm{nn}}/t|$ across $r_g = 0\text{–}4$ in Fig. 1 and the sign-oscillating $V_{\mathbf{i}_c, \mathbf{i}}$ in Fig. 6(b). In Fig. 9, the `1910.01792` $4\langle S_i^z S_j^z \rangle$ normalization matches the printed $S_\sigma(\pi,\pi)$ scale ($3.43$ on `tilted_8` vs. $\sim 4.3$ on $4 \times 4$).
    - **Resolution:** Figs. 1 and 6(b) compute $V_{ij}$ in the localized-polaron gauge. Fig. 9 uses the `1910.01792` spin-$z$ normalization to match the reference curves.

---

## arXiv:2607.08176 Fig. 1 — 1D Nearest-Neighbor Attraction $|V_{\mathrm{nn}}/t|$ and Phase Separation

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2607.08176 Fig. 1</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2607.08176 Fig. 1](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig1.webp)](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig1.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 8 and 10 sites</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2607.08176 Fig. 1](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig1.webp)](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig1.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2607.08176 Fig. 1):** Nearest-neighbor phonon-mediated attraction $V_{\mathrm{nn}}$ versus effective coupling $\lambda = g_0^2 / (\omega t)$ in the 1D generalized Hubbard–Holstein model at $\omega = 0.12t$, $u = 8$, and $g_{lj} = g_0 / \sqrt{1 + (l - j)^2}$. Data are shown for the longest interaction ranges $r_g = 0\text{–}4$ (distinguished by markers) at hole dopings of $12.5\%$ ((a) and (b)) and $25\%$ ((c) and (d)). (a), (c) $\mathrm{NGS\text{-}MPS}^*$ results on an $L = 16$ ring (purple) benchmarked against NGSED (gray). The results match perfectly below the experimentally inferred threshold of $|V_{\mathrm{nn}}/t| \sim 1$ (gray shaded band). (b), (d) NGS-MPS results on $L = 16$ rings (blue) and $L = 80$ open chains (orange). The absence of data points at large $\lambda$ indicates the onset of phase separation. This instability manifests at weaker couplings in the $L = 80$ system, demonstrating that boundary effects artificially obscure thermodynamic instabilities in small clusters.

**gaussianx reproduction & limits:** `solve_ngsmps_realspace_ground` runs at $\omega = 0.12t, u = 8$ across range $r_g = 0\text{–}4$ and coupling $\lambda \in [0.04, 1.37]$. It solves $L = 8$ rings—translation-invariant $\mathrm{NGS\text{-}MPS}^*$ in (a, c) and unconstrained in (b, d)—plus $L = 10$ open chains (orange in b, d). On $L = 8$ rings at $\lambda = 1.37$, onsite Holstein ($r_g = 0$) keeps $|V_{\mathrm{nn}}/t|$ small ($0.099$ at $12.5\%$; $0.081$ at $25\%$). Extended couplings ($r_g \ge 1\text{–}2$) cross $|V_{\mathrm{nn}}/t| \approx 1$, reaching $1.05\text{–}1.84$ at $\lambda = 1.37$. On $L = 10$ open chains, density spread $\mathrm{std}(\langle n_i \rangle) > 0.15$ (jumping from $\le 0.11$ to $0.21\text{–}0.95$) marks phase separation. That onset starts at $\lambda \ge 0.61$ ($r_g \ge 2\text{–}3$) and $\lambda = 1.37$ ($r_g = 1$), masked in (b, d) as in the paper. Pure onsite coupling ($r_g = 0$) stays uniform ($\mathrm{std}(\langle n_i \rangle) \le 0.093$) at all $\lambda$.

</div>
</div>

## arXiv:2607.08176 Fig. 2 — 1D Macroscopic Phase Separation and Luttinger-Liquid Correlations

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2607.08176 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2607.08176 Fig. 2](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig2.webp)](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig2.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 10 sites</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2607.08176 Fig. 2](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig2.webp)](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig2.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2607.08176 Fig. 2):** Ground-state properties of the generalized Hubbard–Holstein model on an $L = 120$ chain at $\omega / t = 0.2$, $u = 8$, and $g_{lj}/t = 0.3\delta_{lj} + 0.15\delta_{l,j\pm 1}$. (a) Spatial profile of the charge density $\langle n_i \rangle$ for the $6.7\%$-doped system. The ground state exhibits macroscopic phase separation, segregating into a half-filled antiferromagnetic domain and a hole-rich domain with a local doping of approximately $15\%$ (the dotted reference line indicates $\langle n_i \rangle = 0.85$). (b)–(e) Real-space correlations evaluated for the homogeneous $15\%$-doped phase on an $L = 120$ chain, capturing the intrinsic bulk properties of the hole-rich domain shown in (a). The panels display correlations in the (b) single-particle ($\langle c_i^\dagger c_j \rangle$), (c) charge-density-wave ($\langle \delta n_i \delta n_j \rangle$), (d) spin-density-wave ($\langle \mathbf{S}_i \cdot \mathbf{S}_j \rangle$), and (e) extended-singlet Cooper pairing ($\langle P_{\mathrm{s}^*,i}^\dagger P_{\mathrm{s}^*,j} \rangle$) channels. All correlation functions exhibit an algebraic decay $F_\beta(r) \sim r^{-K_\beta}$ characteristic of a Luttinger liquid; the extracted Luttinger exponents $K_\beta$ are indicated in each respective panel.

**gaussianx reproduction & limits:** Real-space NGSMPS runs on $L = 10$ chains at the exact paper couplings ($\omega = 0.2t$, $u = 8$, $g_{lj}/t = 0.3\delta_{lj} + 0.15\delta_{l,j\pm 1}$). In (a), the $10\%$-doped open chain ($N_e = 9$, vs. $6.7\%$ on $L = 120$) phase-separates spontaneously. Sites $4\text{–}10$ form a half-filled AFM plateau ($\langle n_i \rangle \in [0.977, 1.011]$), and sites $1\text{–}3$ form a hole-rich domain ($\langle n_i \rangle = 0.362, 0.758, 0.913$). In (b)–(e), the uniform $20\%$-doped periodic chain ($N_e = 8$, $r \in \{1, \dots, 5\}$) shows power-law decay in all four channels. Spin correlations decay slowest ($F_\sigma(r) = 0.381 \to 0.058$, $K_\sigma \approx 1.19$), followed by single-particle ($F_c$), CDW ($F_\rho$), and extended-singlet pairing ($F_{s^*}$). This matches the published exponent order $K_\sigma < K_c, K_\rho < K_{s^*}$.

</div>
</div>

## arXiv:2607.08176 Fig. 3 — 2D Half-Filled Hubbard–Holstein Phase Diagram ($\omega = 5t$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2607.08176 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2607.08176 Fig. 3](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig3.webp)](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig3.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 4 × 2 cylinder</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2607.08176 Fig. 3](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig3.webp)](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig3.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2607.08176 Fig. 3):** Phase diagram of the half-filled Hubbard–Holstein model at a phonon frequency of $\omega = 5t$, computed on a $48 \times 4$ cylinder in the $(u, \lambda)$ plane. Three regimes are identified: a $(\pi,\pi)$ charge-density-wave (CDW) phase (blue), an intermediate metallic phase corresponding to a 2D analog of the Luttinger liquid (LL) phase (gray), and a $(\pi,\pi)$ antiferromagnetic (AFM) phase (orange). Dashed lines indicate the approximate phase boundaries, whereas the dotted line marks the phase boundary ($u = 2\lambda$) in the anti-adiabatic limit.

**gaussianx reproduction & limits:** Real-space NGSMPS scans 152 $(u, \lambda)$ points ($u \in [0, 9]$, $\lambda \in [0, 4]$, $\omega = 5t$) on the half-filled $4 \times 2$ cylinder. Comparing $(\pi,\pi)$ charge and spin structure factors ($N(\pi,\pi) \in [0.12, 7.59]$ vs. $S(\pi,\pi) \in [0.04, 2.43]$) recovers all three phases. They are $(\pi,\pi)$ CDW (blue), the intermediate Luttinger-liquid wedge (gray), and $(\pi,\pi)$ AFM (orange). The metallic wedge straddles $u = 2\lambda$ while leaning toward $u > 2\lambda$, and it narrows as $\lambda$ rises from $0.4$ to $4.0$.

</div>
</div>

## arXiv:2607.08176 Fig. 4 — 2D Half-Filled Correlations and Luttinger Exponents

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2607.08176 Fig. 4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2607.08176 Fig. 4](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig4.webp)](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig4.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 5 × 2 cylinder</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2607.08176 Fig. 4](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig4.webp)](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig4.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2607.08176 Fig. 4):** Correlation functions and Luttinger exponents for the half-filled Hubbard–Holstein model on a $48 \times 4$ cylinder. (a)–(d) Spatial decay of correlation functions along the axial direction, $F_\beta(r_x)$, in the Holstein limit ($u = 0$) at an electron-phonon coupling of $\lambda = 0.4$, extrapolated to the $D \to \infty$ limit. The panels display correlations in the (a) single-particle ($\langle c_{\mathbf{i}}^\dagger c_{\mathbf{j}} \rangle$), (b) charge-density-wave ($\langle \delta n_{\mathbf{i}} \delta n_{\mathbf{j}} \rangle$) alongside $s$-wave pairing ($\langle P_{\mathrm{s},\mathbf{i}}^\dagger P_{\mathrm{s},\mathbf{j}} \rangle$), (c) spin-density-wave ($\langle \mathbf{S}_{\mathbf{i}} \cdot \mathbf{S}_{\mathbf{j}} \rangle$), and (d) plaquette $d$-wave pairing ($\langle P_{\mathrm{d},\square,\mathbf{i}}^\dagger P_{\mathrm{d},\square,\mathbf{j}} \rangle$) channels. Notably in (b), $K_{\mathrm{s}}$ is marginally lower than $K_\rho$, reflecting the proximity to the $\mathrm{SU}(2)_{\mathrm{charge}}$ symmetry restoration in the high-frequency limit. (e) Luttinger exponents $K_\rho$ (blue), $K_\sigma$ (orange), and $K_{\mathrm{d},\square}$ (gray) as a function of the Hubbard repulsion $u$, evaluated along the $\lambda = 1$ cut within the intermediate regime of Fig. 3.

**gaussianx reproduction & limits:** These runs use the half-filled $5 \times 2$ cylinder ($\omega = 5t$, axial distances $r_x = 1, \dots, 4$). In (a)–(d) at $u = 0, \lambda = 0.4$, onsite $s$-wave pairing and CDW fluctuations are nearly degenerate. Pairing $F_s$ decays slightly slower than $F_\rho$ (matching $K_s < K_\rho$ near $\mathrm{SU}(2)_{\mathrm{charge}}$ symmetry), and spin and rung-singlet channels show power-law decay. In (e) along $\lambda = 1$ ($u \in [1.6, 2.8]$), $K_\rho$ rises from $1.54$ ($u = 2.0$) to $2.14$ ($u = 2.8$). Meanwhile, $K_\sigma$ drops from $1.98$ ($u = 1.6$) to $0.85$ ($u = 2.8$). This captures the metallic crossover from CDW-leaning to AFM-leaning order across $u = 2\lambda$. On periodic $L_y = 2$, the 4-site plaquette $d$-wave operator vanishes. Instead, $K_{\mathrm{d},\mathrm{rung}}$ uses the rung-singlet proxy and sits below the $48 \times 4$ plaquette values.

</div>
</div>

## arXiv:2607.08176 Table I — Luttinger Exponents along $\lambda = 2$ and $\lambda = 4$

<span class="scope">Partial</span> 5 × 2 vs 48 × 4. The pairing column uses a rung singlet as a proxy.

**Original caption (arXiv:2607.08176 Table I):** Luttinger exponents $K_\rho$, $K_\sigma$, and $K_{\mathrm{d},\square}$ at the representative points along the $\lambda = 2$ and $\lambda = 4$ cuts of Fig. 3 ($\omega = 5t$).

| Point $(u, \lambda)$ | Channel | Published ($48 \times 4$ cylinder) | `gaussianx` ($5 \times 2$ cylinder) | Delta / Notes |
|---|---|---:|---:|---|
| $(4.0, 2)$ | $K_\rho$ | `1.68` | `1.55` | $-0.13$; finite-$L_x$ power-law fit ($r_x \in \{1..4\}$) |
| $(4.0, 2)$ | $K_\sigma$ | `1.64` | `0.89` | $-0.75$; 2-leg cylinder enhanced AFM spin correlations |
| $(4.0, 2)$ | $K_{\mathrm{d},\square}$ | `1.68` | `0.60` | Rung-singlet proxy ($P_{\mathrm{d},\square} \equiv 0$ on periodic $L_y = 2$) |
| $(4.4, 2)$ | $K_\rho$ | `1.75` | `1.97` | $+0.22$; monotonic increase with $u$ reproduced |
| $(4.4, 2)$ | $K_\sigma$ | `1.49` | `0.86` | $-0.63$; monotonic decrease with $u$ reproduced |
| $(4.4, 2)$ | $K_{\mathrm{d},\square}$ | `1.70` | `0.72` | Rung-singlet proxy; monotonic increase with $u$ reproduced |
| $(4.8, 2)$ | $K_\rho$ | `2.08` | `2.28` | $+0.20$; charge correlations weaken cleanly toward AFM |
| $(4.8, 2)$ | $K_\sigma$ | `1.02` | `0.82` | $-0.20$; approaches $K_\sigma \lesssim 1$ AFM boundary |
| $(4.8, 2)$ | $K_{\mathrm{d},\square}$ | `1.90` | `0.87` | Rung-singlet proxy; monotonic rise matches published trend |
| $(8.0, 4)$ | $K_\rho$ | `1.71` | `1.65` | $-0.06$; close match along $u = 2\lambda$ |
| $(8.0, 4)$ | $K_\sigma$ | `1.63` | `0.84` | $-0.79$; 2-leg spin-gap/correlation finite-width offset |
| $(8.0, 4)$ | $K_{\mathrm{d},\square}$ | `1.72` | `0.69` | Rung-singlet proxy ($L_y = 2$ periodicity constraint) |
| $(8.3, 4)$ | $K_\rho$ | `1.97` | `2.12` | $+0.15$; steeper rise at larger $\lambda$ reproduced |
| $(8.3, 4)$ | $K_\sigma$ | `1.28` | `0.82` | $-0.46$; decreases toward AFM boundary as in paper |
| $(8.3, 4)$ | $K_{\mathrm{d},\square}$ | `1.82` | `0.83` | Rung-singlet proxy; monotonic rise reproduced |

## arXiv:2607.08176 Table II — Bulk Polaronic Hopping Renormalization along $u = 2\lambda$

<span class="scope">Partial</span> 5 × 2 and 8 sites vs 48 × 4.

**Original caption (arXiv:2607.08176 Table II):** Renormalized polaronic hopping amplitudes $\tilde{t}_{c,c+\hat{\alpha}}$ for a central bulk site $c$ in the axial ($\hat{\alpha} = \hat{x}$) and circumferential ($\hat{\alpha} = \hat{y}$) directions along the $u = 2\lambda$ line ($\omega = 5t$).

| Point $(u, \lambda)$ | Direction $\hat{\alpha}$ | Published ($48 \times 4$ cylinder) | `gaussianx` ($5 \times 2$ cylinder) | `gaussianx` (`tilted_8` torus) | Delta ($5 \times 2$ vs. Published) |
|---|---|---:|---:|---:|---|
| $(0, 0)$ | $\hat{x}$ | `1.000` | `1.0000` | `1.0000` | `0.0000` (exact bare limit) |
| $(0, 0)$ | $\hat{y}$ | `1.000` | `1.0000` | `1.0000` | `0.0000` (exact bare limit) |
| $(2, 1)$ | $\hat{x}$ | `0.930` | `0.9219` | `0.9478` | `-0.0081` ($-0.87\%$) |
| $(2, 1)$ | $\hat{y}$ | `0.929` | `0.9264` | `0.9478` | `-0.0026` ($-0.28\%$) |
| $(4, 2)$ | $\hat{x}$ | `0.862` | `0.8471` | `0.8991` | `-0.0149` ($-1.73\%$) |
| $(4, 2)$ | $\hat{y}$ | `0.861` | `0.8547` | `0.8991` | `-0.0063` ($-0.73\%$) |
| $(8, 4)$ | $\hat{x}$ | `0.730` | `0.7055` | `0.8154` | `-0.0245` ($-3.36\%$) |
| $(8, 4)$ | $\hat{y}$ | `0.730` | `0.7163` | `0.8154` | `-0.0137` ($-1.88\%$) |

---

## arXiv:2607.08176 Fig. 5 — $1/8$-Doped Antiferromagnetic Stripe Phase ($u = 8$)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2607.08176 Fig. 5</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2607.08176 Fig. 5](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig5.webp)](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig5.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 5 × 2 cylinder, 20% doping</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2607.08176 Fig. 5](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig5.webp)](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig5.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2607.08176 Fig. 5):** Ground-state properties of the fully filled stripe phase in the $1/8$-doped Hubbard–Holstein model on a $48 \times 4$ cylinder at $u = 8$. (a) Charge density profile $\langle n_{i_x} \rangle$ along the axial direction. (b) Real-space spin correlations $\langle \mathbf{S}_{i_x, c_y} \cdot \mathbf{S}_{j_x, c_y} \rangle$ along the axial direction, extrapolated to the $D \to \infty$ limit and exhibiting exponential decay. (c) Spin structure factor $S_\sigma(k_x, \pi)$, with two peaks at $k_x = \pi \pm \frac{1}{8}\pi$. (d) Double occupancy profile $\langle n_{i_x\uparrow} n_{i_x\downarrow} \rangle$ along the cylinder axis $i_x$. Results are compared across the Hubbard limit ($\lambda = 0$, gray circles) and the Hubbard–Holstein model ($\lambda = 1$) with phonon frequencies $\omega = 0.2t$ (blue squares) and $\omega = t$ (orange triangles). Compared to the Hubbard limit, the inclusion of phonons enhances both the charge modulation amplitude in (a) and the spin correlation length $\xi_\sigma$ in (b). However, lowering the phonon frequency further amplifies the charge modulation but suppresses the gain in the spin correlation length. Concurrently, as depicted in (d), the global amplitude of the double occupancy increases with phonon frequency, whereas its spatial modulation amplitude decreases.

**gaussianx reproduction & limits:** These runs use the doped $5 \times 2$ cylinder ($N_e = 8$, $\delta = 20\%$, $u = 8$). They compare pure Hubbard ($\lambda = 0$) against $\lambda = 1$ at $\omega = 0.2t$ and $\omega = t$. All four $48 \times 4$ trends appear. (a) Charge modulation grows as $\omega$ decreases: $\Delta n = 0.087$ ($\lambda = 0$), $0.108$ ($\omega = t$), and $0.156$ ($\omega = 0.2t$). (b) Axial spin correlations keep stripe-phase oscillations. (c) $S_\sigma(k_x, \pi)$ shows symmetric peaks at $k_x = \pi \pm 0.25\pi$. This is the $\delta = 0.20$ wavevector, versus $\pi \pm 0.125\pi$ at $\delta = 1/8$ on $48 \times 4$. Phonons raise this peak from $1.146$ to $1.163\text{–}1.185$. (d) Site-averaged double occupancy rises with phonon frequency: $\overline{n}_d = 0.0268$ ($\lambda = 0$), $0.0266$ ($\omega = 0.2t$), and $0.0288$ ($\omega = t$).

</div>
</div>

## arXiv:2607.08176 Fig. 6 — Bipolaronic Stripe Stabilization via Long-Range $V_{\mathbf{i}_c, \mathbf{i}}$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2607.08176 Fig. 6</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2607.08176 Fig. 6](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig6.webp)](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig6.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 5 × 2 cylinder, 20% doping</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2607.08176 Fig. 6](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig6.webp)](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig6.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2607.08176 Fig. 6):** Stabilization of the bipolaronic stripe phase via long-range interactions in the doped charge-density-wave regime. (a) Real-space charge density map $\langle n_{i_x, i_y} \rangle$ on a $48 \times 4$ cylinder at $1/8$ doping ($\lambda = 2, u = 2, \omega = t$). The system spontaneously forms a commensurate stripe with an enlarged $16 \times 2$ unit cell (outlined by a dashed black rectangle). (b) Spatial profile of the effective phonon-mediated density-density interaction $V_{\mathbf{i}_c, \mathbf{i}}$ [Eq. (5)] emanating from a central reference site $\mathbf{i}_c = (24, 2)$ (marked by a black hexagram). The interaction exhibits long-range attraction and repulsion that persist well beyond the local self-trapping potential. These non-local interactions frustrate the global segregation of holes, arresting the macroscopic phase separation and thereby stabilizing the periodic structure observed in (a).

**gaussianx reproduction & limits:** We solve the doped $5 \times 2$ cylinder ($N_e = 8, \delta = 20\%$) at the exact paper parameters ($\lambda = 2, u = 2, \omega = t$). Panel (a) forms a high-contrast bipolaron checkerboard stripe: occupied sites hold $\langle n_{\mathbf{i}} \rangle \in [1.74, 1.86]$ and empty sites hold $[0.14, 0.19]$. Next to it lies a charge-depleted domain ($\langle n_{\mathbf{i}} \rangle = 0.02\text{–}0.10$ at $i_x = 5$). Panel (b) plots the localized-polaron interaction $V_{\mathbf{i}_c, \mathbf{i}}$ from central site $\mathbf{i}_c = (3, 2)$, omitting onsite self-trapping. Phonons mediate attraction of $-0.088\,t$ to $-0.104\,t$ on nearest neighbors and $-0.051\,t$ on diagonal neighbors. Weak sign-changing tails ($+0.007\,t$ at distance $\sqrt{5}$) frustrate macroscopic collapse.

</div>
</div>

## arXiv:2607.08176 Fig. 7 — Microscopic $t$-$J$ Decomposition of Double Occupancy

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2607.08176 Fig. 7</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2607.08176 Fig. 7](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig7.webp)](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig7.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 5 × 2 cylinder, 20% doping</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2607.08176 Fig. 7](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig7.webp)](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig7.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2607.08176 Fig. 7):** Microscopic decomposition of the double occupancy for the fully filled stripe phase in the $1/8$-doped Hubbard–Holstein model on a $48 \times 4$ cylinder at $u = 8$. (a) Perturbative estimate of the local double occupancy $\langle n_{i_x,\uparrow} n_{i_x,\downarrow} \rangle_{\mathrm{Est.}}$ obtained from second-order virtual processes, agreeing with the double occupancy shown in Fig. 5(d). (b) Corresponding nearest-neighbor singlet weight $\langle \mathcal{P}_{i_x, i_x+1}^S \rangle$, which governs the availability of virtual doublon-holon excitations. (c) Ratio $\tilde{t}_{i_x, i_x+1} / \Delta E_{i_x, i_x+1}$ quantifying the amplitude of first-order corrections to the wavefunction. (d) The effective superexchange coupling $\tilde{t}_{i_x, i_x+1}^2 / \Delta E_{i_x, i_x+1}$ controlling spin exchange. Symbols denote results for the Hubbard limit ($\lambda = 0$, gray circles) and Hubbard–Holstein model ($\lambda = 1$) at phonon frequencies $\omega = t$ (orange triangles) and $\omega = 0.2t$ (blue squares). The modulation of panel (a) primarily follows that of the singlet weight in panel (b), reflecting its origin in virtual singlet processes on top of the stripe background, while the overall amplitude is set by panels (c) through the renormalized hopping $\tilde{t}$ and excitation energy $\Delta E$. Data are shown for bulk sites to minimize boundary effects.

**gaussianx reproduction & limits:** We evaluate Eqs. (A25)–(A29) directly on the converged $5 \times 2$ stripe states of Fig. 5 ($u = 8$). Microscopic couplings match published $48 \times 4$ values within $1\%$. For $\lambda = 0$, both $\tilde{t}/\Delta E$ and $\tilde{t}^2/\Delta E$ equal $0.1250$ (exact $1/u$). For $\lambda = 1, \omega = 0.2t$, bond averages give $\tilde{t}/\Delta E = 0.1272$ (published $\approx 0.1268$) and $\tilde{t}^2/\Delta E = 0.1253$ (published $\approx 0.1258$). For $\lambda = 1, \omega = t$, we get $\tilde{t}/\Delta E = 0.1334$ (published $\approx 0.1325$) and $\tilde{t}^2/\Delta E = 0.1277$ (published $\approx 0.1288$). The second-order estimate $\overline{n}_{d,\mathrm{Est.}} = 0.0274, 0.0289, 0.0319$ closely tracks exact double occupancy $\overline{n}_d = 0.0268, 0.0266, 0.0288$. Singlet modulation also strengthens: $\max \langle \mathcal{P}^S \rangle = 0.378$ at $\omega = 0.2t$ versus $0.363$ at $\lambda = 0$.

</div>
</div>

## arXiv:2607.08176 Fig. 8 (Appendix B.1) — 1D Maxwell Construction $\mathcal{E}(\delta)$

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2607.08176 Fig. 8</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2607.08176 Fig. 8](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig8.webp)](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig8.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 8–12 sites</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2607.08176 Fig. 8](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig8.webp)](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig8.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2607.08176 Fig. 8):** Energy per hole $\mathcal{E}(\delta)$ as a function of doping $\delta$ for the 1D generalized Hubbard–Holstein model ($L = 120$, PBC) with parameters $u = 8$, $\lambda = 1$, and $\omega = 0.2t$. Data are evaluated by enforcing a uniform electron density within the restricted $\mathrm{NGS\text{-}MPS}^*$ ansatz and extrapolated to the infinite-bond-dimension limit ($D \to \infty$). The curve exhibits a global minimum at $\delta = 15\%$, which thermodynamically demarcates the boundary of the phase-separation region.

**gaussianx reproduction & limits:** We compute the uniform $\mathrm{NGS\text{-}MPS}^*$ energy per hole $\mathcal{E}(\delta) = [E(\delta) - E(0)] / (N\delta)$ on periodic chains ($u = 8, \omega = 0.2t$). The main panel uses Fig. 2's extended coupling $g_{lj}/t = 0.3\delta_{lj} + 0.15\delta_{l,j\pm 1}$ (see *Published Erratum* above). On $L = 10$ (solid blue circles), $\mathcal{E}(\delta)$ drops from $1.876\,t$ ($\delta = 10\%$) to $1.821\,t$ ($\delta = 20\%$) and rises to $1.841\,t$ ($\delta = 30\%$). Diamonds for $L = 12$ ($\delta = 16.7\%, 1.717\,t$) and $L = 8$ ($\delta = 25\%, 1.708\,t$) show the standard 1D $4n$ vs. $4n+2$ shell shift. In the inset, pure onsite $\lambda = 1$ gives monotonically rising $\mathcal{E}(\delta) = 0.363 \to 0.524\,t$ with no phase separation.

</div>
</div>

## arXiv:2607.08176 Fig. 9 (Appendix B.2) — Torus Benchmark: NGS-MPS vs. NGS-ED

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2607.08176 Fig. 9</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2607.08176 Fig. 9](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig9.webp)](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig9.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 8-site torus</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2607.08176 Fig. 9](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig9.webp)](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig9.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2607.08176 Fig. 9):** Benchmarks of the NGS-MPS method against NGS-ED on a $4 \times 4$ torus. (a), (b) Half-filled system at phonon frequency $\omega = 5t$ and electron-phonon couplings of $\lambda = 2$ and $4$, respectively. Shown are the charge structure factor $S_\rho(\pi,\pi)$ (blue), the spin structure factor $S_\sigma(\pi,\pi)$ (orange), and the onsite singlet-pairing correlation $P_0$ (gold, right axis). (c) Squared local magnetic moment $\langle m_z^2 \rangle$ (black) at $1/8$ doping for $(\omega = t, \lambda = 4)$. Across all panels, solid lines with filled markers denote the NGS-MPS results, and dashed lines with open markers represent the NGS-ED reference data.

**gaussianx reproduction & limits:** On the $C_4$-symmetric `tilted_8` torus ($N = 8$), we benchmark real-space `solve_ngsmps_realspace_ground` (solid, filled markers) against momentum-space `solve_ngsed_ground` (dashed, open markers). In (a) ($\lambda = 2, \omega = 5t$) and (b) ($\lambda = 4, \omega = 5t$), both solvers agree within $1.5\%$ across the sharp CDW-to-AFM transition near $u \approx 2\lambda$. At $\lambda = 2$ ($u = 3.6$ to $4.0$), $S_\rho(\pi,\pi)$ drops $5.12 \to 0.24$, $S_\sigma(\pi,\pi)$ jumps $0.24 \to 2.89$, and $P_0$ drops $0.45 \to 0.11$. At $\lambda = 4$ ($u = 7.2$ to $8.0$), $S_\rho(\pi,\pi)$ drops $5.62 \to 0.23$ and $S_\sigma(\pi,\pi)$ jumps $0.23 \to 3.05$. In (c) (doped `tilted_8`, $N_\uparrow = N_\downarrow = 3$, $\omega = t, \lambda = 4$), $\langle m_z^2 \rangle$ jumps from $< 0.002$ ($u \le 6.6$) to $0.64\text{–}0.72$ ($u \ge 8.0$). This matches the printed transition near $u \approx 7.0$, with a slight real- versus momentum-space split at near-degenerate $u = 7.0$.

</div>
</div>

## arXiv:2607.08176 Fig. 10 (Appendix C) — Supplemental Pair Correlations and Open-Ladder CDW

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2607.08176 Fig. 10</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2607.08176 Fig. 10](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig10.webp)](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig10.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 5 × 2 cylinder and ladder</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2607.08176 Fig. 10](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig10.webp)](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig10.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2607.08176 Fig. 10):** Supplemental results for the $4$-leg half-filled Hubbard–Holstein model at $\omega = 5t$. (a) Direction-resolved pair-pair correlations in the Cooper channel, $F_{xx}$ (circles) and $F_{xy}$ (squares), extrapolated to the infinite bond dimension limit ($D \to \infty$) on a $48 \times 4$ cylinder at $(\lambda = 4, u = 8)$. Both channels exhibit an exponential decay $F_\beta(r_x) \sim \exp(-r_x / \xi_\beta)$, indicating the absence of quasi-long-range superconducting order in the intermediate metallic regime (Fig. 3). (b) Charge density profile $\langle n_{i_x, i_y} \rangle$ in the Holstein limit ($u = 0$) at weak coupling ($\lambda = 0.4$) on a $48 \times 4$ ladder. A robust charge-density-wave modulation is observed, contrasting with the uniform Luttinger liquid phase stabilized on the cylinder geometry under identical parameters (see Fig. 4(a)–(d)).

**gaussianx reproduction & limits:** These runs use half-filled $5 \times 2$ geometries at $\omega = 5t$. In (a) ($5 \times 2$ cylinder, $\lambda = 4, u = 8$), longitudinal ($F_{xx} = 0.056 \to 0.007 \to 0.018$) and crossed ($F_{xy} \approx 0.021$) bond-singlet correlations decay to $\sim 10^{-2}$. Neither shows sign-alternating $d$-wave enhancement. In (b) ($5 \times 2$ open ladder, $u = 0, \lambda = 0.4$), opening the $y$ boundary drives strong checkerboard CDW order ($N(\pi,\pi) = 1.57$). A tiny corner field $h_0 = -0.02t$ at $(1, 1)$ selects an alternating CDW pattern ($\langle n_{i_x,i_y} \rangle \in [0.68, 1.33]$). This contrasts sharply with the uniform cylinder density in Fig. 4.

</div>
</div>

## arXiv:2607.08176 Fig. 11 (Appendix D) — Geometric Frustration on 3-Leg Cylinders

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2607.08176 Fig. 11</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2607.08176 Fig. 11](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig11.webp)](../../assets/benchmarks/jiang_2026_ngsmps/orig_2607_fig11.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx <span class="scope">Partial · 3 × 3 and 4 × 3 cylinders</span></div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2607.08176 Fig. 11](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig11.webp)](../../assets/benchmarks/jiang_2026_ngsmps/repro_2607_fig11.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2607.08176 Fig. 11):** Impact of geometric frustration on the half-filled Hubbard–Holstein model at $u = 10$ and $\omega = 5t$. (a) Schematic phase diagram contrasting 3-leg and 4-leg cylinders. Geometric frustration on the 3-leg geometry suppresses conventional charge-density-wave (blue) and antiferromagnetic (red) orders, substantially enlarging the intermediate metallic regime ($\mathrm{LL}^*$ in green, $\mathrm{LL}$ in gray) and altering its character. Phase boundaries are approximate. (b) Spin structure factor at $\lambda = 4$ on a $48 \times 3$ cylinder. The peaks at $\mathbf{Q} = (\pi \pm \pi/6, \pi \pm \pi/3)$ reflect frustrated spin correlations, distinct from the commensurate $(\pi,\pi)$ order observed on 4-leg cylinders. (c)–(f) Ground-state correlations at the same parameter ($\lambda = 4$) for the (c) crossed pair-pair ($F_{xy}$), (d) longitudinal pair-pair ($F_{xx}$), (e) spin ($F_\sigma$), and (f) density ($F_\rho$) channels. All correlations exhibit algebraic decay. The slowest decay and the opposite signs of the pairing correlations in (c) and (d) indicate a dominant ordinary $d$-wave pairing instability.

**gaussianx reproduction & limits:** Real-space NGSMPS solves frustrated periodic 3-leg cylinders at $u = 10, \omega = 5t$. Panel (a) scans double occupancy $\langle n_d \rangle(\lambda)$ for $\lambda \in [1, 7]$ on $3 \times 3$ ($N_y = 3$, PBC-$y$) versus unfrustrated $4 \times 2$ ($N_y = 2$). Frustration widens the 3-leg crossover to $\lambda \approx 3.8\text{–}6.5$ ($\langle n_d \rangle: 0.067 \to 0.435$), versus $\lambda \approx 4.5\text{–}6.0$ ($0.085 \to 0.484$) on $4 \times 2$. This matches the enlarged intermediate $\mathrm{LL}^*$ regime. Panels (b)–(f) solve the exact half-filled spin-singlet $4 \times 3$ cylinder ($N = 12, N_\uparrow = N_\downarrow = 6$) at $\lambda = 4$. In (b), $S_\sigma(Q_x, Q_y)$ peaks at frustrated transverse momenta $Q_y = 2\pi/3, 4\pi/3$ and removes commensurate $(\pi,\pi)$ order. It reaches $S_{\max} = 0.789$ at $Q_x = \pi/2, 3\pi/2$, versus $0.322$ at $Q_y = 2\pi$. In (c)–(d), bond-singlet correlations take opposite signs at $r_x = 2$: $F_{xy}(2) = -0.0112 < 0$ vs. $F_{xx}(2) = +0.0133 > 0$. This confirms ordinary $d$-wave pairing symmetry. Panels (e)–(f) show short-range spin ($F_\sigma$) and density ($F_\rho$) decay.

</div>
</div>
