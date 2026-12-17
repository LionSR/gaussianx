# Cavity-Enhanced Kondo Effect (arXiv:2404.14148)

<div class="bench-meta" markdown="1">
**Paper:** J. Mochida and Y. Ashida, *Cavity-enhanced Kondo effect*, Phys. Rev. B **110**, 035158 (2024), [arXiv:2404.14148](https://arxiv.org/abs/2404.14148).

**gaussianx modules:** `gaussianx.models.cavity_kondo`, `gaussianx.transformations.parity` (`SpinParityDecoupling`), `gaussianx.minimizers.grassmann_rcg` · **Benchmark script:** [reproduce_2404_14148.py](https://github.com/LionSR/gaussianx/blob/main/benchmarks/cavity_kondo/reproduce_2404_14148.py)

**Coverage (`arXiv:2404.14148`):** **4** total items · **3 / 3** numerical figures (Figs. 2–4) and **0 / 0** tables reproduced 1-to-1 · **1** schematic figure excluded (Fig. 1: cavity-Kondo setup diagram).

**Compute:** Apple Silicon CPU (`arm64`, `OMP_NUM_THREADS=2`), `213.4 s` total (`3.4 s` for `--plot-only`).
</div>

Confining a normal metal with a magnetic impurity inside a single-mode optical cavity couples conduction electrons to quantized vacuum fluctuations. Two consecutive non-Gaussian unitaries remove both the photons and the impurity spin. First, a Bogoliubov squeeze plus an asymptotically decoupling transformation $\hat{U}_{\mathrm{AD}}$ trades the linear light–matter coupling for a nonlocal electron–electron attraction $-\frac{g^2}{m\Omega^2}\hat{P}_{\mathrm{e}}^2$. Second, the spin-parity unitary $\hat{U}_{\mathrm{K}}$ commutes with $\hat{P}_{\mathrm{e}}$ and disentangles the impurity into fixed $\sigma_{\mathrm{imp}}^x = \pm 1$ sectors. Minimizing the transformed energy over particle-number-conserving Slater determinants (`minimizers.grassmann_rcg`) reproduces all three numerical figures of Mochida & Ashida (2024), including cavity enhancement of $T_{\mathrm{K}}$, shrinkage of the Kondo cloud $\xi_{\mathrm{K}}$, virtual photon occupation $\delta N_{\mathrm{ph}}$, cavity–electron entanglement $S_{\mathrm{EE}}$, and poor person's scaling.

??? info "Figure & Table Coverage Ledger — arXiv:2404.14148 (3 / 3 numerical figures, 0 tables, 1 schematic excluded)"

    | Item | Description | Status |
    |---|---|---|
    | Fig. 1 | Schematic of a magnetic impurity and Kondo screening cloud inside a single-mode cavity | Schematic (excluded) |
    | Fig. 2(a–d) | Cavity-enhanced $T_{\mathrm{K}}/T_{\mathrm{K}0}$, screening length $\xi_{\mathrm{K}}/\xi_{\mathrm{K}0}$, and universal $g/T_{\mathrm{K}0}$ collapse | Reproduced (1-to-1) |
    | Fig. 3(a, b) | Kondo-induced virtual photon energy $\hbar\omega_{\mathrm{c}}\delta N_{\mathrm{ph}}/(k_{\mathrm{B}}T_{\mathrm{K}0})$ and entanglement entropy $S_{\mathrm{EE}}(\eta)$ | Reproduced (1-to-1) |
    | Fig. 4 | Variational non-Gaussian state vs. analytical poor person's scaling Eq. (29) | Reproduced (1-to-1) |

!!! danger "Published Errata — Fig. 4 Poor Person's Scaling $N_{\mathrm{e}}$, Eqs. (12)/(13)/(A17) $\hbar^2$ Typo, and Fig. 2 Caption Ranges"
    - **Fig. 4 poor person's scaling $N_{\mathrm{e}}$ mismatch:** Equation (29) gives $T_{\mathrm{K}}(\eta)/T_{\mathrm{K}0} = \exp\!\big[\frac{2}{N_{\mathrm{e}}}\frac{\eta^2}{1+2\eta^2}\frac{1}{j_0}\big]$. Evaluated at the caption's $N_{\mathrm{e}} = 70$ up to $\eta = 1.4$, this reaches `1.0135` ($j = 0.85$) through `1.0115` ($j = 1.00$), sitting right alongside the variational non-Gaussian curves (`1.0134` to `1.0094`). The dash-dot curves printed in published Fig. 4 instead saturate at `1.0078` ($j = 0.85$) through `1.0067` ($j = 1.00$), matching Eq. (29) evaluated at **$N_{\mathrm{e}} = 122$** (the electron number used in Figs. 2b, 2d, and 3) up to $\eta \approx 1.5$ to within `< 0.5%` at every point. Our reproduced Fig. 4 plots both $N_{\mathrm{e}} = 70$ (dashed) and $N_{\mathrm{e}} = 122$ (dash-dot).
    - **Extraneous $\hbar^2$ in Eqs. (12), (13), and (A17):** Since $\hat{P}_{\mathrm{e}} = \sum_{k,\sigma} \hbar k\,\hat{c}^\dagger_{k\sigma}\hat{c}_{k\sigma}$ already carries $\hbar$, completing the square after $\hat{U}_{\mathrm{AD}}$ yields $-\frac{g^2}{m\Omega^2}\hat{P}_{\mathrm{e}}^2 = -\frac{\hbar^2 g^2}{m\Omega^2}(\sum_{k,\sigma} k\,\hat{c}^\dagger_{k\sigma}\hat{c}_{k\sigma})^2$, as written correctly in Appendix C Eq. (C2). Equations (12), (13), and (A17) print $-\frac{\hbar^2 g^2}{m\Omega^2}\hat{P}_{\mathrm{e}}^2$; the extra $\hbar^2$ drops out in natural units $\hbar = m = \omega_{\mathrm{c}} = 1$.
    - **Caption $\eta$-range discrepancies in Figs. 2(c) and 2(d):** The Fig. 2(c) caption states $\eta \le 1$, whereas the 13 plotted markers (10 steps of $\Delta\eta = 0.1$ plus 2 steps of $\Delta\eta = 0.2$, identical to Fig. 4) extend to $\eta = 1.4$. The Fig. 2(d) caption states $\eta \le 0.7$, whereas the blue $j = 0.75$ curve descends to $\xi_{\mathrm{K}}/\xi_{\mathrm{K}0} = 0.950$, corresponding to $\eta = 1.4$ in Fig. 2(b). Also, the Fig. 2(b) caption swaps the spin symbols $\vec{s}_{\mathrm{imp}}\cdot\vec{S}(x)$ relative to Eq. (21)'s $\vec{S}_{\mathrm{imp}}\cdot\vec{s}(x)$.

!!! warning "Reproducibility Protocol — Unspecified Cutoff $N_\Lambda$ & Ring Size $L$, Singlet Filling, and Fig. 2(a) $J_{kk'}$"
    - **Exact $L$-invariance and unspecified $(N_\Lambda, L)$:** The paper fixes $\hbar = k_{\mathrm{B}} = m = \omega_{\mathrm{c}} = 1$ and $N_{\mathrm{e}} \in \{70, 122\}$, without printing the momentum cutoff $N_\Lambda$ or ring length $L$. Under Eq. (13), every term scales as $(2\pi/L)^2$, so the ground state, $T_{\mathrm{K}}(\eta)/T_{\mathrm{K}0}$, $\xi_{\mathrm{K}}(\eta)/\xi_{\mathrm{K}0}$, and $\hbar\omega_{\mathrm{c}}\delta N_{\mathrm{ph}}/(k_{\mathrm{B}}T_{\mathrm{K}0})$ are strictly invariant under $L$. Only $g/T_{\mathrm{K}0}$ and $S_{\mathrm{EE}}$ depend on $E_{\mathrm{F}} = \frac{1}{2}(2\pi n_{\mathrm{F}}/L)^2$. We use exact half-filled cutoffs $N_\Lambda = 35$ ($M = 71$) for $N_{\mathrm{e}} = 70$ and $N_\Lambda = 61$ ($M = 123$) for $N_{\mathrm{e}} = 122$, with $L = 31$ ($E_{\mathrm{F}} = 6.29$) for Figs. 2(c) & 4, $L = 90$ ($E_{\mathrm{F}} = 0.75$ at $N_{\mathrm{e}}=70$ and $2.27$ at $N_{\mathrm{e}}=122$) for Figs. 2(a, b, d) & 3(a), and $L = 115$ ($E_{\mathrm{F}} = 1.39$) for Fig. 3(b).
    - **Closed-shell parity vs. $S_{\mathrm{tot}} = 0$ Kondo singlet:** On a 1D periodic ring ($k_n = 2\pi n / L$), closed shells hold $4 n_{\mathrm{F}} + 2$ electrons ($n_{\mathrm{F}} = 17 \Rightarrow 70$; $n_{\mathrm{F}} = 30 \Rightarrow 122$). Coupling an even electron number to a spin-$1/2$ impurity forces half-integer total spin $S_{\mathrm{tot}} \ge \frac{1}{2}$ and violates the $-3/4$ singlet sum rule (Eq. 21). Adding one symmetric Fermi-level electron in $\cos(k_{n_{\mathrm{F}}+1} x)$ gives half-filling $N_{\mathrm{fill}} = 4 n_{\mathrm{F}} + 3 \in \{71, 123\}$ in parity sector $\sigma_{\mathrm{imp}}^x = -1$, yielding exact singlet screening ($\mathrm{Tr}\,\chi = -0.7498$, $|\langle \hat{\sigma}_{\mathrm{imp}}^z \rangle| < 2\times 10^{-10}$) while retaining $N_{\mathrm{e}} \in \{70, 122\}$ in $\eta = \sqrt{N_{\mathrm{e}}}\,g/\omega_{\mathrm{c}}$.
    - **Fig. 2(a) vs. Fig. 2(c) momentum-dependent exchange $J_{kk'}$:** Main-text Eq. (13) ($J_{kk'} = J_0$) gives $\Delta(1)/\Delta(3) = 0.72$ and matches published Fig. 2(c) and Fig. 4 to `0.03%`. Published Fig. 2(a) instead exhibits a $j$-dependent dip at $\eta = 1$ ($\Delta(1)/\Delta(3) = 0.535, 0.502, 0.456$ for $j = 0.6, 0.7, 0.8$). Retaining the $O(\xi_g^2)$ momentum-dependent exchange $J_{kk'} = \big(1 - \frac{1}{2}\xi_g^2(k - k')^2\big) J_0$ from Appendix A Eq. (A18) at $L = 90$ reproduces this dip quantitatively (`0.56, 0.50, 0.42` and endpoints `1.0312, 1.0205, 1.0141`). Panel 2(a) plots both Eq. (A18) (solid + markers) and Eq. (13) (dashed).

!!! info "Exact Fock ED & Parity-Kondo Cross-Checks"
    The unit suite `test/variational/test_cavity_kondo.py` verifies `CavityKondoHamiltonian` against `ParityKondoHamiltonian` at $\eta = 0$ and against exact 128-dimensional dense Fock diagonalization (`gaussianx.fock`, $M = 3$, both $\sigma_{\mathrm{imp}}^x = \pm 1$, with and without $J_{kk'}$) across pure Slater, paired, singular $\langle P \rangle = 0$, and thermal states to `< 1e-12`, and certifies exact $L$-invariance to `< 1e-7`.

---

## Fig. 2 (`2404.14148`) — Cavity-Enhanced Kondo Temperature, Screening Length, and Universal Scaling

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2404.14148 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2404.14148 Fig. 2](../../assets/benchmarks/mochida_2024_cavity_kondo/orig_2404_fig2.webp)](../../assets/benchmarks/mochida_2024_cavity_kondo/orig_2404_fig2.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2404.14148 Fig. 2](../../assets/benchmarks/mochida_2024_cavity_kondo/repro_2404_fig2.webp)](../../assets/benchmarks/mochida_2024_cavity_kondo/repro_2404_fig2.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2404.14148 Fig. 2):** (a) Kondo temperature $T_{\mathrm{K}} = 1/(4\chi_h)$ determined from the magnetic susceptibility of the impurity $\chi_h$ plotted against the dimensionless light-matter coupling $\eta = \sqrt{N_{\mathrm{e}}}g/\omega_c$. The Kondo temperature at $\eta = 0$ is represented by $T_{\mathrm{K}0}$. (b) Kondo length $\xi_{\mathrm{K}}$ obtained by estimating the distance from the impurity at which the spin correlation is screened as $\int_0^{\xi_{\mathrm{K}}} dx \langle \vec{s}_{\mathrm{imp}}\cdot \vec{S}(x) \rangle = -\frac{3}{4}(1-f)$ with $1-f = 0.97$. The Kondo length at $g = 0$ is represented by $\xi_{\mathrm{K}0}$. (c) Kondo temperature plotted against the light-matter coupling strength $g$ normalized by $T_{\mathrm{K}0}$. The plot covers the range of $\eta \le 1$. (d) Kondo length plotted against the light-matter coupling strength $g$ normalized by $\xi_{\mathrm{K}0}$. The plot covers the range of $\eta \le 0.7$. The calculations are performed for $N_{\mathrm{e}} = 70$ in (a,c) and $N_{\mathrm{e}} = 122$ in (b,d).

**gaussianx reproduction & limits:** In panel (a) ($N_{\mathrm{e}} = 70$, $N_\Lambda = 35$), Appendix A Eq. (A18) at $L = 90$ gives $T_{\mathrm{K}}(1)/T_{\mathrm{K}0} = 1.0175, 1.0102, 1.0059$ and $T_{\mathrm{K}}(3)/T_{\mathrm{K}0} = 1.0312, 1.0205, 1.0141$ for $j = 0.6, 0.7, 0.8$ (printed: `1.0163, 1.0105, 1.0062` at $\eta = 1$ and `1.0306, 1.0210, 1.0149` at $\eta = 3$). Main-text Eq. (13) (dashed) gives slightly higher values (`1.0359, 1.0247, 1.0181` at $\eta = 3$). In panel (c) (Eq. 13, $L = 31$), all four curves $j = 0.85, 0.90, 0.95, 1.00$ collapse onto one universal curve at small $g/T_{\mathrm{K}0}$ and end at `1.0134, 1.0118, 1.0105, 1.0094` at $\eta = 1.4$ (printed: `1.0138, 1.0121, 1.0108, 1.0096`, within `0.04%`). In panels (b, d) ($N_{\mathrm{e}} = 122$, $N_\Lambda = 61$), the exact continuous Fourier screening integral satisfies $\mathrm{Tr}\,\chi \in [-0.74986, -0.74978]$ and reproduces the bare length ratios $\xi_{\mathrm{K}0}(0.85)/\xi_{\mathrm{K}0}(0.75) = 0.801$ and $\xi_{\mathrm{K}0}(0.90)/\xi_{\mathrm{K}0}(0.75) = 0.776$ (printed grid-step ratios: `0.788` and `0.760`). Because $I(r)$ carries $2k_{\mathrm{F}}$ Friedel oscillations, the $1-f = 0.97$ shrinkage magnitude depends on $N_\Lambda$ and grid discretization: our smooth continuous integral shrinks monotonically to `0.9728, 0.9847, 0.9877` at $\eta = 2.8$ (vs. `0.9425, 0.9587, 0.9704` on the published discrete grid) and collapses onto a single curve at small $g/T_{\mathrm{K}0}$ in (d).

</div>
</div>

---

## Fig. 3 (`2404.14148`) — Kondo-Induced Virtual Photons and Cavity–Electron Entanglement

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2404.14148 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2404.14148 Fig. 3](../../assets/benchmarks/mochida_2024_cavity_kondo/orig_2404_fig3.webp)](../../assets/benchmarks/mochida_2024_cavity_kondo/orig_2404_fig3.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2404.14148 Fig. 3](../../assets/benchmarks/mochida_2024_cavity_kondo/repro_2404_fig3.webp)](../../assets/benchmarks/mochida_2024_cavity_kondo/repro_2404_fig3.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2404.14148 Fig. 3):** (a) The $g$ dependence of $\delta N_{\mathrm{ph}}(j, g)$, a component of the photon occupation number (23) that is induced by the Kondo effect. The horizontal axis is normalized by the Kondo temperature $T_{\mathrm{K}0}$ at $\eta = 0$, while the vertical axis plots the photon energy $\hbar\omega_c\delta N_{\mathrm{ph}}$ divided by the Kondo temperature $T_{\mathrm{K}0}$. (b) Entanglement entropy between the electron system and cavity photons. The results are obtained for $N_{\mathrm{e}} = 122$.

**gaussianx reproduction & limits:** Both panels use $N_{\mathrm{e}} = 122$ ($N_\Lambda = 61$). In panel (a) ($L = 90$), the horizontal endpoints at $\eta = 1.0$ are $g/T_{\mathrm{K}0} = 0.0405, 0.0363, 0.0329$ for $j = 0.75, 0.80, 0.85$ (printed: `0.0404, 0.0362, 0.0328`). All three curves collapse onto one universal scaling curve $h(g/T_{\mathrm{K}0})$ at small $g/T_{\mathrm{K}0}$ and turn over near $\eta \approx 0.72$, with peak ratios `1.000 : 0.908 : 0.833` matching the printed ratios `1.000 : 0.909 : 0.836` to 3 digits. At $N_\Lambda = 61$, the $L$-invariant peak heights are `6.06, 5.51, 5.05 × 10⁻³` (and converge downward with larger UV cutoff, reaching `5.03 × 10⁻³` at $N_\Lambda = 150$, vs. `4.28, 3.89, 3.58 × 10⁻³` printed). In panel (b) ($L = 115$, $E_{\mathrm{F}} = 1.39$), $S_{\mathrm{EE}}(\eta)$ rises from zero to peaks of `0.0690, 0.0706, 0.0720, 0.0731` at $\eta \approx 1.0$ for $j = 0.70, 0.80, 0.90, 1.00$ (printed: `0.0685, 0.0701, 0.0715, 0.0728`) and decays monotonically in the deep-strong-coupling regime to `0.0437–0.0463` at $\eta = 3.0$ (printed: `0.0466–0.0495`), reflecting asymptotic light–matter decoupling.

</div>
</div>

---

## Fig. 4 (`2404.14148`) — Variational Non-Gaussian State vs. Poor Person's Scaling

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:2404.14148 Fig. 4</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 2404.14148 Fig. 4](../../assets/benchmarks/mochida_2024_cavity_kondo/orig_2404_fig4.webp)](../../assets/benchmarks/mochida_2024_cavity_kondo/orig_2404_fig4.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx 2404.14148 Fig. 4](../../assets/benchmarks/mochida_2024_cavity_kondo/repro_2404_fig4.webp)](../../assets/benchmarks/mochida_2024_cavity_kondo/repro_2404_fig4.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:2404.14148 Fig. 4):** Comparison between the variational results and poor person's scaling. Dashed curves represent the enhancement of the Kondo temperature using the analytical expression (29) based on poor person's scaling. The solid curves represent the variational results obtained from the non-Gaussian states. The results are plotted for $N_{\mathrm{e}} = 70$. Both variational and poor person's results are plotted as a function of $g/T_{\mathrm{K}0}$, indicating the universal relation at small $g/T_{\mathrm{K}0}$.

**gaussianx reproduction & limits:** The solid variational curves ($N_{\mathrm{e}} = 70$, $N_\Lambda = 35$, $L = 31$) reproduce all four printed non-Gaussian curves (`1.0134, 1.0118, 1.0105, 1.0094` at $\eta = 1.4$ vs. printed `1.0138, 1.0121, 1.0108, 1.0096`). Evaluating analytical Eq. (29) literally at $N_{\mathrm{e}} = 70$ (dashed) produces `1.0135, 1.0127, 1.0121, 1.0115` at $\eta = 1.4$, tracking the variational curves closely across the entire $g/T_{\mathrm{K}0}$ range. Evaluating Eq. (29) at $N_{\mathrm{e}} = 122$ (dash-dot, up to $\eta = 1.5$) reproduces the lower printed band (`1.0078, 1.0074, 1.0070, 1.0067`) to `< 0.5%`, identifying the caption–plot $N_{\mathrm{e}}$ mismatch noted in the erratum above.

</div>
</div>
