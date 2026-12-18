# Collective modes in the Fermi–Hubbard model { #fermihubbard-dispersion-relations-generalized-rpa-arxiv12055113 }

<!-- illustration: dispersion -->

GaussianX finds excitation energies from small oscillations around the ground state. Coupling the momentum blocks restores gapless sound and spin waves that independent blocks miss.

<div class="bench-meta" markdown="1">
<details markdown="1">
<summary>Kraus & Osborne (2012) · Method and code</summary>

**Paper:** C. V. Kraus & T. J. Osborne, *Generalized Hartree–Fock theory for the dispersion relations of interacting fermionic lattice systems*, Phys. Rev. B **88**, 195126 (2013), [arXiv:1205.5113](https://arxiv.org/abs/1205.5113) (tracking issue [#123](https://github.com/LionSR/gaussianx/issues/123); verified `1205.5113v1` errata audit [#124](https://github.com/LionSR/gaussianx/issues/124)).

Linearizing the fermionic Gaussian time-dependent variational principle (TDVP, or Gaussification, $\dot{\Gamma} = 4[h^{(6)}(\Gamma), \Gamma]$) around the stationary state $\Gamma_0$ gives the generalized random-phase approximation (RPA) for collective modes and two-quasiparticle excitations.

On translation-invariant 2D spin-$1/2$ Hubbard lattices, the full linearized TDVP separates by total momentum transfer $\mathbf{Q}$. The $\mathcal{O}(N)$ low-rank Woodbury solver (`gaussianx.observable.fermion_rpa`) matches dense `gaussianx.observable.tangent.linearize` to machine precision on small lattices and runs on $31 \times 31$ and $32 \times 32$ grids.

The comparison uses the paper’s per-$\mathbf{k}$ truncation to independent $(\mathbf{k}, -\mathbf{k})$ blocks (`1205.5113` Tables I–IV and Figs. 1–3) and full momentum-coupled RPA for the Anderson–Bogoliubov sound and Néel antiferromagnetic magnon Goldstone modes.

**gaussianx modules:** `gaussianx.observable.fermion_rpa`, `gaussianx.observable.tangent`, `gaussianx.models.kraus_dispersion`, `gaussianx.models.kraus_hubbard` · **Benchmark scripts:** [benchmarks/kraus_dispersion](https://github.com/LionSR/gaussianx/tree/main/benchmarks/kraus_dispersion)

**Compute:** Single Apple Silicon CPU workstation (`arm64`, `float64`) — `84.36 s` total end-to-end wall time for `benchmarks/kraus_dispersion/reproduce_1205_5113.py` (TDVP vs. $\mathcal{O}(N)$ Woodbury RPA validation, $31\times 31$ attractive & repulsive gHFT dispersions, $32\times 32$ Néel AFM spin-wave RPA path, CSV/NPZ export, and all 4 PDF/WebP figures).

</details>

</div>

??? guide "Figure guide"

    | Item | Description | Status |
    |---|---|---|
    | Fig. 1 | Variational TDVP manifold schematic (`TDVP.pdf`) | Schematic (paired with exact TDVP $\equiv$ RPA validation) |
    | Fig. 2 & Tables I–II | Attractive $31\times 31$ Hubbard $k_y = 0$ cuts, 2D surfaces, fillings, pairing, and $\mathfrak{so}(8)$ channel classification | Reproduced (errata flagged in #124) |
    | Fig. 3 & Tables III–IV | Repulsive $31\times 31$ Hubbard $k_y = 0$ cuts, 2D surfaces, fillings, and channel classification | Audited (SC gHFT vs. bare-$T$ sea erratum in #124) |
    | Extension (Fig. 4) | Full momentum-coupled $\mathcal{O}(N)$ Woodbury generalized RPA (Anderson–Bogoliubov sound & Néel AFM magnons) | New exact extension (verified vs. `observable.tangent.linearize`) |

!!! danger "Published Errata — Four Verified Discrepancies in arXiv:1205.5113v1 ([#124](https://github.com/LionSR/gaussianx/issues/124))"
    - **Missing factor of $4$ in Eqs. (2)–(3):** Sec. II derives $\dot{\Gamma} = 4[h^{(6)}, \Gamma]$, whereas Eqs. (2)–(3) drop the factor of $4$, scaling Figs. 2–3 to $\omega_{\mathrm{paper}}(\mathbf{k}) = E_{\mathbf{k}}/2$ instead of the physical two-quasiparticle TDVP frequency $2E_{\mathbf{k}}$.
    - **Uncoupled per-$\mathbf{k}$ truncation omits the Goldstone mode:** Restricting $\hat{\Gamma}_1 = \bigoplus_{\mathbf{k}} \Gamma_1(\mathbf{k})$ drops cross-momentum RPA scattering $24[\mathrm{tr}_2(U\hat{\Gamma}_1), \Gamma_0]$ and misses the exact gapless Anderson–Bogoliubov sound mode $\omega_{\mathrm{AB}}(\mathbf{Q}) = c_s|\mathbf{Q}|$ recovered in Fig. 4.
    - **Repulsive Table III fillings & Fig. 3 dispersions:** Exact self-consistent gHFT at $u = 4, \mu = (0, -3, -4)$ gives $n = (0.285, 0.617, 0.709)$, not Table III's $(0.18, 0.70, 0.81)$. Table III matches the non-self-consistent bare Majorana $T$-sea $\varepsilon(\mathbf{k}) + \mu + u/2 < 0$ ($n = 0.184, 0.696, 0.804$) substituted into $h^{(6)}$, while Table IV's four flat near-zero modes $\omega_{7\text{–}10}$ require a small residual spin imbalance $m_z \approx 0.016\text{–}0.022$.
    - **Table I $p(-2, 2)$ & text/axis errata:** Eq. (4) prints $-\mu\sum n$ while Tables I & III use $+\mu\sum n$; Fig. 2 omits y-axis numbers while changing $y_{\max}$ from $3.5$ to $2.5$; neither $p_{\mathrm{onsite}}$ ($0.0115$) nor $p_{\mathrm{full}}$ ($0.0581$) matches Table I's $p(-2, 2) = 0.045$; Table II prints `(-4, 4)` for `(-4, 3)` and Table IV's caption prints "attractive" instead of "repulsive".

## Figure 1 — Fermionic Gaussian TDVP Equivalence & $\mathcal{O}(N)$ Generalized RPA Validation

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1205.5113 Fig. 1 (TDVP schematic)</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1205.5113 Fig. 1](../../assets/benchmarks/kraus_osborne_2012_dispersion/orig_1205_fig1_tdvp.webp)](../../assets/benchmarks/kraus_osborne_2012_dispersion/orig_1205_fig1_tdvp.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Exact TDVP = RPA &amp; Heisenberg limit</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 1](../../assets/benchmarks/kraus_osborne_2012_dispersion/repro_fig1_tdvp_rpa_validation.webp)](../../assets/benchmarks/kraus_osborne_2012_dispersion/repro_fig1_tdvp_rpa_validation.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1205.5113 Fig. 1):** Graphical representation of the TDVP within the variational manifold $\mathcal{M}$ of Gaussian states represented by state vectors $|\psi(\mathbf{x})\rangle$. The time-evolved vector $iH|\psi(\mathbf{x})\rangle$ is in general not an element of the manifold $\mathcal{M}$, and we have to find an optimal approximation within the variational manifold.

**gaussianx reproduction & limits:**

- **Setup:** Directly verifies Sec. II ($\dot{\Gamma} = 4[h^{(6)}(\Gamma), \Gamma]$) and Eq. (2) against `gaussianx.gaussian.fermions.real_time_rhs` and dense `gaussianx.observable.tangent.linearize(H, state)` on $2 \times 2$ normal ($u = -4, \mu = 1$), $2 \times 3$ superfluid ($u = -4, \mu = 1, \Delta = 0.660905$), and $2 \times 4$ half-filling Néel AFM ($u = 4, \mu = -2, \Delta_{\mathrm{AF}} = 1.453975$), plus $24 \times 24$ large-$u$ AFM spin-wave scaling.
- **Agreement:** Majorana TDVP matches `fermions.real_time_rhs` to $< 10^{-13}$ with zero Kähler defect ($6.7 \times 10^{-15}$). All 28 modes on $2 \times 2$ match `observable.fermion_rpa` to $1.51 \times 10^{-14}$; all 66 modes on $2 \times 3$ match to $1.95 \times 10^{-6}$ (bounded only by $\sqrt{\text{stationarity}}$ on the nilpotent Goldstone zero mode, where $|\det K_4(\mathbf{0}, 0)| = 7.01 \times 10^{-15}$); and the $2 \times 4$ Néel AFM spin-wave frequency $\omega_{\mathrm{sw}} = 1.0328976927$ matches dense `tangent.linearize` to $3.46 \times 10^{-14}$ with double Goldstone zeros at $\Gamma$ and $M$. At $u = 24$, $\omega_{\mathrm{sw}}(\pi, 0)$ converges within $1.4\%$ of the Heisenberg linear spin-wave asymptote $2J = 8t^2/u$.
- **Limits & errata:** Sec. II derives $\dot{\Gamma} = 4[h^{(6)}, \Gamma]$, whereas Eqs. (2)–(3) omit the overall factor of $4$; restoring that factor is required for exact agreement with `observable.tangent.linearize` (tracked in [#124](https://github.com/LionSR/gaussianx/issues/124)).

</div>
</div>

## Figure 2 — Attractive 2D Hubbard Dispersion on $31 \times 31$ (`1205.5113` Fig. 2 & Tables I–II)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1205.5113 Fig. 2</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1205.5113 Fig. 2](../../assets/benchmarks/kraus_osborne_2012_dispersion/orig_1205_fig2_uneg.webp)](../../assets/benchmarks/kraus_osborne_2012_dispersion/orig_1205_fig2_uneg.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Reproduced ($31 \times 31$, $\mathfrak{so}(8)$ per-$\mathbf{k}$ block)</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 2](../../assets/benchmarks/kraus_osborne_2012_dispersion/repro_fig2_uneg_31x31.webp)](../../assets/benchmarks/kraus_osborne_2012_dispersion/repro_fig2_uneg_31x31.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1205.5113 Fig. 2):** Dispersion relation for the negative-$u$ Hubbard model on a $31 \times 31$ periodic lattice for $(u, \mu) = (-4, 1)$, $(-2, 2)$, and $(-4, 3)$.

**gaussianx reproduction & limits:**

- **Setup:** Evaluates `kraus_osborne_k_block_modes((31, 31), u=u, mu=mu, factor4=False)` using the exact unshifted $+\mu \sum n$ convention (matching Table I) and the unscaled Eq. (2) eigenvalue convention ($\omega_{\mathrm{paper}}(\mathbf{k}) = E_{\mathbf{k}}/2$). Top row shows $k_y = 0$ cuts for $k_x$ index $1 \ldots 31$; bottom row shows full 2D Brillouin-zone maps for $(-4, 1)$ and $(-4, 3)$.
- **Agreement:** All three Table I fillings match exactly: $n = 0.8280$ (published $0.83$), $0.2409$ ($0.24$), and $0.1720$ ($0.17$), with BCS gaps $\Delta = 0.8635, 0.1492, 0.8635$. All three $k_y = 0$ cuts match the digitized published curves to within $0.02\,t$: $(-4, 1)$ spans $[1.239, 3.185]$, $(-2, 2)$ spans $[0.075, 1.243]$ with minima at indices $10, 23$, and $(-4, 3)$ spans $[0.432, 1.229]$ with minima at indices $8, 25$. At every $\mathbf{k}$, the $28 \times 28$ $\mathfrak{so}(8)$ generator reproduces Table II's exact $(1, 2, 3)$ degeneracy pattern $\omega_1 < \omega_2 = \omega_3 < \omega_4 = \omega_5 = \omega_6$ split by $\mathcal{O}(u/N)$ and its channel weights: $\omega_1$ carries $(C, \Delta_{k=0})$, $\omega_{2\text{–}3}$ carry $\Delta_k$, and $\omega_{4\text{–}6}$ carry $(\Delta_{k=0}, \Delta_S, S_z)$.
- **Limits & errata ([#124](https://github.com/LionSR/gaussianx/issues/124)):** (1) Eq. (4) prints $-\mu\sum n$, whereas Tables I & III and Figs. 2–3 use $+\mu\sum n$. (2) Published Fig. 2 omits y-axis tick numbers on the middle and right top panels while changing the axis ceiling from $y_{\max} = 3.5$ (left) to $y_{\max} = 2.5$ (middle, right); our plot labels all three scales explicitly. (3) Table I pairing $p = (0.028, 0.045, 0.13)$: exact on-site pairing $p_{\mathrm{onsite}} = |\langle a_{i\uparrow}^\dagger a_{i\downarrow}^\dagger\rangle|^2 / (2n)$ gives $(0.0281, 0.0115, 0.1355)$ (matching $(-4, 1)$ and $(-4, 3)$) while full $p_{\mathrm{full}} = \frac{1}{N}\sum |\langle a_{i\sigma}^\dagger a_{j\sigma'}^\dagger\rangle|^2$ gives $(0.0757, 0.0581, 0.3646)$; neither matches $(-2, 2) \to 0.045$. (4) Table II prints `(-4, 4)` in row 1 instead of `(-4, 3)`.

</div>
</div>

## Figure 3 — Repulsive 2D Hubbard Dispersion on $31 \times 31$ (`1205.5113` Fig. 3 & Tables III–IV)

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label">Published — arXiv:1205.5113 Fig. 3</div>
<div class="fig-pane-canvas" markdown="1">

[![Published 1205.5113 Fig. 3](../../assets/benchmarks/kraus_osborne_2012_dispersion/orig_1205_fig3_upos.webp)](../../assets/benchmarks/kraus_osborne_2012_dispersion/orig_1205_fig3_upos.webp)

</div>
</div>
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Exact SC gHFT vs. Bare-$T$ sea diagnostic</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 3](../../assets/benchmarks/kraus_osborne_2012_dispersion/repro_fig3_upos_31x31.webp)](../../assets/benchmarks/kraus_osborne_2012_dispersion/repro_fig3_upos_31x31.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Original caption (arXiv:1205.5113 Fig. 3):** Dispersion relation for the positive-$u$ Hubbard model on a $31 \times 31$ periodic lattice for $(u, \mu) = (4, 0)$, $(4, -3)$, and $(4, -4)$.

**gaussianx reproduction & limits:**

- **Setup:** Compares exact self-consistent homogeneous gHFT (`non_sc_t_sea=False`, solid black curves) against the bare-$T$ Fermi-sea diagnostic (`non_sc_t_sea=True`, open blue circles) and tiny residual spin polarization $m_z = 0.016, 0.022$ (rust diamonds) at $(u, \mu) = (4, 0), (4, -3), (4, -4)$ on $31 \times 31$.
- **Agreement:** Reproduces the reversed Table IV $(3, 2, 1)$ per-$\mathbf{k}$ mode ordering $\omega_1 = \omega_2 = \omega_3 < \omega_4 = \omega_5 < \omega_6$ (arising from the positive sign of $u/N$) and the absence of charge excitations ($C = 0$) in the unpaired phase.
- **Limits & errata ([#124](https://github.com/LionSR/gaussianx/issues/124)):** Exact self-consistent gHFT at $u = 4, \mu = (0, -3, -4)$ gives paramagnetic fillings $n = (0.2851, 0.6171, 0.7086)$ (and AFM $n = 0.500$ at $(4, -3)$ on even $30 \times 30$), NOT Table III's $n = (0.18, 0.70, 0.81)$. Table III's fillings match the non-self-consistent bare Majorana quadratic Fermi sea $\varepsilon(\mathbf{k}) + \mu + u/2 < 0$, which yields $n = (0.1842, 0.6961, 0.8044)$ and, once substituted into $h^{(6)}(\Gamma_0)$ ($\mu_{\mathrm{eff}} = \mu + u n = +0.737, -0.216, -0.782$), reproduces the digitized Fig. 3 dispersions (`max = 1.63, 2.11, 2.39` vs. published `1.59, 2.07, 2.33`). Likewise, a spin-symmetric paramagnetic state cannot produce Table IV's four flat near-zero branches $\omega_{7\text{–}10} \approx 0.03\text{–}0.04$; lifting those four modes requires a small residual spin imbalance $m_z = \tfrac12(n_\uparrow - n_\downarrow) \approx 0.016\text{–}0.022$ ($\omega_{\mathrm{flat}} = u|m_z|/2$). Table IV's caption also prints "attractive Hubbard model" instead of "repulsive Hubbard model".

</div>
</div>

## Figure 4 — Full Momentum-Coupled Generalized RPA: Anderson–Bogoliubov Sound & Néel AFM Magnons

<div class="fig-pair" markdown="1">
<div class="fig-pair-grid single" markdown="1">
<div class="fig-pane" markdown="1">
<div class="fig-pane-label repro">gaussianx — Exact $\mathcal{O}(N)$ Woodbury RPA along $\Gamma \to X \to M \to \Gamma$</div>
<div class="fig-pane-canvas" markdown="1">

[![gaussianx Fig. 4](../../assets/benchmarks/kraus_osborne_2012_dispersion/repro_fig4_full_rpa_collective.webp)](../../assets/benchmarks/kraus_osborne_2012_dispersion/repro_fig4_full_rpa_collective.webp)

</div>
</div>
</div>
<div class="fig-pair-caption" markdown="1">

**Extension (solving `1205.5113` Eq. 2 exactly with full cross-momentum $\mathbf{k} \leftrightarrow \mathbf{k}'$ RPA coupling):**

- **Setup:** Evaluates `hubbard_rpa_path` along $\Gamma(0,0) \to X(\pi,0) \to M(\pi,\pi) \to \Gamma(0,0)$ in physical TDVP units ($\dot{\Gamma} = 4[h^{(6)}, \Gamma]$) for all three Table I attractive superfluid points on $31 \times 31$ (panels a–b) and half-filling repulsive Néel AFM states on $32 \times 32$ across $u \in \{3, 4, 8, 16\}$ (panels c–d), broadening spectral maps with $\eta = 0.05\,t$.
- **Physics recovered beyond the uncoupled per-$\mathbf{k}$ truncation:** Restoring cross-momentum interaction scattering $24[\mathrm{tr}_2(U\hat{\Gamma}_1), \Gamma_0]$ transforms the gapped per-$\mathbf{k}$ curves of Fig. 2 into a **gapless Anderson–Bogoliubov Goldstone sound mode** $\omega_{\mathrm{AB}}(\mathbf{Q}) = c_s|\mathbf{Q}| \to 0$ sitting strictly below the two-quasiparticle continuum edge $\omega_{\mathrm{2QP}}(\mathbf{Q}) \ge 2\Delta$ for all three attractive points: $c_s = 1.007\,t$ at $(-4, 1)$ and its exact particle–hole twin $(-4, 3)$ ($2\Delta = 1.727\,t$, $\omega_{\mathrm{AB}}(X) = 1.197\,t$), and $c_s = 1.145\,t$ at $(-2, 2)$ ($2\Delta = 0.298\,t$, where the collective branch closely tracks the low-lying 2-QP edge). In the repulsive half-filling Néel AFM (panels c–d), the exact $2 \times 2$ Schrieffer–Wen–Zhang RPA resolves the gapless magnon $\omega_{\mathrm{sw}}(\mathbf{Q})$ vanishing at both $\Gamma$ and $M$ well below the Mott gap $2\Delta_{\mathrm{AF}}$ and collapsing onto the Heisenberg linear spin-wave dispersion $2J\sqrt{1 - \gamma_{\mathbf{Q}}^2}$ ($J = 4t^2/u$) as $u$ increases.

</div>
</div>

## Summary Tables (`1205.5113` Tables I & III vs. `gaussianx`)

| Regime | $(u, \mu)$ | Published $n$ | `gaussianx` SC gHFT $n$ | Bare-$T$ sea $n$ (#124) | Gap $\Delta$ | Published $p$ | `gaussianx` $p_{\mathrm{onsite}}$ / $p_{\mathrm{full}}$ | RPA sound $c_s$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Attractive ($31\times 31$) | $(-4, 1)$ | $0.83$ | $0.8280$ | — | $0.8635$ | $0.028$ | $0.0281$ / $0.0757$ | $1.007\,t$ |
| Attractive ($31\times 31$) | $(-2, 2)$ | $0.24$ | $0.2409$ | — | $0.1492$ | $0.045$ | $0.0115$ / $0.0581$ | $1.145\,t$ |
| Attractive ($31\times 31$) | $(-4, 3)$ | $0.17$ | $0.1720$ | — | $0.8635$ | $0.13$ | $0.1355$ / $0.3646$ | $1.007\,t$ |
| Repulsive ($31\times 31$) | $(4, 0)$ | $0.18$ | $0.2851$ | $0.1842$ | $0$ | $0$ | $0$ | — |
| Repulsive ($31\times 31$) | $(4, -3)$ | $0.70$ | $0.6171$ | $0.6962$ | $0$ | $0$ | $0$ | — |
| Repulsive ($31\times 31$) | $(4, -4)$ | $0.81$ | $0.7086$ | $0.8044$ | $0$ | $0$ | $0$ | — |
