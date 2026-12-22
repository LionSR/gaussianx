# Mei et al. (2022): settings, limits and numbers

The [page on the website](https://sirui-lu.com/gaussianx/benchmarks/experiments/mei_2022_rabi_hubbard/) summarizes this reproduction. This file keeps the rest, figure by figure.

## Fig. 2

**Even-parity NGSMPS:** At $g/2\pi=6\,\mathrm{kHz}$ the ten-ion correlations fall from $0.654$ to $0.089$ over separations one to five. The reconstructed $g_c^{\mathrm{mf}}/2\pi$ is $4.754\,\mathrm{kHz}$, compared with $4.6\,\mathrm{kHz}$ in the paper.

### Even-parity NGSMPS

**Settings.** Panels (a–e) use the ten-ion spacings and detunings of [Sec. V.C][secvc]. The red lines use the paper’s factor $1.03$ times the reconstructed $g_c^{\mathrm{mf}}$. Panel (f) shows $N^{1/4}|C_{\mathrm{center}}|$ at the nominal trap frequency.

**Limits.** The equilibrium calculation omits the finite ramp and decoherence. At $6\,\mathrm{kHz}$ the upper edge of the frequency band in (a) reaches $0.763$, beyond the plotted range.

**Correlations at fixed coupling.** At $6\,\mathrm{kHz}$, the five nominal magnitudes are $0.654$, $0.513$, $0.403$, $0.190$, and $0.089$. In a separate two-ion check at $1.1\,g_c^{\mathrm{mf}}$, the projected variational and unprojected Fock estimates of the unscaled raw moment are $0.136$ and $0.176$, though the Fock solve missed its residual tolerance.

## Fig. 3

**Fock and TD-NGSMPS:** Both methods produce nearly identical spin traces at weak coupling, while at $6\,\mathrm{kHz}$ the four-ion traces drift apart, by up to 0.09 at the central ion before $150\,\mu\mathrm{s}$ and 0.28 later; for 16 ions, the predicted edge and central magnetizations at $400\,\mu\mathrm{s}$ are $0.666$ and $0.005$.

**Truncated Fock basis:** The two-ion entropy peaks at $1.46$ bits, and for four ions at $6\,\mathrm{kHz}$ the final entropy drops from $5.55$ to $5.13$ bits when increasing the local cutoff from 6 to 8 (calibrated to match the published endpoint).

**TD-NGSMPS:** At $6\,\mathrm{kHz}$, the 16-ion central magnetization drops to $0.018$ by $60\,\mu\mathrm{s}$ and remains near zero through $400\,\mu\mathrm{s}$ (below much of the measured trace). Convergence with bond dimension is untested.

### Fock and TD-NGSMPS

**Settings.** Red and blue curves correspond to $g/2\pi=2$ and $7\,\mathrm{kHz}$ for two ions and $1$ and $6\,\mathrm{kHz}$ otherwise. Solid and dashed lines denote Fock and TD-NGSMPS evolution in (a, c–e), and central and edge sites in the collective Fock basis in (g), where additional central traces at $6\,\mathrm{kHz}$ show local cutoff 8 and TD-NGSMPS.

**Limits.** Panels (b, f) use only Fock states, with $n_{\mathrm{cut}}=8$ in (f, g) calibrated to the published entropy at $400\,\mu\mathrm{s}$. Panels (h, i) show theoretical predictions, where at strong coupling the 16-ion energy drifts by up to 3.25% and bond-dimension convergence remains open.

**Comparison between methods.** Over 201 times, the root-mean-square magnetization differences for two ions are $5.07\times10^{-5}$ at 2 kHz and $0.0437$ at 7 kHz; for four ions, the edge and center differences are $2.22\times10^{-4}$ and $1.29\times10^{-4}$ at 1 kHz, rising to $0.0680$ and $0.106$ at 6 kHz. After symplectic retraction, the largest bosonic purity defect on these short chains is $3.11\times10^{-15}$, which verifies the retraction itself without bounding time-integration error.

At $6\,\mathrm{kHz}$ and $300\,\mu\mathrm{s}$, the four-ion central phonon number is $1.62$ at local cutoff 8, $2.11$ in the collective Fock basis with dimensions $(5,28,7,5)$, and $2.17$ in TD-NGSMPS.

### Truncated Fock basis

**Settings.** Chains start in $|\uparrow,0\rangle^{\otimes N}$ with $\omega_0/2\pi=2\,\mathrm{kHz}$ ([Sec. VI.A][secvia]); the spins in (d, e) and the red and blue lines in (g) use collective modes, while the weak-coupling entropy in (f) peaks at $0.366$ bits at local cutoff 6.

**Limits.** The paper asks for a cutoff of at least 6 in (g) but does not state the one used in (f, g), the local cutoff-10 run omits entropy (leaving the endpoint unverified), and no Fock calculation is available for (h, i).

### TD-NGSMPS

**Settings.** Chains start in $|\uparrow,0\rangle^{\otimes N}$ with $\omega_0/2\pi=2\,\mathrm{kHz}$; solid and dashed curves in (g) denote central and edge sites, and the 16-ion magnetizations in (h, i) are predictions.

**Limits.** Because the saved spin matrix product state entropy omits phonons, it cannot supply the full spin–phonon bipartition entropy for (b, f). For 16 ions at strong coupling, the maximum relative energy drift is 3.25% and the spin entropy reaches 4.33 bits, close to $\log_2 24\simeq4.585$.

**Sixteen ions.** At $1\,\mathrm{kHz}$, the edge and center magnetizations stay within $[0.997,1.000]$ and $[0.951,1.000]$ to three decimal places; at $6\,\mathrm{kHz}$, the center spans $[-0.008, 0.067]$ from $60$ to $400\,\mu\mathrm{s}$, while the total phonon number peaks at $15.70$ (with separate maxima of $11.18$ and $3.94$ for modes 5 and 6).

## SM Fig. S2

**Normal modes:** The second-order correction shifts the lowest and highest frequencies by $-0.52$ and $-0.64\,\mathrm{kHz}$; because the spacings are fitted to these modes, this serves as a consistency check.

### Normal modes

**Settings.** The first three spacings in Fig. S2 are $5.910$, $5.142$, and $4.983\,\mu\mathrm{m}$, and the center-of-mass frequency read from (c) is $2.47244\,\mathrm{MHz}$ (with a reading uncertainty of about $0.00004\,\mathrm{MHz}$ from the linewidth).

**Limits.** Only the peak positions enter the check, while the plotted widths and heights are illustrative.

**A separate calibration for Fig. 2.** In [Sec. V.C][secvc], the six-ion spacings start at $5.847$, $5.164$, and $4.990\,\mu\mathrm{m}$ with a center-of-mass frequency of $2.4732\,\mathrm{MHz}$, and the six reconstructed frequencies differ from those used to infer the spacings by at most $0.50\,\mathrm{kHz}$.

## SM Fig. S5

**Lower-energy state:** For consecutive sizes from 16 ions on, both crossings lie between $1.03$ and $1.04$ times the mean-field coupling. At $g/g_c^{\mathrm{mf}}=1.6$ both scaled correlations for 30 ions exceed the published curves.

**Symmetric state alone:** On the symmetric branch, the central crossing continues to drift downward from $1.0343$ to $1.0327$ to $1.0311$ (in units of $g_c^{\mathrm{mf}}$) across the last three size pairs.

### Lower-energy state

**Settings.** The uniform chain uses $t_{ij}/2\pi=26/|i-j|^3\,\mathrm{kHz}$, $\delta_0/2\pi=2\,\mathrm{kHz}$, and $\omega_0=\omega_{N/2}$ across 20 couplings in $0.2\le g/g_c^{\mathrm{mf}}\le1.6$ for $N=2,4,6,8,10,12,16,20,24,30$, covering every published size and adding 4 and 12 ions.

**Limits.** At $g/g_c^{\mathrm{mf}}=1.6$, the 30-ion half-chain and central correlations scaled by $N^{1/4}$ are about $1.9$ and $2.0$, whereas the published curves reach about $1.44$ and $1.48$, read to $\pm0.01$. DMRG with the published cutoff of 10 phonons gives $1.44$ and $1.48$. Only this chain and coupling were repeated with a cutoff.

**When the energy ordering changes.** The symmetric state is continued along the coupling grid, while the unrestricted calculation runs from both a symmetric start and a mean-field start, retaining the lower pre-projection energy before projecting onto even parity and comparing with the symmetric branch at each coupling.

Using a relative energy advantage threshold of $10^{-9}$, the projected state first drops below the symmetric branch at $g/g_c^{\mathrm{mf}}=1.20$ for 2 ions, $1.12$ for 4, $1.08$ for 6, $1.06$ for 8 and 10, $1.05$ for 12 and 16, and $1.04$ for 20, 24, and 30 (below these points the energies match within that tolerance, while the largest difference reaches about $110\,\mathrm{rad/ms}$ for 30 ions at $1.6$).

**Central and half-chain crossings.** Linearly interpolating the logarithm of each scaled correlation between successive couplings gives central crossings falling from $1.0425$ for $(6,8)$ to $1.0364$ for $(12,16)$ in units of $g_c^{\mathrm{mf}}$. For $(16,20)$, $(20,24)$, and $(24,30)$, the two branch energies agree at $1.03$ while the larger chain favors the projected state at $1.04$; the resulting step in (e) places the interpolated crossings at $1.0302$–$1.0304$, so only the interval $(1.03,1.04)$ is resolved.

The half-chain sequence is nonmonotone: because the quarter points lie between sites for 6 and 10 ions, those chains use a symmetric pair separated by $N/2$. For $(6,8)$ and $(10,12)$, crossings at $1.0531$ and $1.0414$ arise only from the branch switch at $1.06$ and $1.05$, whereas $(8,10)$ and $(12,16)$ cross at $1.0261$ and $1.0407$ and the last three pairs cross at $1.0310$, $1.0320$, and $1.0324$.

Panel (c) uses $1.0324$ together with the two-dimensional Ising exponents $\beta=1/8$ and $\nu=1$; the 30-ion curve collapses onto the shorter chains near the transition and separates below it, with four values below $10^{-7}$ clipped to that floor.

**Convergence and initial states.** All 400 retained branch solutions satisfied the alternating solver’s $10^{-7}$ relative energy tolerance, though the archive stores only the lower-energy pre-projection start and omits diagnostics for the discarded start. Among retained runs, 56 projected and 24 symmetric solves required more than the earlier 30-iteration default, and the projected states at $1.04$ for 20 and 24 ions hit the 200-iteration cap before converging in 290 and 208 iterations at cap 1000 (shifting the last three crossings by less than $10^{-5}$).

Selecting the lower-energy solution for 30 ions across $0.9\le g/g_c^{\mathrm{mf}}\le1.12$, raising the bond dimension to 32 and 48 changes the scaled central correlation by at most $9.3\times10^{-9}$ relative to bond dimension 24, while switching the seed from 42 to 7 at bond dimension 24 changes the central and half-chain correlations by at most $1.1\times10^{-5}$ and $1.3\times10^{-4}$ relatively.

**Four-ion comparison.** At $g/g_c^{\mathrm{mf}}=1$ and $1.04$, the projected central spin products lie 4% and 11% below the archived unprojected Fock values of the raw moment; at $1.4$, the variational state has $\bar n_0=18.86$ and total energy $-541.84\,\mathrm{rad/ms}$, compared with $-538.15\,\mathrm{rad/ms}$ for collective Fock dimensions $(24,4,4,4)$, though all three Fock solves missed their residual tolerance.

### Symmetric state alone

**Settings.** Evaluated on the same uniform chains and couplings; to isolate the effect of the branch choice, the guides in (b, e) remain fixed at $1.0324$ and $1.0302$ and the collapse origin in (c) stays at $1.0324$ from the lower-energy comparison.

**Limits.** The downward drift of about $0.0016$ per size step leaves the large-$N$ limit unresolved, and the projected state has lower energy at large coupling. On the symmetric branch alone at $N=30$ and $g/g_c^{\mathrm{mf}}=0.9$, the scaled central correlations at bond dimensions 24 and 32 (continued from different starting couplings) differ by $4.30\times10^{-6}$ relatively.

**Half-chain crossings.** No crossing occurs in $0.995\le g/g_c^{\mathrm{mf}}\le1.065$ for $(6,8)$ or $(10,12)$, whereas $(16,20)$, $(20,24)$, and $(24,30)$ cross at $1.0420$, $1.0401$, and $1.0375$; panel (c) clips four values below $10^{-7}$ to that floor.

## SM Fig. S6

**Even-parity NGSMPS:** For 16 ions at $g/g_c^{\mathrm{mf}}=1.16$ the nominal scaled correlation is $0.984$. A shift of $\pm300\,\mathrm{Hz}$ changes it to $0.527$ or $1.316$.

### Even-parity NGSMPS

**Settings.** Plots $N^{1/4}|C_{\mathrm{center}}|$ against $g/g_{c,\mathrm{nom}}^{\mathrm{mf}}$ using the same physical $g$ for the nominal and shifted chains, with vertical axes extended above 1 to accommodate the larger predictions.

**Limits.** The bands reflect sensitivity to the trap calibration rather than error from the phonon cutoff.

**Nominal correlations and ranges.** At $g/g_{c,\mathrm{nom}}^{\mathrm{mf}}=1.4$, the two-ion result is $0.851$ with range $[0.733,0.948]$ and the six-ion result is $1.220$ with range $[1.093,1.322]$. At $1.3$ the ten-ion result is $1.246$ with range $[1.032,1.412]$. At $1.16$ the 14-ion result is $0.949$ with range $[0.512,1.268]$.

## SM Fig. S7

**Ground states and two-ion ramp:** While the instantaneous ground states retrace the same path by construction, the two-ion unitary prediction peaks after the reversal and returns to $-0.99996$ at $2\,\mathrm{ms}$.

### Ground states and two-ion ramp

**Settings.** The exponential ramp reverses at $1\,\mathrm{ms}$, reaching peak couplings $g/2\pi = 5.40, 5.20, 5.18$, and $5.06\,\mathrm{kHz}$ in order of increasing chain length. Shaded bands correspond to $\pm300\,\mathrm{Hz}$ trap shifts, and the dashed two-ion trajectory uses the nominal frequency.

**Limits.** These curves are theoretical predictions whose vertical scales are expanded (especially in (d)) to show the ground-state variation; the model omits decoherence and includes finite ramp speed only for two ions.

**Unitary two-ion evolution.** The nominal mean magnetization is $-0.525$ at the reversal and $-0.454$ at $1.1\,\mathrm{ms}$. The maximum recorded boundary probability is $6.85\times10^{-11}$ at the nominal frequency and $1.02\times10^{-5}$ for a $-300\,\mathrm{Hz}$ shift.

## SM Fig. S8

**Phonon cutoffs:** At $220\,\mu\mathrm{s}$ the calculated edge magnetization is positive, reaching $+0.106$ at local cutoff 10. The difference in sign from the published curve remains unexplained.

### Phonon cutoffs

**Settings.** The blue, red, and black curves use the published local cutoffs, while the dashed curve uses collective modes reconstructed from the spacings and detunings in [Sec. VI.A][secvia].

**Limits.** Convergence has not been established in either basis, and whether the shift from the reported $-29.4\,\mathrm{kHz}$ to the reconstructed $-29.30\,\mathrm{kHz}$ lowest detuning contributes to the discrepancy remains unresolved.

**Central ion.** At $200\,\mu\mathrm{s}$, the central magnetization is $+0.117$, $+0.181$, and $+0.258$ at local cutoffs 6, 8, and 10, compared with $+0.320$ in the collective basis.

## SM Fig. S9

**Fock and TD-NGSMPS:** At $100$ and $300\,\mu\mathrm{s}$ the dominant mode has $5.85$ and $8.04$ phonons in the collective Fock calculation and $5.95$ and $8.27$ in TD-NGSMPS. Both second values exceed the published peak.

**Local Fock basis:** At $300\,\mu\mathrm{s}$, the mode-1 occupation rises from $2.73$ to $3.48$ to $6.41$ across local cutoffs 6, 8, and 10, showing that the second peak remains sensitive to the truncation.

### Fock and TD-NGSMPS

**Settings.** Modes $k=0$ to $3$ are ordered by increasing frequency at $g/2\pi=6\,\mathrm{kHz}$, with detunings $\delta_k/2\pi=(-29.3,-5.1,15.2,29.3)\,\mathrm{kHz}$ (giving mode 1, at $-5.06\,\mathrm{kHz}$, a period of about $198\,\mu\mathrm{s}$).

**Limits.** Neither calculation matches the paper’s local cutoff of 14; mode 2 reaches $0.704$ phonons in Fock evolution and $0.765$ in TD-NGSMPS, while modes 0 and 3 remain below $0.19$ in both.

### Local Fock basis

**Settings.** Evaluated on the calibrated chain at $g/2\pi=6\,\mathrm{kHz}$ with the four modes ordered by increasing frequency; dotted, dashed, and solid lines denote the three cutoffs.

**Limits.** The saved trajectories stop at local cutoff 10, so no result is available at the paper’s cutoff of 14.

## SM Fig. S10

**Linearized and full spins:** At $1\,\mathrm{kHz}$, the linearized spins follow the oscillations across $400\,\mu\mathrm{s}$, whereas at $6\,\mathrm{kHz}$ the linearized edge magnetization drops below $-1$ by $30\,\mu\mathrm{s}$ while both full-spin calculations remain within $[-1, 1]$.

### Linearized and full spins

**Settings.** Matching the paper, panel (a) spans $400\,\mu\mathrm{s}$ and panel (b) spans $100\,\mu\mathrm{s}$, plotting only the first $34\,\mu\mathrm{s}$ of the unstable linearized evolution (full trajectories remain in the saved data).

**Limits.** Because the Holstein–Primakoff approximation assumes small departures from the polarized state, the linear instability invalidates it at strong coupling.

**Linear stability.** At weak coupling, the largest real eigenvalue part of the $4N\times4N$ generator is below $10^{-12}\,\mathrm{ms}^{-1}$, and over 201 times the root-mean-square differences between TD-NGSMPS and collective Fock evolution are $2.22\times10^{-4}$ at the edge and $1.29\times10^{-4}$ at the center. At strong coupling, the largest real part rises to $31.34\,\mathrm{ms}^{-1}$ (and $31.04\,\mathrm{ms}^{-1}$ on 16 ions).

## Numerical parameters

**Calibrated ground.** Calibrated chains use bond dimension at most 24, with frequency bands computed at $\pm300\,\mathrm{Hz}$ shifts for fixed $g$. Because the archive for Figs. 2 and S6 omits per-run stopping flags and the energies of discarded starts, convergence remains unverified.

**Quench.** The two-ion Fock bases keep 8 and 12 local levels for weak and strong coupling, respectively, while the four-ion collective dimensions are $(4,8,5,4)$ and $(5,28,7,5)$; TD-NGSMPS evolves both the spin matrix product state and its conditional Gaussian displacements. Each $400\,\mu\mathrm{s}$ variational trajectory uses 200 steps of $2\,\mu\mathrm{s}$, with each half-step advancing the phonons via four RK4 increments of $0.25\,\mu\mathrm{s}$. The two- and four-ion runs use the midpoint method with bond caps 8 and 16, whereas the 16-ion runs use Strang splitting with caps of 16 at $g/2\pi=1\,\mathrm{kHz}$ and 24 at $6\,\mathrm{kHz}$.

**Fock quench.** Over 200 steps of $2\,\mu\mathrm{s}$, the two-ion calculation uses 8 and 12 local levels at $g/2\pi=2$ and $7\,\mathrm{kHz}$, and the four-ion calculation uses collective dimensions $(4,8,5,4)$ at $1\,\mathrm{kHz}$ and $(5,28,7,5)$ at $6\,\mathrm{kHz}$. The local four-ion calculations in (f, g) reuse the Fig. S8 trajectories up to $400\,\mu\mathrm{s}$ along with a separate weak-coupling run.

**Variational quench.** Each $400\,\mu\mathrm{s}$ variational trajectory uses 200 steps of $2\,\mu\mathrm{s}$, with each half-step advancing the phonons via four RK4 increments of $0.25\,\mu\mathrm{s}$. The two- and four-ion runs use the midpoint method with bond caps 8 and 16, whereas the 16-ion runs use Strang splitting with caps of 16 at $g/2\pi=1\,\mathrm{kHz}$ and 24 at $6\,\mathrm{kHz}$.

**Uniform ground.** The baseline uses bond dimension 24 for chains up to 30 ions, with the 30-ion chain repeated at bond dimensions 32 and 48 near the transition.

**Symmetric ground.** Continues the symmetric state across the 20 couplings at bond dimension 24 and seed 42; all 200 archived points report convergence of the alternating DMRG and phonon optimization, and crossings are interpolated linearly in the logarithm of each scaled correlation as in the two-branch comparison.

**Ramp.** The ground-state calculation covers 14 forward-ramp settings at bond cap 24 (omitting stopping flags and alternative-start energies in the archive), while the two-ion evolution uses 200 steps over $2\,\mathrm{ms}$ with collective mode dimensions $(48,8)$.

**Cutoff.** At $g/2\pi=6\,\mathrm{kHz}$, the local calculations cap the per-site occupation at 6, 8, or 10 and the normal-mode calculation keeps $(5,28,7,5)$ levels; all four traces span $500\,\mu\mathrm{s}$ in 250 steps.

**Collective.** The four normal modes keep Fock dimensions $(5,28,7,5)$ in order of increasing frequency, and the spin bond dimension is capped at 16; solid curves show Fock evolution and dashed curves show TD-NGSMPS.

**Local modes.** The four-ion runs from Fig. S8 use $n_{\mathrm{cut}}+1$ levels per site with a $2\,\mu\mathrm{s}$ step, and their first 201 samples span the interval of Fig. S9.

**Linearized.** The four-ion Fock dimensions are $(4,8,5,4)$ at $g/2\pi=1\,\mathrm{kHz}$ and $(5,28,7,5)$ at $6\,\mathrm{kHz}$, with variational bond cap 16 in both cases.

## Differences from the paper

### The published phonon cutoff lowers the correlations above the transition

The published DMRG calculation for Fig. S5 keeps at most $n_{\mathrm{cut}}=10$ phonons per ion and a bond dimension up to 30 ([Supplementary Sec. V.B][secvb]). We repeated it with these settings and then raised the cutoff, shown at the top of each DMRG column. The table gives the correlations of the ten-ion chain at $6\,\mathrm{kHz}$ for separations 1 to 5, and the half-chain and central correlations of the uniform 30-ion chain at $1.6\,g_c^{\mathrm{mf}}$, scaled by $N^{1/4}$. The published values are read from the figures, to about $0.01$. Fig. 2(a) stops at $0.5$, so the first one is extrapolated; the ten-ion endpoint in Fig. 2(f) gives $0.54$.

| Correlation | Published | DMRG, 10 | DMRG, 20 | DMRG, 30 | NGSMPS, no cutoff |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 apart | 0.53 | 0.525 | 0.652 | 0.654 | 0.654 |
| 2 apart | 0.40 | 0.386 | 0.512 | 0.513 | 0.513 |
| 3 apart | 0.30 | 0.284 | 0.402 | 0.403 | 0.403 |
| 4 apart | 0.13 | 0.124 | 0.189 | 0.190 | 0.190 |
| 5 apart | 0.06 | 0.054 | 0.089 | 0.089 | 0.089 |
| Half chain | 1.44 | 1.44 | 1.82 | 1.90 | 1.91 |
| Center | 1.48 | 1.48 | 1.89 | 2.02 | 2.04 |

Ten phonons are too few at these couplings: the most occupied ion holds about 6 on average in the ten-ion chain and 17 in the 30-ion chain. At $n_{\mathrm{cut}}=40$ the 30-ion correlations are $1.91$ and $2.04$. Raising the bond dimension to 48 at $n_{\mathrm{cut}}=10$ changes none of the digits shown.

The paper states the cutoff for Fig. S5 only, so its use in Fig. 2 is inferred from the agreement. The two-, six-, 14- and 16-ion chains were not repeated with a cutoff. All ten [two- and four-ion Fock results](exact_qpt_n2_n4.csv) at or above $g_c^{\mathrm{mf}}$ missed their residual tolerance and are not used here.

### Strong-coupling dynamics in Fig. 3 depend on the phonon cutoff

The published $6\,\mathrm{kHz}$ curves in Fig. 3(d–g) follow our run at local cutoff 8. At $300\,\mu\mathrm{s}$ the central phonon number is $1.62$ at that cutoff, $2.19$ at cutoff 10 and $2.11$ with collective modes, so the published phonon curve is not converged.

Because the paper does not state the local cutoff for [Fig. 3(f, g)][fig3], we calibrated $n_{\mathrm{cut}}=8$ to match the published entropy at $400\,\mu\mathrm{s}$ ($5.13$ bits, compared with $5.55$ bits at cutoff 6). The [higher-cutoff runs](exact_dynamics_n4_cutoff_s8.csv) record spin and phonon observables without entropy, and the second phonon peak near $300\,\mu\mathrm{s}$ appears in both the calculation and [Fig. S9][figs9].

### Lowest mode of 2.13 kHz instead of 2 kHz

For ten ions the reconstructed lowest mode gives a mean-field critical coupling of $4.75\,\mathrm{kHz}$, against the published $4.6\,\mathrm{kHz}$. The stated $2\,\mathrm{kHz}$ gives $4.61\,\mathrm{kHz}$.

Using the spacings from [Supplementary Sec. V.C][secvc] with the highest measured mode as the trap frequency gives $\delta_0/2\pi=2.07$–$2.17\,\mathrm{kHz}$. For four-ion dynamics, reconstructing the modes from the spacings and detunings in [Sec. VI.A][secvia] yields $-29.30\,\mathrm{kHz}$ for the detuning reported as $-29.4\,\mathrm{kHz}$; whether that shift explains the discrepancy in [Fig. S8][figs8] remains open.

### Check the chain length and convergence of the 16-ion prediction

On the largest calibrated chain (16 ions) at $g/2\pi=6\,\mathrm{kHz}$ and bond dimension $\chi=24$, the spin entropy reaches 4.33 bits (close to the $\log_2 24 \simeq 4.585$ ceiling) and the [saved trajectory](td_ngsmps_n16.csv) exhibits a maximum relative energy drift of 3.25% over 400 μs. Bond-dimension convergence and the late-time discrepancy therefore remain unresolved.

[fig3]: https://arxiv.org/html/2110.03227v3#S0.F3
[figs8]: https://arxiv.org/html/2110.03227v3#as1_S6.F8
[figs9]: https://arxiv.org/html/2110.03227v3#as1_S6.F9
[secvb]: https://arxiv.org/html/2110.03227v3#as1_S5.SS2
[secvc]: https://arxiv.org/html/2110.03227v3#as1_S5.SS3
[secvia]: https://arxiv.org/html/2110.03227v3#as1_S6.SS1
