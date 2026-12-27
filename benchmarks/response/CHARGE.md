# Local response and phase coexistence in the Holstein model

[Figure](charge.pdf) · [Response equations](../../src/gaussianx/models/holstein/two_sublattice.py) · [Constrained roots](charge.csv) · [Temperature scan](softening.csv) · [Common tangents](../coexistence/cuts.csv)

- **Takeaway:** Local stability and thermodynamic coexistence are distinct criteria. At $g = 4.3$, $T = 0.50$, $\nu = 0.60$, the uniform superconductor has small positive checkerboard stiffness ($K_{22} = 0.0019394734$, susceptibility $dr/db = 515.604$), yet a two-phase mixture of CDW and SC lowers the free energy by $0.001046\thinspace t$ per site at the same mean filling.
- **Model:** Real, inversion-even, spin-balanced two-sublattice family of [Shi, Demler & Cirac (`arXiv:1912.11907`)](https://arxiv.org/abs/1912.11907) on a periodic $50\times 50$ lattice with $t = 1$ and $\omega_b = 10$; all energies are in units of $t$.
- **Run** from the checkout root with the `benchmarks` extra (using the tabulated [digitization](../temperature/fig3_samples.csv) and [temperature roots](../temperature/cuts.csv); no fit to plotted data enters the crossings or the stiffness scan):

~~~sh
python -B benchmarks/response/charge.py
python -B -m benchmarks.coexistence.cuts
python -B benchmarks/response/figure.py
~~~

## What the library computes

Write $n_A, n_B$ for the **spin-summed** sublattice densities. Their per-spin values are $\nu \pm r$, where $\nu = (n_A + n_B)/4$ and $r = \rho_s = (n_A - n_B)/4$. Local chemical potentials $\mu_A = \mu + b$ and $\mu_B = \mu - b$ add $-2\mu\nu - 2br$ to the potential per site, where $b$ enters the Hamiltonian as a physical external field (distinct from the temporary staggered seed passed to `initial_state`). At constrained stationarity, after relaxing all remaining fields,

$$
df = 2\mu\thinspace d\nu + 2b\thinspace dr,\qquad
K=\frac{\partial(\mu,b)}{\partial(\nu,r)}=\tfrac12\nabla^2 f.
$$

- **Constrained solves and stiffness:** `two_sublattice.at_density` solves jointly for the Bloch state and the two local chemical potentials $(\mu, b)$. `density_stiffness` returns the stiffness matrix $K$, true relative linear residuals, and two status flags, computing each column via the matrix-free [implicit response](README.md) with full phonon and displacement variations. Both sources are scaled by $\sqrt{N}$ inside the linear system because they couple to every momentum block.
- **Regularity and symmetry:** Reciprocity emerges directly from the linear solves without eigenvalue splitting or matrix symmetrization. Valid outputs require both status flags, positive phonon and displacement support, and a regular constrained root at $T > 0$. Because $db/dr$ vanishes at an ordering threshold while the density-constrained system stays regular, the library reports $K$ directly and avoids inverting singular stiffness matrices.
- **Verification:** [Regression tests](../../test/variational/test_two_sublattice.py) verify the Bloch potential and projected fields against the dense real-space system with sitewise sources, then verify both columns of $K$ by perturbing $(\nu, r)$, reoptimizing, and differentiating the physical free energy. Exchanging the $A$ and $B$ sublattices reverses $b$, $r$, and $\Delta_\pi$ while leaving uniform observables invariant; on a uniform branch, the off-diagonal entries of $K$ vanish by symmetry.

## Effect of order-parameter relaxation

At $g = 4.3$, $T = 0.50$, the **mixed-order stationary state** at $\nu = 0.59$ ($r = 0.126951$) has stiffness matrix

$$
K\simeq\begin{pmatrix}2.345421&0.604322\cr 0.604322&0.099567\end{pmatrix}.
$$

Clamping $r$ yields $\partial_\nu\mu = +2.345421$. Holding the staggered field fixed at zero ($db = 0$) allows $r$ to relax, giving

$$
\left.\frac{d\mu}{d\nu}\right|_{b=0}=K_{11}-K_{12}K_{21}/K_{22}=-1.322503.
$$

Independent centered solves with $\delta\nu = 10^{-5}$ verify both values. Coupling between mean density and staggered order drives this sign reversal within a single homogeneous mixed-order state (distinct from the macroscopic two-phase mixture below).

At $\nu = 0.60$, the **uniform** superconductor has $\partial_\nu\mu = 1.869082$ and $K_{22} = 0.0019394734$ ($dr/db = 515.604$). Because the mixed branch merges into the uniform branch near $\nu = 0.59944962$—confirmed independently by the [source-free continuation](../temperature/merger.py) and by the zero of $K_{22}$—the finite increment $\mu(0.60) - \mu(0.59) = -0.0121112$ bridges two distinct branches and differs from the local slope even when divided by $0.01$.

Sweeping $g$ at $T = 0.50$, $\nu = 0.60$ places the local $K_{22} = 0$ threshold at $g = 4.321774$; both thresholds identify local spinodal instabilities of a single stationary branch.

Over the 44 temperatures $0.20, 0.21, \ldots, 0.63$ at $g = 4.3$, $\nu = 0.60$, the uniform stiffness stays positive. A compiled golden-section search on $[0.50, 0.57]$ ([`solvers.minimum`](../../src/gaussianx/solvers.py), 27 evaluations to $10^{-7}$ in $T$) locates a local minimum of $0.000858521$ near $T = 0.537905$ (the additional row in [softening.csv](softening.csv) comes from an earlier SciPy bounded search ending $3\times 10^{-8}$ higher in $T$ at the same stiffness).

[charge.pdf](charge.pdf) compares the local slope against the secant $[\mu(0.60) - \mu(0.59)] / 0.01$; the unscaled raw increment is examined in the [temperature comparison](../temperature/README.md).

**Conditional check of Fig. 3(a).** Fixing $r$ at $T = 0.50$, $\nu = 0.60$ to reproduce one digitized ordinate ($|\Delta_\pi| = 0.03776733$) yields $\Delta_0 = 0.937433$ (close to the printed $0.937421$), but requires $b = 0.000159002$ and raises the source-free free energy $f$ by $4.07\times 10^{-6}$ per site above the uniform state. Removing $b$ while holding this state fixed leaves a nonzero raw stationarity residual. This check serves strictly as a constrained consistency diagnostic at fixed $r$; disconnected stationary branches outside the tested continuation path remain possible.

## Common tangents

At each trial $\mu$, the solver independently reoptimizes a CDW state and a uniform SC state with distinct orders and finds $\Omega_{\mathrm{CDW}} = \Omega_{\mathrm{SC}}$ by [bracketed crossing](../../src/gaussianx/observable/coexistence.py), compiled jointly with both fixed-point solves with both densities free.

Each crossing is verified by checking the sign reversal of $\Omega_{\mathrm{CDW}} - \Omega_{\mathrm{SC}}$ across the bracket, positive endpoint density slopes, and $\partial_\mu\Omega = -2\nu$ against reoptimized neighbors. Inside the coexistence interval, phase fractions follow the lever rule; the final column compares the coexistence mixture against the [tracked stationary branch](../temperature/cuts.csv) within this variational family.

| $g$ | $T$ | $\nu_{\mathrm{CDW}}$ | $\nu_{\mathrm{SC}}$ | SC fraction at .60 | $(f_{\mathrm{branch}}-f_{\mathrm{mix}})/t$ |
|---:|---:|---:|---:|---:|---:|
|4.3|.20|.500321|.633990|.7457|.002419|
|4.3|.50|.524284|.623473|.7634|.001046|
|4.7|.20|.500034|.663295|.6123|.007503|
|4.7|.50|.508205|.658321|.6115|.005814|
|5.0|.20|.500005|.686336|.5367|.012378|
|5.0|.50|.503473|.683685|.5356|.010800|

At $g = 4.3$, $T = 0.20$, the finite increment $\mu(0.60) - \mu(0.59)$ is positive, yet the two-phase mixture still lowers the free energy by $0.002419\thinspace t$ per site. These six bulk Maxwell constructions omit interface energies and remain confined to the two-sublattice variational family.

[Three criteria on 68 temperature cuts](../coexistence/boundaries/README.md) follow the crossing where the denser endpoint reaches $\nu = 0.60$ across the full diagram (the uniform endpoint can be either superconducting or normal). At $T = 0.20$, this boundary crosses near $g = 3.815$, whereas the digitized blue stroke of Fig. 1(a) crosses near $g = 4.323$, coinciding with the sign change of $\mu(0.60) - \mu(0.59)$ at $g = 4.330$ on that cut.
