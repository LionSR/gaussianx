# Local response and phase coexistence in the Holstein model

[Figure](charge.pdf) · [Response equations](../../src/gaussianx/models/holstein/two_sublattice.py) · [Constrained roots](charge.csv) · [Temperature scan](softening.csv) · [Common tangents](../coexistence/cuts.csv)

**A positive local slope need not rule out coexistence.** At $g=4.3$, $T=0.50$, $\nu=0.60$, the uniform superconductor responds very strongly to an infinitesimal checkerboard field. Its differential stiffness is small and positive. Yet a mixture of a charge-ordered phase and a superconductor has lower free energy at the same mean filling. These are different tests. We use the real, inversion-even, spin-balanced two-sublattice family of [Shi, Demler & Cirac](https://arxiv.org/abs/1912.11907), periodic $50\times50$, $t=1$, $\omega_b=10$. Energy quantities are in units of $t$.

## What the library computes

Write $n_A,n_B$ for the **spin-summed** densities. Their per-spin values are $\nu\pm r$, where $\nu=(n_A+n_B)/4$ and $r=\rho_s=(n_A-n_B)/4$. Local chemical potentials $\mu_A=\mu+b$, $\mu_B=\mu-b$ add $-2\mu\nu-2br$ to the potential per site. This is a physical field, not the staggered *initial guess* in `initial_state`. At constrained stationarity, after relaxing all other fields,

$$
df = 2\mu\,d\nu + 2b\,dr,\qquad
K=\frac{\partial(\mu,b)}{\partial(\nu,r)}=\tfrac12\nabla^2 f.
$$

Use `two_sublattice.at_density` to solve for the Bloch state and the two local chemical potentials together. `density_stiffness` returns $K$, the true relative linear residuals, and two flags. Each column uses the existing matrix-free [implicit response](README.md) with the full phonon and displacement variations. The two sources are scaled by $\sqrt N$ inside the linear system because they enter all momentum blocks. No eigenvalue splitting or matrix symmetrization is used to enforce reciprocity. Require both flags, positive phonon and displacement support, and a regular constrained root at $T>0$. At an ordering threshold the inverse response $db/dr$ can vanish while the density-constrained system remains regular. Do not divide by zero to construct a susceptibility.

[Regression tests](../../test/variational/test_two_sublattice.py) compare the Bloch potential and projected fields to the dense real-space system with sitewise sources, then check both columns by perturbing the densities, reoptimizing, and differentiating the physical free energy. Exchange of the checkerboard origins reverses $b$, $r$ and $\Delta_\pi$, but not the uniform observables. The two off-diagonal entries of $K$ vanish by symmetry on a uniform branch.

## What changes when the order can relax?

At $g=4.3,T=.50$ consider the **mixed-order stationary state** at $\nu=.59$, with $r=.126951$. Its response is

$$
K\simeq\begin{pmatrix}2.345421&0.604322\\0.604322&0.099567\end{pmatrix}.
$$

Clamping $r$ gives $\partial_\nu\mu=+2.345421$. Keeping the source at zero instead, $db=0$ lets $r$ relax, so

$$
\left.\frac{d\mu}{d\nu}\right|_{b=0}=K_{11}-K_{12}K_{21}/K_{22}=-1.322503.
$$

Both values are checked by independent centered solves with $\delta\nu=10^{-5}$. The sign reversal comes from coupling of the mean density to the staggered order. This mixed-order **single** solution is not the two-phase mixture below.

At $\nu=.60$ the **uniform** solution has $\partial_\nu\mu=1.869082$ and $K_{22}=0.0019394734$, or $dr/db=515.604$. The finite increment $\mu(.60)-\mu(.59)=-.0121112$ compares two different branches. Even after division by .01 it is not the local slope. The [source-free continuation](../temperature/merger.py) and the independent zero of $K_{22}$ both put the merger near $\nu=.59944962$. Varying $g$ instead gives a local zero at $g=4.321774$ at the same temperature and $\nu=.60$. Neither number specifies thermodynamic coexistence.

Over the 44 temperatures $0.20,0.21,\ldots,0.63$ at $g=4.3,\nu=.60$, the measured uniform stiffness remains positive. A compiled golden-section search on $[.50,.57]$ ([`solvers.minimum`](../../src/gaussianx/solvers.py), 27 evaluations to $10^{-7}$ in $T$) gives a local minimum $0.000858521$ near $T=.537905$ (the additional row in `softening.csv`, stored from the earlier SciPy bounded search, which ended $3\times10^{-8}$ higher in $T$ at the same stiffness). The figure compares the local slope with the secant **divided by .01**, not the raw plotted increment discussed in the [temperature comparison](../temperature/README.md).

**Conditional check of Fig. 3(a).** At $T=.50$ we used just one digitized ordinate, $|\Delta_\pi|=.03776733$, to fix $r$ at $\nu=.60$. The resulting $\Delta_0=.937433$ is close to the printed .937421. But it requires $b=.000159002$ and has a source-free $f$ higher by $4.07\times10^{-6}$ per site than the uniform state. Removing the field while keeping that state gives a nonzero raw stationarity residual. This is a constrained diagnostic, **not** a prediction of the plotted order, a measurement of the authors' residual, or evidence that the paper applied an external field. Other disconnected solutions have not been excluded.

## Common tangents

At each trial $\mu$, independently reoptimize a CDW and a uniform SC, require distinct orders, and solve $\Omega_{\mathrm{CDW}}=\Omega_{\mathrm{SC}}$ by [bracketed crossing](../../src/gaussianx/observable/coexistence.py), compiled together with both fixed-point solves. Neither density is pinned. Check the change of grand-potential ordering on the two sides, positive endpoint density slopes and $\partial_\mu\Omega=-2\nu$ using reoptimized neighbors. At a mean filling inside the interval use the lever rule. The last column compares the candidate mixture to the [tracked stationary branch](../temperature/cuts.csv), not to an exact many-body free energy.

| $g$ | $T$ | $\nu_{\mathrm{CDW}}$ | $\nu_{\mathrm{SC}}$ | SC fraction at .60 | $(f_{\mathrm{branch}}-f_{\mathrm{mix}})/t$ |
|---:|---:|---:|---:|---:|---:|
|4.3|.20|.500321|.633990|.7457|.002419|
|4.3|.50|.524284|.623473|.7634|.001046|
|4.7|.20|.500034|.663295|.6123|.007503|
|4.7|.50|.508205|.658321|.6115|.005814|
|5.0|.20|.500005|.686336|.5367|.012378|
|5.0|.50|.503473|.683685|.5356|.010800|

At $g=4.3,T=.20$ even the increment is positive, yet the trial mixture still gains free energy. A test based on the increment alone would miss this case. These six bulk comparisons omit interface costs and do not establish the full phase diagram or an unrestricted global minimum.

[Three criteria on 68 temperature cuts](../coexistence/boundaries/README.md) follow the crossing at which the denser endpoint reaches $0.60$ through the whole diagram. A uniform endpoint can be normal rather than superconducting. At $T=.20$ the crossing is near $g=3.815$, whereas the digitized blue stroke of Fig. 1(a) crosses near $4.323$. The stroke instead coincides with the sign change of the increment $\mu(.60)-\mu(.59)$, at $g=4.330$ on that cut.

## Reproduction

Run from the checkout root with the `benchmarks` extra. The scripts use the tabulated [digitization](../temperature/fig3_samples.csv) and [temperature roots](../temperature/cuts.csv). No fit to plotted data enters the crossings or the stiffness scan.

~~~sh
python -B benchmarks/response/charge.py
python -B -m benchmarks.coexistence.cuts
python -B benchmarks/response/figure.py
~~~
