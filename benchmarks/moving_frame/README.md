# Hamiltonian and state split in a moving frame

- **Target:** Modular split between Hamiltonians, Gaussian references, and unitary moving-frame transformations (`LangFirsov` and single-control two-quadrature dressing) from [Shi, Demler & Cirac, 1707.05902](https://arxiv.org/abs/1707.05902v1) (Eqs. (121)–(122), (123)–(138), Apps. B and E) and [1912.11907](https://arxiv.org/abs/1912.11907) (SM28–47).
- **Key result:** Projected imaginary-time velocities match finite-difference Fubini–Study integration to $3\times 10^{-9}$, two-site bond energies match rescaled coordinates within $2\times 10^{-8}$, and the atomic two-quadrature quench matches exact coherence and correlations at all 161 points within $4\times 10^{-9}$.
- **Run both scripts** from the repository root (`quench.py` requires the `figures` extra):

```sh
python benchmarks/moving_frame/bond.py
python benchmarks/moving_frame/quench.py
```

[Independent position-space test](../../test/variational/test_moving_frame.py) · [conventions](../../NOTATION.md) · [quench figure](quench.pdf)

| Owner | Role |
|---|---|
| `operator.DensityPhonon` | Stores Hermitian hopping, real springs, signed coupling, density interaction, and energy offset; contracts physical moments. |
| `vqs.ProductGaussian` | Represents independent boson and fermion factors; provides reference Wick contractions, entropy, and Gaussian projection. |
| `transformations.LangFirsov` | Pulls observables back to the reference, separates Gaussian and cubic generator pieces, and solves the gate metric. |
| `vqs.NonGaussian` | Includes the gate inside the optimized variational state (whereas `operator.InFrame` fixes the gate as an operator parameter). |
| `driver` | Integrates a supplied tangent or solves for stationarity directly on the provided equations. |

## Operator dependence

In units with $\hbar = 1$, the physical energy is the expectation of

$$
H = c^\dagger t c + (x^T K_x x + p^T K_p p)/4 + x^T B_x n + n^T V n/2 + E_0.
$$

Each orbital (including spin) occupies one column; onsite Hubbard repulsion sets the two symmetric cross-spin entries of $V$ to $U$. The operator contracts $\rho_{ij} = \langle c_i^\dagger c_j\rangle$, $\langle nn^T\rangle$ (including anomalous contractions), $\langle xx^T\rangle$, $\langle pp^T\rangle$, and $\langle xn^T\rangle$. SSH bond modulation and trapped-ion exchange strings require an additional operator contraction beyond modifying $t$, making the [ion reduction](../ions/README.md) and parity/LLP reductions separate model classes.

For $U = \exp(i p^T\lambda n)$ with real $\lambda$, $P = \Gamma_{b,pp}$, and $w = \lambda_i - \lambda_j$, pullback gives

$$
U^\dagger x U = x - 2\lambda n,\qquad
\rho^v_{ij} = e^{-i\bar p^T w - w^T P w/2}\rho^G_{ij},\qquad
\langle\delta x\thinspace\delta n^T\rangle_v = -2\lambda D,
\quad D = \langle\delta n\thinspace\delta n^T\rangle_G.
$$

The phase factor $e^{-i\bar p^T w}$ enters whenever orbitals are complex; apply Wick's theorem strictly to the Gaussian reference covariance before dressing with $U$.

For small insertions, [wick.py](../../src/gaussianx/gaussian/wick.py) evaluates ordered products of up to eight linear forms (including a left or right boson Weyl insertion) using $\Gamma_b + i\sigma$ and $\Gamma_f\tau_x$ with unconjugated bilinear coefficient rows. On full lattices, use structured matrix formulas because the recurrence scales exponentially in insertion count; longer fermion products use the [Pfaffian](../../src/gaussianx/gaussian/pfaffian.py), while the boson recurrence is capped at eight.

## Moving frame

Set $L = \dot\lambda$ and $\bar n = \langle n\rangle_G$. Because the generators commute, $O = U^\dagger\dot U = i p^T L n$; projecting out scalar, linear, and quadratic parts leaves the cubic tangent $i\delta p^T L\delta n$ with squared norm $\mathrm{tr}(L^T P L D)$. The compensating reference velocity $C(L)$ has two nonzero blocks:

$$
\delta\Delta_x = 2L\bar n,\qquad
\delta\Gamma_f = [\Gamma_f, O_f],\qquad
O_f = i\thinspace\mathrm{diag}(L^T\bar p, -L^T\bar p).
$$

For $f = E - T S_G$ (or $E$ at $T = 0$), the moving-frame gate velocity solves

$$
P L D = -\tfrac12\left(\partial_\lambda f + C^*\partial_G f\right),
$$

where $\partial_G$ denotes reference derivatives and `jax.linear_transpose` evaluates the pullback via JAX's real differential for complex covectors; $C(L)$ is then added to the projected reference velocity. Unitary frame changes preserve the reference Gaussian entropy exactly, which excludes the normalized nonunitary parity filter of the 2017 paper.

- **Gauge fixing and singularity constraints:** For a fixed-number Slater determinant, a uniform column shift of $\lambda$ is redundant; `fixed_number=True` fixes this gauge redundancy by pinning the last column of $\lambda$ (leaving physical displacements free). Use `fixed_number=True` only when that uniform shift is the sole null direction, since frozen modes or separately conserved spin counts can make the reduced metric singular and the solve applies zero diagonal shift or pseudoinverse regularization. Use the full metric on strict mixed interiors.
- **Generator and real-time scope:** This dense reference implements a real momentum-generated gate, omitting the conjugate coordinate direction of Eq. (138). For frozen-gate real-time propagation, pass `InFrame` explicitly to `RealTime` (which rejects an unparameterized moving state).

## Independent checks

- **Position-space Fubini–Study check:** One oscillator and one complex orbital on two sites yield seven real parameters after gauge fixing. Direct numerical integration of the normalized position wavefunction and central differences produce the full real Fubini–Study metric, matching every projected imaginary-time velocity component to $3\times 10^{-9}$ (including nonzero mean momentum and position–momentum covariance). Fixed-frame real-time evolution conserves energy to $2\times 10^{-9}$ in the short test.
- **Zero-hopping thermal force:** At zero hopping, the thermal force reduces to $P L = B_x - K_x\lambda$, verified for nondiagonal springs and $P$ (validating the nondiagonal thermal force without testing finite-hopping thermal dynamics).
- **Two-site bond run ([bond.py](bond.py)):** With $t = 1$, $\omega_b = 1.25$, $g = 0.63$ (excluding oscillator vacuum energy), the pure seed has one spinless bonding electron and the thermal seed has occupations $(0.85, 0.18)$ at $\mu = 0$ without a fixed-number constraint. Stationary values are $E = -1.22171608364$ ($T = 0$), and $E = -0.77135294117$, $S = 1.4114665766$, $f = -1.47708622946$ ($T = 0.5$).
- **Invariance check:** Halving the step from `0.02` to `0.01`, rescaling $x' = x/\sqrt{\omega_b}$ and $p' = \sqrt{\omega_b}p$, and flipping the bond sign reproduce all three quantities within $2\times 10^{-8}$, confirming unit invariance, gauge fixing, and stationarity on the two-site model.

## Two quadratures, one control

[Quench code](quench.py) · [Figure](quench.pdf) · [Independent wavefunction test](../../test/variational/test_moving_frame.py)

This example specializes the conditional-displacement family of [Shi, Demler & Cirac (2017)](https://arxiv.org/abs/1707.05902v1) (Eqs. (121)–(122) and App. B) to a single occupation control $n_j$ ($n_j^2 = n_j$). With real quadratures $w = (w_x, w_p)$ and $U = \exp(i R^T w n_j)$, Weyl composition yields

$$
U^\dagger R U = R - 2\sigma w n_j,\qquad
U^\dagger dU = i(R^T dw + w^T\sigma dw)n_j.
$$

Because $n_j$ acts on one mode, $w^T\sigma dw\thinspace n_j$ generates a physical single-orbital rotation. After the horizontal lift, the centered tangent has Gram matrix $\nu_j(1 - \nu_j)(\Gamma_b + i\sigma)$ with $\nu_j = \langle n_j\rangle$. For the lifted horizontal differential $g^h$,

$$
\Gamma_b\dot w_\tau = -\frac{g^h_f}{2\nu_j(1 - \nu_j)},\qquad
\dot w_t = \frac{\sigma g^h_E}{2\nu_j(1 - \nu_j)}.
$$

- **Validity and limitations:** The real-time equation is an action-based Hamiltonian projection (distinct in general from mixed-purification least-squares projection). Both equations require a fluctuating occupation ($\nu_j(1 - \nu_j) > 0$). Extending to multiple occupied controls introduces $n_i n_j$ connection terms and spectator-dependent hopping phases, so the single-control equations cannot be broadcast over multiple controls. Unitary dressing preserves reference entropy exactly along any variational trajectory.
- **Atomic quench check:** Starting from one bonding electron and a vacuum oscillator with $g = 0.7$ coupled to orbital 0 ($\omega_b = 1$), zero hopping gives exact analytical coherence $2|\rho_{01}| = \exp[-g^2(1 - \cos t)]$ and correlation $\langle\delta x\thinspace\delta n_0\rangle = -g(1 - \cos t)/2$, matching all 161 samples within $4\times 10^{-9}$ with full oscillator revival at $2\pi$ (whereas a frozen product state yields zero connected correlation).
- **Finite hopping and mixed atomic checks:** At hopping `0.6` over $4\pi$, evolution is variational and halving the step lowers maximum energy drift from $9.7\times 10^{-9}$ to $6\times 10^{-10}$. A separate mixed atomic test confirms thermal entropy conservation under real-time evolution and free-energy decrease under imaginary-time descent.
