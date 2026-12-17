# What belongs to the Hamiltonian and what belongs to the state?

Run `python benchmarks/moving_frame/bond.py` from the repository root. See also the [independent position-space test](../../test/variational/test_moving_frame.py) and [conventions](../../NOTATION.md). The reference equations are [Shi, Demler & Cirac, 1707.05902](https://arxiv.org/abs/1707.05902v1), Eqs. (123)–(138), App. E, and [1912.11907](https://arxiv.org/abs/1912.11907), SM28–47.

| Owner | Role |
|---|---|
| `operator.DensityPhonon` | Hermitian hopping, real springs, signed coupling, density interaction and energy offset. Contracts physical moments. |
| `vqs.ProductGaussian` | Independent boson and fermion factors; reference Wick contractions, entropy, Gaussian projection. |
| `transformations.LangFirsov` | Pull an observable back to the reference, separate Gaussian and cubic pieces of the generator, and solve the gate metric. |
| `vqs.NonGaussian` | Include the gate in the optimized state. In `operator.InFrame` it is instead a fixed operator parameter. |
| `driver` | Integrate the supplied tangent or solve for stationarity. Does not select a model or infer the missing tangent from an energy. |

## Operator dependence

The physical energy, in units with $\hbar=1$, is the expectation of

$$
H=c^\dagger t c + (x^T K_x x + p^T K_p p)/4+x^T B_x n+n^T V n/2+E_0.
$$

Use a column per orbital, including spin; for onsite Hubbard interactions set the two symmetric cross-spin entries of $V$ to $U$. The operator contracts the moments $\rho_{ij}=\langle c_i^\dagger c_j\rangle$, $\langle nn^T\rangle$, $\langle xx^T\rangle$, $\langle pp^T\rangle$ and $\langle xn^T\rangle$. Anomalous contractions enter $\langle nn^T\rangle$. An SSH bond modulation or an ion exchange string needs an **additional operator contraction**; changing only $t$ is not sufficient. The [ion reduction](../ions/README.md) and the parity/LLP reductions are not interchangeable with this density model.

With $U=\exp(i p^T\lambda n)$, real $\lambda$, $P=\Gamma_{b,pp}$ and $w=\lambda_i-\lambda_j$,

$$
U^\dagger x U=x-2\lambda n,\qquad
\rho^v_{ij}=e^{-i\bar p^Tw-w^TPw/2}\rho^G_{ij},\qquad
\langle\delta x\,\delta n^T\rangle_v=-2\lambda D,
\quad D=\langle\delta n\,\delta n^T\rangle_G.
$$

The hopping phase is essential for complex orbitals. Do **not** close Wick on the output covariance. In the Gaussian reference [wick.py](../../src/gaussianx/gaussian/wick.py) handles ordered products of up to eight linear forms, including a left or right boson Weyl insertion. It uses $\Gamma_b+i\sigma$ and $\Gamma_f\tau_x$ with bilinear (not conjugated) coefficient rows. Use the structured matrix formulas for whole lattices; the short recurrence is exponential in the insertion count. Longer fermion products use the [Fermix Pfaffian](../pfaffian/README.md); the boson expansion is bounded at eight.

## Moving frame

Let $L=\dot\lambda$, $\bar n=\langle n\rangle_G$. Since the generators commute, $O=U^\dagger\dot U=i p^T L n$. After separating its scalar, linear and quadratic parts the remaining tangent is $i\delta p^TL\delta n$. Its squared norm is $\mathrm{tr}(L^T P L D)$. The compensating reference velocity $C(L)$ has only two nonzero components:

$$
\delta\Delta_x=2L\bar n,\qquad
\delta\Gamma_f=[\Gamma_f,O_f],\qquad
O_f=i\,\mathrm{diag}(L^T\bar p,-L^T\bar p).
$$

For $f=E-TS_G$ (or $E$ at zero temperature), solve

$$
P L D=-\tfrac12\left(\partial_\lambda f+C^*\partial_G f\right).
$$

Here $\partial_G$ denotes reference derivatives. `jax.linear_transpose` applies the pullback with JAX's real differential for complex covectors. Add $C(L)$ to the projected reference velocity. Only a **unitary** change of frame inherits the Gaussian entropy; the normalized nonunitary parity filter of the 2017 paper is not in this class.

For a fixed-number Slater determinant the uniform column shift is redundant. `fixed_number=True` pins the last column, not the physical displacement. Use it only when this is the sole null direction. Frozen modes or separately fixed spin counts can make the reduced solve singular. No diagonal shift or pseudoinverse is inserted. For a strict mixed interior use the full metric. This dense reference uses a real momentum-generated gate; it does not impose or solve the missing conjugate direction of Eq. (138). `RealTime` accepts the reference with `InFrame` (frozen gate), not a silently frozen moving state.

## Independent checks

- A single oscillator and one complex orbital on two sites give seven real parameters after gauge fixing. Direct integration of the normalized position wavefunction and central differences form the full real Fubini–Study metric. All components of the projected imaginary-time velocity agree with the code to within $3\times10^{-9}$, including nonzero mean momentum and position–momentum covariance. The fixed-frame real-time evolution conserves energy to $2\times10^{-9}$ in the short test.
- At zero hopping the thermal force reduces to $P L=B_x-K_x\lambda$, checked for nondiagonal springs and $P$. This limiting case is not a general validation of thermal dynamics.
- [Two-site run](bond.py): $t=1$, $\omega_b=1.25$, $g=0.63$, excluding the oscillator vacuum energy. The pure seed has one spinless bonding electron. The thermal seed has occupations $(0.85,0.18)$ and no fixed-number constraint; chemical potential zero. At $T=0$, total $E=-1.22171608364$; at $T=0.5$, $E=-0.77135294117$, $S=1.4114665766$, $f=-1.47708622946$. Halving the step from 0.02 to 0.01 and changing to $x'=x/\sqrt{\omega_b}$, $p'=\sqrt{\omega_b}p$ plus a bond sign change reproduce all three quantities within $2\times10^{-8}$. This tests units, gauge and stationarity, not a global energy minimum or a full ion Hamiltonian.

## Two quadratures, one control

[Quench code](quench.py) · [Figure](quench.pdf) · [Independent wavefunction test](../../test/variational/test_moving_frame.py)

Run `python benchmarks/moving_frame/quench.py` with the `figures` extra. The conditional displacement belongs to the family in [Shi, Demler & Cirac (2017)](https://arxiv.org/abs/1707.05902v1), Eqs. (121)–(122) and App. B. This is a specialization of their ansatz, not a claim that the unitary is new.

For one occupation $n_j^2=n_j$ and real $w=(w_x,w_p)$, consider $U=\exp(i R^Tw n_j)$. Weyl composition gives both

$$
U^\dagger R U=R-2\sigma w n_j,\qquad
U^\dagger dU=i(R^Tdw+w^T\sigma dw)n_j.
$$

The second term rotates **one orbital**; it is not a global phase. After the horizontal lift, the centered tangent has Gram matrix $\nu_j(1-\nu_j)(\Gamma_b+i\sigma)$ with $\nu_j=\langle n_j\rangle$. For the horizontal differential $g^h$ defined by the lift above,

$$
\Gamma_b\dot w_\tau=-\frac{g^h_f}{2\nu_j(1-\nu_j)},\qquad
\dot w_t=\frac{\sigma g^h_E}{2\nu_j(1-\nu_j)}.
$$

The latter is an action-based Hamiltonian projection. It is not in general the mixed-purification least-squares projection. Both use a fluctuating control. Multiple occupied controls would give terms $n_i n_j$ in the connection and spectator-dependent phases in hopping. The single-control equations cannot simply be broadcast over those controls. Unitary dressing retains the reference entropy exactly, regardless of the quality of this variational projection.

The quench starts with one bonding electron, vacuum oscillator, $g=0.7$ coupled to orbital zero, $\omega_b=1$. At zero hopping the exact coherence $2|\rho_{01}|=\exp[-g^2(1-\cos t)]$ and $\langle\delta x\,\delta n_0\rangle=-g(1-\cos t)/2$ agree at all 161 observations within $4\times10^{-9}$. The oscillator packets return at $2\pi$. At hopping 0.6 the evolution over $4\pi$ is variational; halving the step reduced maximum energy drift from $9.7\times10^{-9}$ to $6\times10^{-10}$. A frozen product cannot generate the connected correlation. A separate mixed atomic test checks thermal entropy conservation under real-time motion and free-energy decrease under descent.
