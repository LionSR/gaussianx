# gaussianx notation

For a single bosonic mode, `Delta_R[0]` stores the mean position quadrature and `Gamma_b[0, 0]` stores its variance, which together determine the marginal position density $P(x)$.

<figure class="doc-figure">

[![The vacuum sets the reference. Displacement moves the position distribution and squeezing narrows it.](docs/assets/overview/quadratures.svg)](docs/assets/overview/quadratures.svg)

<figcaption>

Relative to the vacuum reference (dashed curve, zero mean and unit variance), [displacement](https://sirui-lu.com/gaussianx/illustrations/#dressing) shifts the peak and [squeezing](https://sirui-lu.com/gaussianx/illustrations/#squeezing) narrows its width.

</figcaption>

</figure>

Python identifiers match the mathematical symbols including case (for example, `Gamma_f` for $\Gamma_f$), while model-specific reduced coordinates are defined within each model module.

<details>
<summary>Sources for these conventions</summary>

| Reference | Conventions fixed |
|---|---|
| [Shi, Demler & Cirac, 1707.05902](https://arxiv.org/abs/1707.05902v1), Eqs. (19)–(31), (34)–(40), App. E | Canonical operators, Gaussian states, unitaries $U_S$, pure imaginary and real time |
| [Shi, Demler & Cirac, 1912.11907](https://arxiv.org/abs/1912.11907), Eqs. (3)–(10), SM2, SM5 | Thermal states, purification, entropy, free-energy flow |
| [Knörzer, Shi, Demler & Cirac, 2108.13730](https://arxiv.org/abs/2108.13730v2), S12–S43 | Ion coordinates, ordered strings, and spin–phonon observables |

</details>

## Shared operation names

These operations use the same names as `FeedforwardTNS`, with mode axes trailing and any leading batch axes preserved unchanged.

| Operation | Bosons | Fermions |
|---|---|---|
| Dimensionless generator → covariance | `Gamma_b = bosons.thermal_covariance(Omega_b)` | `Gamma_f = fermions.thermal_covariance(Omega_f)` |
| Entropy per independent mode | `bosons.mode_entropy(D_b)` | `fermions.mode_entropy(E_f)` |
| Total von Neumann entropy $S$ | `bosons.entropy(Gamma_b)` | `fermions.entropy(Gamma_f)` |
| Log purity $\ln\mathcal{P}$ | `bosons.log_purity(Gamma_b)` | `fermions.log_purity(Gamma_f)` |
| Real-time covariance derivative | `bosons.real_time_rhs(Gamma_b, h_b)` | `fermions.real_time_rhs(Gamma_f, h_f)` |
| Imaginary time, pure state | `bosons.imaginary_time_rhs(Gamma_b, h_b)` | `fermions.imaginary_time_rhs(Gamma_f, h_f)` |
| Fixed temperature | `bosons.imaginary_time_rhs(Gamma_b, Omega_MF)` | `fermions.imaginary_time_rhs(Gamma_f, F_f)` |

$D_b$ and $E_f$ are the dimensionless **normal-mode spectra** of $\Omega_b$ and $\Omega_f$; passing one scalar per bosonic mode or Nambu pair to `mode_entropy` and summing yields the total von Neumann entropy.

The pure energy fields $h_b, h_f$ and thermal fields $\Omega_{\mathrm{MF}}, \mathcal{F}_f$ are in **energy units**. The covariance derivatives assume a fixed frame; in a moving frame, include the connection $O = U_S^{-1}\partial U_S$.

**Purity** is defined as $\mathcal{P} = \mathrm{tr}\thinspace\rho^2$ and **Rényi-2 entropy** as $S_2 = -\ln\mathcal{P}$ in nats. Spin VMC `state.entropy()` estimates $S_2$ and $\mathcal{P}$, whereas Gaussian states compute the von Neumann entropy $S$ directly.

Reserve $\tilde{\rho} = \Psi\Psi^\dagger$ for an unnormalized spin kernel, $R$ for bosonic quadratures, and $K$ for the Gaussian generator.

## Operators and basis

We set $\hbar = k_B = 1$. The integers $N_b$ and $N_f$ count physical modes (each spin orbital counts once), and doubled vectors have trailing lengths $2N_b$ and $2N_f$ after any batch axes.

Doubled vectors use **blocked order**, placing all first components before all second components:

$$
B = \begin{pmatrix}b\cr b^\dagger\end{pmatrix},\qquad
C = \begin{pmatrix}c\cr c^\dagger\end{pmatrix},\qquad
W_\alpha = \begin{pmatrix}I&I\cr -iI&iI\end{pmatrix},\quad \alpha \in \lbrace b, m\rbrace,
$$

where each identity block $I$ has size $N_b$ or $N_f$. Both $W_b$ and $W_m$ omit the factor $1/\sqrt{2}$, so $W_m^\dagger W_m = 2I$. Shi, Demler & Cirac (2020) use $W$ for $W_m$.

For **spinful fermions**, place all $\downarrow$ orbitals before all $\uparrow$ orbitals in the annihilation vector $c$, then form the Nambu vector $C$. Keep replica pairs $(s, s')$ separate from Nambu doubling.

The quadratures, Majorana operators and symplectic form use the same order.

$$
R = W_b B = \begin{pmatrix}x\cr p\end{pmatrix},\qquad
A = W_m C = \begin{pmatrix}a_1\cr a_2\end{pmatrix},\qquad
\sigma = \begin{pmatrix}0&I\cr -I&0\end{pmatrix}.
$$

The **quadratures** are $x = b + b^\dagger$ and $p = i(b^\dagger - b)$, with $[R_i, R_j] = 2i\sigma_{ij}$. The **Majorana operators** are $a_1 = c + c^\dagger$ and $a_2 = i(c^\dagger - c)$, with $\lbrace A_i, A_j\rbrace = 2\delta_{ij}$.

In blocked order, $\Sigma^y = -i\sigma = \sigma^y \otimes I$, whereas interleaved conventions use $I \otimes \sigma^y$. Always **permute both axes** when importing interleaved matrices, because a single-mode test cannot detect this ordering mismatch.

## Lattice coordinates and hopping

The rows of $A$ are primitive vectors $a_\alpha$. In `Lattice.from_unit_cell`, basis site $b$ has fractional coordinates $f_b$ and position $r_{n,b}=(n+f_b)A$ in cell $n$. The basis index varies fastest. Rectangular cells follow row-major order.

A bond $(b,b',\delta)$ has integer cell offset $\delta$ and displacement $d=(\delta+f_{b'}-f_b)A$ before periodic wrapping. Open faces cut bonds.

- `shells` counts neighbor shells in order of increasing distance. The shortest paths between distinct sites share unit weight. On a two-leg cylinder the two diagonals between a given pair each have weight $1/2$.
- `bonds` lists oriented paths explicitly. Each path and its adjoint have unit weight, including repeated paths.

For parameters that vary across the sample, row $c$ of an array of shape `(n_cells, len(bond_offsets))` contains the bond strengths leaving cell $c$. The columns follow `bond_offsets`. Cutting a boundary removes paths and leaves the column order unchanged. The Bloch matrix requires cell-independent strengths.

With vector potential $A_{\mathrm{ext}}$, a path of weight $w$ contributes $-wt\exp(i A_{\mathrm{ext}}\cdot d)$ at the target row and source column. The reverse entry is its conjugate. With `shells=1` and real $t$, the hopping on a two-site ring is $-t\cos\phi$ with $\phi=A_{\mathrm{ext}}\cdot d$.

`PeriodicLattice` counts one forward step per site along each axis. A scalar $t$ sets the forward amplitude. For values in `bond_dirs` order, the forward amplitude is $(t_d+t_{-d}^*)/2$. For real $t$, `hypercube((2,))` gives $-2t\cos\phi$, while `chain(2)` is a dimer with a single bond and levels $\pm |t|$.

A periodic supercell with integer period matrix $S$ contains $N_c=|\det S|$ cells. The phases $q$ in `q_grid` satisfy $S q^T\in 2\pi\mathbb{Z}^d$ and $q_\alpha=a_\alpha\cdot k$ for Cartesian momentum $k$. The Fourier matrix `F_qr` acts separately on each sublattice. With $F_{k,r}=e^{-ik\cdot r}/\sqrt{N_c}$, the path contributes to the Bloch block of $F H F^\dagger$ as

$$
\Delta H_{b'b}(k)=-w t\exp\left[i(A_{\mathrm{ext}}-k)\cdot d\right].
$$

### Site fields and pair couplings

Scalar site parameters are uniform. A vector with one entry per basis site repeats in each cell. A vector of length `n_sites` follows site order. The chemical potential contributes $-\mu_i n_i$.

`coupling_matrix` adds $+wJ$ for each path between distinct sites and sets the diagonal to zero. For such a symmetric matrix $K$, `laplacian` returns $L=\mathrm{diag}(K\mathbf{1})-K$. Each pair $i\lt j$ contributes once.

| Model | Pair contribution |
|---|---|
| Spins | $-J_{xy}(X_iX_j+Y_iY_j)-J_{zz}Z_iZ_j$, with Pauli matrices by default and spin components for `pauli=False` |
| Springs | $K_{ij}(x_i-x_j)^2/4$ in the quadratures $[x_i,p_j]=2i\delta_{ij}$ |
| Spinless fermions | $V_{ij}(n_i+o_i)(n_j+o_j)$ with `offset` $o_i=0$ by default |

For matrix exchange, an oriented path $i\to j$ contributes $-w\sum_{a,b}J^{ab}O_i^a O_j^b$ with $O^a=\sigma^a$ by default and $O^a=S^a$ for `pauli=False`. The last two array axes are the Cartesian components $(a,b)$. The reverse block is the transpose. Setting $J^{xy}=-D$ and $J^{yx}=D$ gives $wD(O_i^x O_j^y-O_i^y O_j^x)$.

On an oriented path $i\to j$, spinless pairing contributes $w\Delta c_i^\dagger c_j^\dagger$ and its adjoint. The pairing block satisfies $D^T=-D$. For the normal block $h$, the Nambu Hamiltonian includes the constant $\mathrm{tr}(h)/2$ so that the vacuum has zero expectation.

At momentum $k$, `QuadraticFermion.bloch_matrices` orders the block as $(c_k, c_{-k}^\dagger)$. Both halves carry the phase $F_{k,r}\propto e^{-ik\cdot r}$ of `Lattice.F_qr`, so each block is the diagonal block of $F h_f F^\dagger$ and $D(k)^T=-D(-k)$.

### Fermionic Gaussian channels

`gaussian.lindblad.GaussianChannel` acts on $\Gamma_f=\langle CC^\dagger\rangle$ as $\Gamma_f\mapsto X\Gamma_f X^\dagger+Y$. The jump operators are $L_\mu=\sum_j(\ell_{\mu j}c_j+\ell'_{\mu j}c_j^\dagger)$ with the dissipator $L\rho L^\dagger-\tfrac12\lbrace L^\dagger L,\rho\rbrace$. Loss and gain at the same rate $\kappa$ on every mode give $X=e^{-\kappa t}$ and $Y=\tfrac12(1-e^{-2\kappa t})$, so $\Gamma_f-\tfrac12$ decays as $e^{-2\kappa t}$. `decay_rate` returns the rate of $\Gamma_f$ per application, $-2\ln\rho(X)$. Operators of odd fermion parity decay at half this rate.

## Gaussian reference

Take $\langle\cdot\rangle_G$ in the Gaussian reference before any non-Gaussian transformation $U(\xi_u)$. The shifted quadrature $\tilde{R} = R - \Delta_R$ is $\delta R$ in Shi, Demler & Cirac (2018).

| Quantity | Code | Definition | Trailing shape |
|---|---|---|---|
| $\Delta_R$ | `Delta_R` | $\langle R\rangle_G$ | $(2N_b,)$ |
| $\Gamma_b$ | `Gamma_b` | $\langle\lbrace\tilde{R}, \tilde{R}^T\rbrace\rangle_G / 2$ | $(2N_b, 2N_b)$ |
| $\Gamma_m$ | `Gamma_m` | $i\langle[A, A^T]\rangle_G / 2$ | $(2N_f, 2N_f)$ |
| $\Gamma_f$ | `Gamma_f` | $\langle C C^\dagger\rangle_G$ | $(2N_f, 2N_f)$ |

Store one fermionic covariance and derive the other using Eq. (29) of Shi, Demler & Cirac (2018).

$$
\Gamma_f = \tfrac{1}{2}I - \tfrac{i}{4} W_m^\dagger \Gamma_m W_m,
\qquad
\Gamma_m = i(W_m \Gamma_f W_m^\dagger - I).
$$

The **upper normal block** of $\Gamma_f$ is $\langle c_i c_j^\dagger\rangle_G$ and the **lower normal block** is $\langle c_i^\dagger c_j\rangle_G$.

The **vacuum** has $\Delta_R = 0$, $\Gamma_b = I$, $\Gamma_m = -\sigma$, and $\Gamma_f = \mathrm{diag}(I, 0)$.

**Pure Gaussian states** satisfy $\Gamma_b \sigma \Gamma_b = \sigma$ and $\Gamma_m^2 = -I$; never enforce purity on a thermal physical block, and convert external sign or ordering conventions only at the import boundary.

For fermions write $F_{ij}=\langle c_i c_j\rangle$ and include both orders of the indices in $\Vert F\Vert_F^2$. The measure `gaussian_pairing` in [Kraus and Cirac, Eq. (28)](https://arxiv.org/abs/1005.5284v2) is $2\Vert F\Vert_F^2/N_f$, where $N_f$ counts physical modes. The function `gaussian_pairing_per_particle` gives $2\Vert F\Vert_F^2/\langle N\rangle$ for $\langle N\rangle\geq10^{-12}$ and uses a denominator of $10^{-12}$ below this threshold. For the trap plots the benchmark divides this last value by two. This yields the normalization of Eq. (28) at one particle per site on a spinful lattice.

## Pure, thermal, and transformed states

Pure states have the form $|\Psi_{\mathrm{GS}}\rangle = U_{\mathrm{GS}}|0\rangle$ and $|\Psi_{\mathrm{NGS}}\rangle = U_S|\Psi_{\mathrm{GS}}\rangle$. Thermal Gaussian reference states are

$$
\rho_G = Z^{-1}e^{-K},\qquad
K = \tfrac{1}{4}\tilde{R}^T \Omega_b \tilde{R} + \tfrac{i}{4}A^T \Omega_m A
  = \tfrac{1}{4}\tilde{R}^T \Omega_b \tilde{R} + \tfrac{1}{2}C^\dagger \Omega_f C.
$$

Use **dimensionless generators** `Omega_b`, `Omega_m`, and `Omega_f` rather than passing single-particle energy matrices directly; the fermionic relations are $\Omega_f = i W_m^\dagger \Omega_m W_m / 2$ and $\Gamma_f = (I + e^{-\Omega_f})^{-1}$.

For **one fermion mode** of energy $\epsilon > 0$, $\Omega_f = \mathrm{diag}(\beta\epsilon, -\beta\epsilon)$ gives occupation $1/(1 + e^{\beta\epsilon})$.

For the Hubbard model, `hubbard_equilibrium` writes the uniform potential as $+\mu N$, the term that `Hubbard.with_potential(mu)` adds. The chemical potential passed to `mean_field.bcs_at_potential` has the opposite sign. With the convention $-\mu_\sigma N_\sigma$ of `SpinImbalancedHubbard`, set $\mu_\uparrow=\mu_\downarrow=-\mu$ for the same potential. Replacing $u n_\uparrow n_\downarrow$ by $u(n_\uparrow-1/2)(n_\downarrow-1/2)$ adds $-uN/2+uV/4$ on $V$ sites.

The Hubbard lattice solvers and `attractive_gaussian_bounds` count one bond on a periodic axis of length two. For this convention use `dispersion_cubic(..., double_bonds=False)`. Counting the two directions separately gives levels $\pm2t$ in place of $\pm t$ on the two-site ring. Set `double_bonds=True` in both the dispersion and the bound for this convention.

In the Hubbard singlet block the Gibbs limit assigns weight $1/2$ to each zero mode. At zero temperature the derivative of the spectral projector requires a gap about zero. For the free uniform gas the numerical tolerance at the Fermi level is $32\epsilon_{\mathrm{mach}}\max_k|\varepsilon_k|$. Comparing two computed levels in a partially occupied shell uses twice this tolerance.

At fixed integer particle number, `FermionGaussian.fermi_sea` fills the lowest $N$ orbitals. For $0\lt N\lt N_f$ its occupied projector is differentiable when $\varepsilon_N<\varepsilon_{N+1}$ in increasing order with indices starting at one. Degeneracies within either subspace are allowed. A degeneracy across the cut leaves the occupied subspace nonunique.

For **one harmonic oscillator** of frequency $\omega$, $\Omega_b = \beta\omega I$ gives $\Gamma_b = \coth(\beta\omega / 2)\thinspace I$.

Transformed thermal states and their purifications are

$$
\rho_v(\xi) = U(\xi_u)\thinspace\rho_G(\xi_g)\thinspace U(\xi_u)^\dagger,\qquad
|\Psi_v(\xi)\rangle = [U(\xi_u) \otimes I]\thinspace|\Psi_G(\xi_g)\rangle,
$$

where $|\Psi_G\rangle$ purifies $\rho_G$. A unitary transformation $U(\xi_u)$ preserves von Neumann entropy ($S(\rho_v) = S(\rho_G)$), whereas **nonunitary parity filters** do not.

For fermions alone, use the **full Nambu trace** for $S = -\mathrm{tr}(\Gamma_f \ln\Gamma_f)$ and $\ln\mathrm{tr}\thinspace\rho_G^2 = \tfrac{1}{2}\mathrm{tr}\thinspace\ln[\Gamma_f^2 + (I - \Gamma_f)^2]$. One maximally mixed fermion mode has $S = \ln 2$ and purity $\mathcal{P} = 1/2$.

## Fields, energy, and time

Use $t$ for real time, $\tau$ for imaginary-time flow, and $\beta = 1/T$ for inverse temperature. Always state whether an energy or free energy is total, per site, or shifted by a constant.

For the unperturbed **Gaussian PEPS parent** in [Wahl et al., Fig. 3](https://arxiv.org/html/1405.0447v2#S2.F3), the single-particle energies are $-q$ and $+q$, where $q=\det(D-G_{\mathrm{in}})$. The band separation is $2q$. At $\lambda=1/2$ and $(k_x,k_y)=(\pi,\pi)$ the energies are $-4$ and $+4$, and the separation is $8$. Earlier versions of `wahl_frustration_free_hamiltonian_k` doubled the unperturbed term. The perturbation coefficients are unchanged.

The **pure-state energy fields** $h_\Delta, h_b, h_m, h_f$ follow Shi, Demler & Cirac (2018). The gauge connection $O = U_S^{-1}\partial U_S$ adds moving-frame terms.

The **free-energy operator** is $F(\rho) = H + T\ln\rho$, the **scalar free energy** is $f(\rho) = \mathrm{tr}(\rho F) = E - TS$, and unprojected imaginary-time flow obeys $\partial_\tau \rho = -\lbrace F - f, \rho\rbrace$.

The **projected thermal fields** $\Omega_{\mathrm{MF}} = \Omega_0 - T\Omega_b$ and $\mathcal{F}_f = \mathcal{H}_f - T\Omega_f$ follow SM37–45 of Shi, Demler & Cirac (2020). In code, `Omega_MF` is the bosonic field, while `H_f` and `F_f` are the $(2N_f, 2N_f)$ Nambu matrices $\mathcal{H}_f$ and $\mathcal{F}_f$; the [BCS benchmark](benchmarks/shi_bcs/README.md) defines its reduced Pauli coordinates locally.

The homogeneous Hubbard response uses the quasiparticle energies `HubbardBCSState.E_k` measured from the selected reference state. A paired BCS ground state has $E_k=\sqrt{\xi_k^2+\Delta^2}$. In a normal determinant with occupations $n_k\in\lbrace0,1\rbrace$, $E_k=(1-2n_k)\xi_k$ is the energy of a particle on an empty level or a hole on an occupied one. This equals $|\xi_k|$ when the levels are filled by the sign of $\xi_k$. Minimizing over discrete spin-balanced fillings can give a different occupation at the last shell.

The **electron–phonon coupling** $\lambda_{ln}$ is named `lam` in Python because `lambda` is a reserved keyword. Hopping renormalization uses the difference $w_{l,nm} = \lambda_{ln} - \lambda_{lm}$, whereas pairing uses the sum; the [Holstein displacement benchmark](benchmarks/holstein/README.md) fixes the sign of $G$ across models.

Keep the bosonic displacement $\Delta_R$ distinct from the superconducting gap $\Delta$. Name the trapped-ion stiffness `beta_trap` to distinguish it from inverse temperature $\beta$.

For a **quartet** the interleaved Majoranas in `QuartetGaussian` are $c_{2j}=a_j^\dagger+a_j$ and $c_{2j+1}=-i(a_j^\dagger-a_j)$, with indices starting at zero. In the dimer basis the bonding orbitals precede the antibonding orbitals and the down spin precedes the up spin within each pair. A particle–hole transformation of both bonding orbitals maps the reference quartet to

$$
\left(\cos\beta\thinspace b_\downarrow^\dagger b_\uparrow^\dagger
-\sin\beta\thinspace d_\downarrow^\dagger d_\uparrow^\dagger\right)|0\rangle .
$$

Indeed $b_\downarrow b_\uparrow b_\downarrow^\dagger b_\uparrow^\dagger|0\rangle=-|0\rangle$. An occupied dimer has total double occupancy $(1-\sin(2\beta))/2$. This fixes the sign in the description of `dimer_tiling` and leaves the stored states unchanged.

Changing any mode order, normalization, unit, or sign breaks the scientific API. Record any change here and add a test checking both conventions first.
