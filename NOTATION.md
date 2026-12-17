# gaussianx notation

This document fixes the canonical mathematical symbols, basis orderings, covariance signs, and units used across gaussianx derivations, code, docstrings, examples, and tests. Every public Python identifier matches its corresponding equation symbol and preserves case (for example, the Nambu covariance matrix $\Gamma_f$ is named `Gamma_f` so its basis is explicit). The table below specifies the package naming convention, and any local coordinate reduction is defined at its point of use.

| Authority | Conventions fixed |
|---|---|
| [Shi, Demler & Cirac, 1707.05902](https://arxiv.org/abs/1707.05902v1), Eqs. (19)–(31), (34)–(40), App. E | Canonical operators, Gaussian states, the families $U_S$, pure imaginary and real time |
| [Shi, Demler & Cirac, 1912.11907](https://arxiv.org/abs/1912.11907), Eqs. (3)–(10), SM2, SM5 | Thermal states, purification, entropy, free-energy flow |
| [Knörzer, Shi, Demler & Cirac, 2108.13730](https://arxiv.org/abs/2108.13730v2), S12–S43 | Ion coordinates, ordered strings, and spin–phonon observables |

## Shared operation names

The operations below share a single naming convention with `FeedforwardTNS`. Matrix arguments carry trailing mode axes, and any leading batch axes are preserved in the output. Each mode-entropy call operates on one scalar per independent mode; sum across modes to obtain the total entropy over the doubled basis.

| Operation | Bosons | Fermions |
|---|---|---|
| Dimensionless generator → covariance | `Gamma_b = bosons.thermal_covariance(Omega_b)` | `Gamma_f = fermions.thermal_covariance(Omega_f)` |
| Entropy per independent mode | `bosons.mode_entropy(D_b)` | `fermions.mode_entropy(E_f)` |
| Total von Neumann entropy $S$ | `bosons.entropy(Gamma_b)` | `fermions.entropy(Gamma_f)` |
| Log purity $\ln\mathcal{P}$ | `bosons.log_purity(Gamma_b)` | `fermions.log_purity(Gamma_f)` |
| Real-time covariance derivative | `bosons.real_time_rhs(Gamma_b, h_b)` | `fermions.real_time_rhs(Gamma_f, h_f)` |
| Imaginary time, pure state | `bosons.imaginary_time_rhs(Gamma_b, h_b)` | `fermions.imaginary_time_rhs(Gamma_f, h_f)` |
| Fixed temperature | `bosons.imaginary_time_rhs(Gamma_b, Omega_MF)` | `fermions.imaginary_time_rhs(Gamma_f, F_f)` |

- **Normal-mode spectra and energy fields:** The vectors $D_b$ and $E_f$ denote the dimensionless normal-mode spectra of the generators $\Omega_b$ and $\Omega_f$; supply one entry per bosonic oscillator or one representative per Nambu pair to `mode_entropy` when summing. The pure energy fields $h_b, h_f$ and thermal fields $\Omega_{\mathrm{MF}}, \mathcal{F}_f$ carry energy units. The covariance derivatives above apply in a fixed frame; moving-frame dynamics requires adding the connection $O = U_S^{-1}\partial U_S$ separately.
- **Purity, Rényi-2 entropy, and spin kernels:** Shared results report the purity $\mathcal{P} = \mathrm{tr}\,\rho^2$ and Rényi-2 entropy $S_2 = -\ln\mathcal{P}$ in nats. The spin VMC estimator `state.entropy()` estimates $S_2$ and $\mathcal{P}$, whereas Gaussian states compute the von Neumann entropy $S$ separately. Reserve $\tilde{\rho} = \Psi\Psi^\dagger$ for an unnormalized spin kernel, keeping $R$ for bosonic quadratures and $K$ for the Gaussian generator.
- **Spin ordering:** For spinful fermions, group all $\downarrow$ orbitals before all $\uparrow$ orbitals in the annihilation vector $c$, then form the doubled Nambu vector $C$. Keep replica pairs $(s, s')$ distinct from Nambu doubling.

## Operators and basis

All calculations set $\hbar = k_B = 1$. The integers $N_b$ and $N_f$ count physical modes (each spin orbital counts as one mode in spinful models), so doubled vectors have trailing length $2N_b$ and $2N_f$. Batch axes always precede mode axes. Every doubled operator vector uses **blocked** ordering, placing all first components before all second components:

$$
B = \begin{pmatrix}b\\b^\dagger\end{pmatrix},\qquad
C = \begin{pmatrix}c\\c^\dagger\end{pmatrix},\qquad
W_\alpha = \begin{pmatrix}I&I\\-iI&iI\end{pmatrix},\quad \alpha \in \{b, m\},
$$

with each identity block $I$ sized to its sector ($N_b$ or $N_f$). Neither basis matrix $W_b$ nor $W_m$ carries a $1/\sqrt{2}$ factor, so $W_m^\dagger W_m = 2I$. The matrix $W$ in Shi, Demler & Cirac (2020) equals $W_m$ in this convention.

$$
R = W_b B = \begin{pmatrix}x\\p\end{pmatrix},\qquad
A = W_m C = \begin{pmatrix}a_1\\a_2\end{pmatrix},\qquad
\sigma = \begin{pmatrix}0&I\\-I&0\end{pmatrix}.
$$

These definitions yield $x = b + b^\dagger$, $p = i(b^\dagger - b)$, $a_1 = c + c^\dagger$, $a_2 = i(c^\dagger - c)$, and canonical algebra $[R_i, R_j] = 2i\sigma_{ij}$ and $\{A_i, A_j\} = 2\delta_{ij}$. In blocked order, the symplectic matrix satisfies $\Sigma^y = -i\sigma = \sigma^y \otimes I$. The alternative convention $I \otimes \sigma^y$ acts on interleaved components; permute both matrix axes when converting from interleaved sources, because a single-mode check cannot distinguish the two orderings.

## Gaussian reference

All averages $\langle\cdot\rangle_G$ in this section are evaluated in the Gaussian reference state prior to any non-Gaussian transformation $U(\xi_u)$. Write the shifted bosonic quadrature as $\tilde{R} = R - \Delta_R$ (denoted $\delta R$ in Shi, Demler & Cirac 2018).

| Quantity | Code | Definition | Trailing shape |
|---|---|---|---|
| $\Delta_R$ | `Delta_R` | $\langle R\rangle_G$ | $(2N_b,)$ |
| $\Gamma_b$ | `Gamma_b` | $\langle\{\tilde{R}, \tilde{R}^T\}\rangle_G / 2$ | $(2N_b, 2N_b)$ |
| $\Gamma_m$ | `Gamma_m` | $i\langle[A, A^T]\rangle_G / 2$ | $(2N_f, 2N_f)$ |
| $\Gamma_f$ | `Gamma_f` | $\langle C C^\dagger\rangle_G$ | $(2N_f, 2N_f)$ |

Store one independent fermionic covariance matrix and derive the other via Eq. (29) of Shi, Demler & Cirac (2018):

$$
\Gamma_f = \tfrac{1}{2}I - \tfrac{i}{4} W_m^\dagger \Gamma_m W_m,
\qquad
\Gamma_m = i(W_m \Gamma_f W_m^\dagger - I).
$$

- **Block structure:** The upper normal block of $\Gamma_f$ is $\langle c_i c_j^\dagger\rangle_G$ and the lower normal block is $\langle c_i^\dagger c_j\rangle_G$.
- **Vacuum values:** The vacuum state has $\Delta_R = 0$, $\Gamma_b = I$, $\Gamma_m = -\sigma$, and $\Gamma_f = \mathrm{diag}(I, 0)$.
- **Purity constraints:** Pure Gaussian states satisfy $\Gamma_b \sigma \Gamma_b = \sigma$ and $\Gamma_m^2 = -I$. Never enforce purity on a thermal physical block, and convert external sign or ordering conventions at the import boundary only.

## Pure, thermal, and transformed states

Pure-state ansatzes take the form $|\Psi_{\mathrm{GS}}\rangle = U_{\mathrm{GS}}|0\rangle$ and $|\Psi_{\mathrm{NGS}}\rangle = U_S|\Psi_{\mathrm{GS}}\rangle$. Thermal Gaussian reference states are written as

$$
\rho_G = Z^{-1}e^{-K},\qquad
K = \tfrac{1}{4}\tilde{R}^T \Omega_b \tilde{R} + \tfrac{i}{4}A^T \Omega_m A
  = \tfrac{1}{4}\tilde{R}^T \Omega_b \tilde{R} + \tfrac{1}{2}C^\dagger \Omega_f C.
$$

The dimensionless generators `Omega_b`, `Omega_m`, and `Omega_f` are distinct from single-particle energy matrices. They satisfy the matrix identities $\Omega_f = i W_m^\dagger \Omega_m W_m / 2$ and $\Gamma_f = (I + e^{-\Omega_f})^{-1}$. For a single fermionic mode of energy $\epsilon > 0$, $\Omega_f = \mathrm{diag}(\beta\epsilon, -\beta\epsilon)$ yields occupation $1/(1 + e^{\beta\epsilon})$; for a single harmonic oscillator of frequency $\omega$, $\Omega_b = \beta\omega I$ yields $\Gamma_b = \coth(\beta\omega / 2)\,I$.

Transformed thermal density operators and their purifications are parameterized as

$$
\rho_v(\xi) = U(\xi_u)\,\rho_G(\xi_g)\,U(\xi_u)^\dagger,\qquad
|\Psi_v(\xi)\rangle = [U(\xi_u) \otimes I]\,|\Psi_G(\xi_g)\rangle,
$$

where the pure state $|\Psi_G\rangle$ purifies the thermal reference $\rho_G$. When $U(\xi_u)$ is unitary, the von Neumann entropy is invariant: $S(\rho_v) = S(\rho_G)$; this invariance does not hold for a general nonunitary parity filter. For fermions alone, the von Neumann entropy is $S = -\mathrm{tr}(\Gamma_f \ln\Gamma_f)$ over the full Nambu trace, and the log purity is $\ln\mathrm{tr}\,\rho_G^2 = \tfrac{1}{2}\mathrm{tr}\,\ln[\Gamma_f^2 + (I - \Gamma_f)^2]$. One maximally mixed fermionic mode therefore has $S = \ln 2$ and purity $\mathcal{P} = 1/2$.

## Fields, energy, and time

- **Pure states:** The energy fields $h_\Delta, h_b, h_m, h_f$ follow Shi, Demler & Cirac (2018), and the gauge connection $O = U_S^{-1}\partial U_S$ supplies the moving-frame terms. Reserve $t$ for real time, $\tau$ for variational imaginary-time flow, and $\beta = 1/T$ exclusively for inverse temperature.
- **Thermal states:** The free-energy operator is $F(\rho) = H + T\ln\rho$ and the scalar variational free energy is $f(\rho) = \mathrm{tr}(\rho F) = E - TS$. The unprojected flow obeys $\partial_\tau \rho = -\{F - f, \rho\}$. Always specify whether a reported energy or free energy is total, per site, or shifted by a constant.
- **Projected thermal matrices:** The projected energy matrices $\Omega_{\mathrm{MF}} = \Omega_0 - T\Omega_b$ and $\mathcal{F}_f = \mathcal{H}_f - T\Omega_f$ follow SM37–45 of Shi, Demler & Cirac (2020) and are named `Omega_MF`, `H_f`, and `F_f` in code. Both $\mathcal{H}_f$ and $\mathcal{F}_f$ are $(2N_f, 2N_f)$ Nambu matrices representing projected single-particle fields. The [BCS benchmark](benchmarks/shi_bcs/README.md) defines its reduced Pauli coordinates locally.
- **Model symbols:** The coupling $\lambda_{ln}$ links phonon $l$ to fermion density $n$ and is named `lam` in Python because `lambda` is a reserved keyword. Hopping renormalization involves the difference $w_{l,nm} = \lambda_{ln} - \lambda_{lm}$, whereas pairing involves the sum. Keep the bosonic displacement vector $\Delta_R$ distinct from the superconducting gap $\Delta$, and name the trapped-ion stiffness parameter `beta_trap` to keep it separate from inverse temperature $\beta$. The [Holstein displacement benchmark](benchmarks/holstein/README.md) fixes the sign of $G$ across models.

Any change to mode ordering, normalization, units, or signs modifies the scientific API. Document the change here and add a numerical test checking both conventions before adopting it.
