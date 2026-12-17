# gaussianx notation

**The equations define the API.** Use the same symbols in derivations, docstrings, examples and tests. The identifiers below are the naming convention for the package, not a list of implemented functions. Preserve case: write the array $\Gamma_f$ as `Gamma_f`, not as a bare correlation matrix whose basis must be inferred. Give public operations descriptive Python names. Define any local reduction at its point of use.

| Authority | Use it for |
|---|---|
| [Shi, Demler & Cirac, 1707.05902](https://arxiv.org/abs/1707.05902v1), Eqs. (19)–(31), (34)–(40), App. E | Canonical operators, Gaussian states, the families $U_S$, pure imaginary and real time |
| [Shi, Demler & Cirac, 1912.11907](https://arxiv.org/abs/1912.11907), Eqs. (3)–(10), SM2, SM5 | Thermal states, purification, entropy, free-energy flow |
| [Knörzer, Shi, Demler & Cirac, 2108.13730](https://arxiv.org/abs/2108.13730v2), S12–S43 | Ion coordinates, ordered strings and spin–phonon observables |

## Same operation, same name

This is the notation shared with FeedforwardTNS. Read each row left to right. Matrix arguments have trailing mode axes, and the same leading batch axes survive in the result. A scalar per mode is **not** a total over the doubled basis.

| Operation | Bosons | Fermions |
|---|---|---|
| Dimensionless generator → covariance | `Gamma_b = bosons.thermal_covariance(Omega_b)` | `Gamma_f = fermions.thermal_covariance(Omega_f)` |
| Entropy per independent mode | `bosons.mode_entropy(D_b)` | `fermions.mode_entropy(E_f)` |
| Total von Neumann entropy $S$ | `bosons.entropy(Gamma_b)` | `fermions.entropy(Gamma_f)` |
| Log purity $\ln\mathcal P$ | `bosons.log_purity(Gamma_b)` | `fermions.log_purity(Gamma_f)` |
| Real-time covariance derivative | `bosons.real_time_rhs(Gamma_b, h_b)` | `fermions.real_time_rhs(Gamma_f, h_f)` |
| Imaginary time, pure state | `bosons.imaginary_time_rhs(Gamma_b, h_b)` | `fermions.imaginary_time_rhs(Gamma_f, h_f)` |
| Fixed temperature | `bosons.imaginary_time_rhs(Gamma_b, Omega_MF)` | `fermions.imaginary_time_rhs(Gamma_f, F_f)` |

Use the paper's $D_b$ and $E_f$ for the dimensionless normal-mode energies of $\Omega_b$ and $\Omega_f$. Supply one entry per oscillator or one representative per Nambu pair to `mode_entropy` when summing. The pure fields $h_b,h_f$ and thermal fields $\Omega_{\mathrm{MF}},\mathcal F_f$ have energy units. The covariance derivatives here are for a fixed frame. In a moving frame the connection must be included separately.

For shared results use $\mathcal P=\operatorname{tr}\rho^2$ and $S_2=-\ln\mathcal P$ in nats. The spin VMC estimator `state.entropy()` estimates $S_2$ and $\mathcal P$, **not** the Gaussian $S$. Use $\tilde\rho=\Psi\Psi^\dagger$ for an unnormalized spin kernel, not $R$ (quadratures) or $K$ (Gaussian generator). For spinful modes, group all down orbitals then all up orbitals in $c$; only then form the doubled vector $C$. A replica pair $(s,s')$ is not Nambu doubling.

## Operators and basis

Use $\hbar=k_B=1$. $N_b$ and $N_f$ count modes, **not** doubled components. In a spinful example each spin orbital is a mode. Batch axes precede the mode axes. All doubled vectors are **blocked**: all first components followed by all second components. Define

$$
B=\begin{pmatrix}b\\b^\dagger\end{pmatrix},\qquad
C=\begin{pmatrix}c\\c^\dagger\end{pmatrix},\qquad
W_\alpha=\begin{pmatrix}I&I\\-iI&iI\end{pmatrix},\quad\alpha\in\{b,m\}
$$

with the identity sized to the corresponding sector. Neither change of basis is divided by $\sqrt 2$; $W_m^\dagger W_m=2I$. The thermal paper's $W$ is $W_m$ in this convention.

$$
R=W_bB=\begin{pmatrix}x\\p\end{pmatrix},\qquad
A=W_mC=\begin{pmatrix}a_1\\a_2\end{pmatrix},\qquad
\sigma=\begin{pmatrix}0&I\\-I&0\end{pmatrix}.
$$

Thus $x=b+b^\dagger$, $p=i(b^\dagger-b)$, $a_1=c+c^\dagger$, $a_2=i(c^\dagger-c)$, $[R_i,R_j]=2i\sigma_{ij}$ and $\{A_i,A_j\}=2\delta_{ij}$. In blocked order $\Sigma^y=-i\sigma=\sigma^y\otimes I$. The alternative $I\otimes\sigma^y$ acts on **interleaved** components. Permute both matrix axes when translating; a single-mode check cannot detect the difference.

## Gaussian reference

All averages in this section are in the Gaussian reference, not the transformed physical state. Write $\tilde R=R-\Delta_R$ (called $\delta R$ in the pure-state paper).

| Quantity | Code | Definition | Trailing shape |
|---|---|---|---|
| $\Delta_R$ | `Delta_R` | $\langle R\rangle_G$ | $(2N_b,)$ |
| $\Gamma_b$ | `Gamma_b` | $\langle\{\tilde R,\tilde R^T\}\rangle_G/2$ | $(2N_b,2N_b)$ |
| $\Gamma_m$ | `Gamma_m` | $i\langle[A,A^T]\rangle_G/2$ | $(2N_f,2N_f)$ |
| $\Gamma_f$ | `Gamma_f` | $\langle CC^\dagger\rangle_G$ | $(2N_f,2N_f)$ |

Keep one independent fermionic covariance. The other representation follows from Eq. (29):

$$
\Gamma_f=\tfrac12 I-\tfrac i4 W_m^\dagger\Gamma_m W_m,
\qquad \Gamma_m=i(W_m\Gamma_f W_m^\dagger-I).
$$

The upper normal block is $\langle c_i c_j^\dagger\rangle_G$; the lower normal block is $\langle c_i^\dagger c_j\rangle_G$. Vacuum means $\Delta_R=0$, $\Gamma_b=I$, $\Gamma_m=-\sigma$, $\Gamma_f=\operatorname{diag}(I,0)$. Pure Gaussian states satisfy $\Gamma_b\sigma\Gamma_b=\sigma$ and $\Gamma_m^2=-I$. Do not impose purity on a thermal physical block. Convert other conventions at the import boundary only.

## Pure, thermal and transformed states

Use $|\Psi_{\mathrm{GS}}\rangle=U_{\mathrm{GS}}|0\rangle$ and $|\Psi_{\mathrm{NGS}}\rangle=U_S|\Psi_{\mathrm{GS}}\rangle$ for the pure-state formalism. For thermal states use

$$
\rho_G=Z^{-1}e^{-K},\qquad
K=\tfrac14\tilde R^T\Omega_b\tilde R+\tfrac i4 A^T\Omega_m A
 =\tfrac14\tilde R^T\Omega_b\tilde R+\tfrac12 C^\dagger\Omega_f C.
$$

The dimensionless generators `Omega_b`, `Omega_m`, `Omega_f` differ from the energy matrices. In particular $\Omega_f=iW_m^\dagger\Omega_m W_m/2$ and $\Gamma_f=(I+e^{-\Omega_f})^{-1}$. These are matrix functions. For one mode of energy $\epsilon>0$, $\Omega_f=\operatorname{diag}(\beta\epsilon,-\beta\epsilon)$ gives occupation $1/(1+e^{\beta\epsilon})$. For one harmonic oscillator, $\Omega_b=\beta\omega I$ gives $\Gamma_b=\coth(\beta\omega/2)I$.

$$
\rho_v(\xi)=U(\xi_u)\rho_G(\xi_g)U(\xi_u)^\dagger,\qquad
|\Psi_v(\xi)\rangle=[U(\xi_u)\otimes I]|\Psi_G(\xi_g)\rangle.
$$

Here $|\Psi_G\rangle$ purifies $\rho_G$. For a unitary $U$, $S(\rho_v)=S(\rho_G)$; this does not apply to a general nonunitary parity filter. For fermions alone $S=-\operatorname{tr}(\Gamma_f\ln\Gamma_f)$ with the full Nambu trace. In contrast, $\ln\operatorname{tr}\rho_G^2=\tfrac12\operatorname{tr}\ln[\Gamma_f^2+(I-\Gamma_f)^2]$. One maximally mixed fermionic mode has entropy $\ln2$ and purity $1/2$.

## Fields, energy and time

- **Pure states:** $h_\Delta,h_b,h_m,h_f$ are the energy fields of the 2017 paper. $O=U_S^{-1}\partial U_S$ supplies the moving-frame terms. Use $t$ for real time and $\tau$ for the variational flow; $\beta=1/T$ is neither.
- **Thermal states:** $F(\rho)=H+T\ln\rho$ is an operator, $f(\rho)=\operatorname{tr}(\rho F)=E-TS$ a scalar. The unprojected flow is $\partial_\tau\rho=-\{F-f,\rho\}$. State whether a reported value is total, per site, or shifted.
- **Projected thermal matrices:** $\Omega_{\mathrm{MF}}=\Omega_0-T\Omega_b$ and $\mathcal F_f=\mathcal H_f-T\Omega_f$ are energy matrices (SM37–45). Use `Omega_MF`, `H_f`, `F_f`. Neither $\mathcal F_f$ nor $\mathcal H_f$ is the many-body operator. The [BCS benchmark](benchmarks/shi_bcs/README.md) defines its reduced Pauli coordinates locally.
- **Model symbols:** $\lambda_{ln}$ couples phonon $l$ to density $n$; use `lam` because lambda is reserved in Python. Hopping has $w_{l,nm}=\lambda_{ln}-\lambda_{lm}$; pairing uses the sum. Keep $\Delta_R$ distinct from the fermionic gap $\Delta$. Write the ion stiffness parameter as `beta_trap`, never as inverse temperature. The [displacement example](benchmarks/holstein/README.md) fixes the sign of $G$ across models.

A change to ordering, normalization, units, or sign is a change to the scientific API. Document it here and include a small numerical example testing both conventions before adopting it.
