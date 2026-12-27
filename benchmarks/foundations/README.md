# Gaussian Foundations (`2010.15518`, `2409.11628`, `1707.05902` $U_3$) & Two-Impurity Kondo Joint Experiment (`§4`)

Covers three theoretical foundation papers and the cross-paper §4 joint experiment of `gaussianx`'s 23-paper deterministic program:
- **Hackl & Bianchi**, *Bosonic and Fermionic Gaussian States from Kähler Structures* ([`arXiv:2010.15518`](https://arxiv.org/abs/2010.15518))
- **Guaita, Hackl & Quella**, *Representation theory of Gaussian unitary transformations for bosonic and fermionic systems* ([`arXiv:2409.11628`](https://arxiv.org/abs/2409.11628))
- **Shi, Demler & Cirac**, *Variational study of fermionic and bosonic systems with non-Gaussian states: Theory and applications* ([`arXiv:1707.05902`](https://arxiv.org/abs/1707.05902), $U_3$ parity-filter family)
- **Cross-paper §4 joint experiment** combining **Sala et al.** ([`arXiv:1805.05190`](https://arxiv.org/abs/1805.05190), `TwoSpinParityDecoupling`) with normal 1D and attractive superconducting Kondo baths (**Ashida et al.** [`1801.05825`](https://arxiv.org/abs/1801.05825), **Wei et al.** [`2501.05562`](https://arxiv.org/abs/2501.05562)).

- **Foundations precision:** Kähler Schmidt duality (a self-consistency check: $S_A$ and $S_B$ use the same routines on complementary blocks, no Fock ED) holds to $9.2\times 10^{-13}$ (boson) and $3.9\times 10^{-14}$ (fermion) in the committed `fig1_kahler_bipartition.csv`; continuous `Mp(2N)` and `Spin(2N)` $2\pi$ lifts yield exact phase sign `-1.000000000000` (max ED error $\le 6.2\times 10^{-15}$); $U_3$ parity-filter expectations match ED to $6.2\times 10^{-15}$.
- **Two-impurity Kondo (§4):** Verifies the exact total-singlet sum rule $\Sigma_1(R) = -3/4$ within $1.3\times 10^{-3}\text{–}8.0\times 10^{-3}$ (normal) and $8.9\times 10^{-5}\text{–}1.88\times 10^{-3}$ (SC) in the committed $L=60$, $R=1\dots 16$ run (`fig2_two_impurity_kondo_R.csv`), resolving the YSR unscreened-singlet to screened crossover and self-consistent $\pi$-phase pairing domain wall.

[Reproduction script](reproduce_foundations_and_joint.py) · [Layer-0 module (`gaussian/metaplectic.py`)](../../src/gaussianx/gaussian/metaplectic.py) · [Unit tests (`test_foundations.py`)](../../test/variational/test_foundations.py)

## Running the benchmarks

From the repository root with `.[test,benchmarks]` installed:

~~~sh
# 1. Fast unit tests & Layer-0 AST DAG guard (< 11 s)
JAX_PLATFORMS=cpu .venv/bin/pytest -q test/variational/test_foundations.py test/variational/test_library_contracts.py

# 2. Local default run (Fig. 1 foundations + Fig. 2 Two-Impurity Kondo at L = 20, ~96 s on Apple Silicon CPU)
JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/foundations/reproduce_foundations_and_joint.py

# 3. Full-scale CPU run (L = 60, R = 1..16)
JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/foundations/reproduce_foundations_and_joint.py --L-kondo 60 --outdir benchmarks/foundations

# 4. Re-render both PDFs and the website copy of Fig. 2 from saved CSVs (~2 s)
JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/foundations/reproduce_foundations_and_joint.py --plot-only

# 5. Reproduce all three numerical figures of arXiv:2409.11628 (Figs. 4, 6, 8, ~60 s)
JAX_PLATFORMS=cpu .venv/bin/python -B benchmarks/foundations/reproduce_2409_figs.py
~~~

Tested under scoped `with jax.enable_x64():` with JAX (CPU), NumPy, and Matplotlib using `gaussianx.plotting.style()` and `gaussianx.plotting.savefig()`.

## Outputs & Verified Quantitative Benchmarks

| Artifact | CSV Data | Scope & verified precision |
|---|---|---|
| [fig1_kahler_metaplectic_u3.pdf](fig1_kahler_metaplectic_u3.pdf) | [fig1_kahler_bipartition.csv](fig1_kahler_bipartition.csv), [fig1_metaplectic_rotation.csv](fig1_metaplectic_rotation.csv), [fig1_metaplectic_fringe.csv](fig1_metaplectic_fringe.csv), [fig1_u3_parity_filter.csv](fig1_u3_parity_filter.csv) | **(a) `2010.15518`:** Driven 8-mode bosonic & paired fermionic unequal bipartitions ($\vert A\vert=3, \vert B\vert=5$): largest difference between $A$ and $B$ over entropies and Schmidt weights $9.2\times 10^{-13}$ (boson), $3.9\times 10^{-14}$ (fermion) in the committed CSV. Both sides use the same restriction and spectrum routines; this is a self-consistency check without Fock ED. **(b) `2409.11628`:** Continuous $\theta \in [0, 4\pi]$ rotation of squeezed/displaced boson ($H = n + \tfrac{1}{2}$) & paired 2-mode fermion ($H = n_0 - \tfrac{1}{2}$): at $\theta = 2\pi$, $\Delta\Gamma_b = 1.1\times 10^{-15}$ while $\langle\psi_0\vert \psi_{2\pi}\rangle = -1.000000000000$ for both; max ED error $6.2\times 10^{-15}$ (boson), $8.9\times 10^{-16}$ (fermion), $6.7\times 10^{-16}$ (two-path interference fringe). **(c) `1707.05902` $U_3$:** $U_3(\alpha) = \cosh\alpha + \sinh\alpha\thinspace P$ superposition norm ratio, $\langle\hat n\rangle$, $\langle x^2\rangle$, and parity-odd $\langle x\rangle$ across odd-to-even cat limits: max ED error $6.2\times 10^{-15}$ ($\langle P\rangle_G = +0.515162$). |
| [fig2_two_impurity_kondo_joint.pdf](fig2_two_impurity_kondo_joint.pdf) | [fig2_two_impurity_kondo_R.csv](fig2_two_impurity_kondo_R.csv), [fig2_two_impurity_kondo_profiles.csv](fig2_two_impurity_kondo_profiles.csv) | **§4 Cross-Paper Joint Experiment (committed files: $L=60$, $R=1\dots 16$):** Two spin-1/2 Kondo impurities in a normal 1D metal ($U=0$; $J=1.4, 2.0$) and an attractive superconducting bath ($U=2.0$; $J=1.4 < J_c^{\mathrm{YSR}}$ vs $J=2.6 > J_c^{\mathrm{YSR}}$). Verifies exact total-singlet redistribution $\Sigma_1(R) = \langle\mathbf{S}_1\cdot\mathbf{S}_2\rangle + \sum_j\langle\mathbf{S}_1\cdot\mathbf{s}_j\rangle = -\tfrac{3}{4}$ to $1.3\times 10^{-3}$ to $8.0\times 10^{-3}$ (normal) and $8.9\times 10^{-5}$ to $1.88\times 10^{-3}$ (superconducting). |

## Algorithmic & Physical Highlights

1. **Branch-cut-free Layer-0 `Mp(2N)` & `Spin(2N)` lifts (`src/gaussianx/gaussian/metaplectic.py`):**
   - **Bosons (`H(2N) ⋊ Mp(2N)`):** Combines a closed-form $(2N+2)\times(2N+2)$ scaled affine exponential (exact for elliptic, hyperbolic, singular, and nilpotent generators without large-norm Padé loss) with exact repeated squaring under the Siegel–Cayley cocycle $\det(I - Z_1 Z_2^\ast) = \det(I + Z_1)\det(\tfrac{1}{2}(S_1 + S_2^\ast))\det(I + Z_2^\ast)$ evaluated via sibling `overlap.continuous_logdet` (zero `eigvals`, zero branch cuts).
   - **Fermions (`Spin(2N)`):** Uses `majorana_schur_decomposition` (including exact maximally mixed zero modes) for the exact spectral lift (`2409.11628`, Result 3b) and evaluates the fermionic cocycle $e^{i\eta(M_1,M_2)/2}$ through Robledo's global polynomial Pfaffian $(-1)^{N(N+1)/2}\mathrm{Pf}\pmatrix{X & -I \cr I & -Y}$ via sibling `pfaffian.pf`, avoiding negative-real-eigenvalue splitting issues while routing automatically around the measure-zero quasi-boundary $\det(C_M) = 0$ (Proposition 4).
2. **Establishing the two symmetries afresh for normal & paired baths (§4 Two-Impurity Kondo):**
   - The `1805.05190` LGT parity operator $e^{i\pi N_\uparrow}$ anticommutes with $s$-wave singlet pairing $c_{j\uparrow}^\dagger c_{j\downarrow}^\dagger$. Replacing it by the globally $\mathrm{SU}(2)$-invariant bath $\pi$-rotations $R_\alpha = \exp(i\pi S_{\mathrm{bath}}^\alpha)$ ($\alpha \in \lbrace x,y,z\rbrace$) yields commuting Hermitian involutions ($R_\alpha^2 = I$, $R_z R_x = R_y$) on the entire even-fermion-number subspace that commute with **both** normal hopping and $s$-wave BCS pairing.
   - Under `TwoSpinParityDecoupling(s1_x=-1, s2_z=-1)`, the $(s_1, s_2) = (-1, -1)$ sector excludes the entire $S_{\mathrm{tot}} = 1$ triplet manifold and recovers $\langle\mathbf{S}_1\cdot\mathbf{S}_2\rangle = -\tfrac{1}{4}\langle R_x + R_y + R_z\rangle$ and $\langle\mathbf{S}_1\cdot\mathbf{s}_j\rangle = \tfrac{1}{2}\langle -s_j^x + i R_z s_j^y + R_z s_j^z\rangle$ directly via root-free `fermion_twist.fermion_twisted_2pt`.
   - **Physics across $R$ ($U = 2.0$ attractive SC bath):**
     - Below the YSR transition ($J = 1.4 < J_c^{\mathrm{YSR}} \approx 1.91$), the pairing gap suppresses individual Kondo screening and locks the impurities into an unscreened singlet ($\langle\mathbf{S}_1\cdot\mathbf{S}_2\rangle \approx -0.64$ to $-0.70$, $\sum_j\langle\mathbf{S}_1\cdot\mathbf{s}_j\rangle \approx -0.05$ to $-0.11$).
     - Above $J_c^{\mathrm{YSR}}$ ($J = 2.6$), YSR bound states screen each impurity independently over the superconducting coherence length ($\langle\mathbf{S}_1\cdot\mathbf{S}_2\rangle: -0.233 \to -0.005$, $\sum_j\langle\mathbf{S}_1\cdot\mathbf{s}_j\rangle: -0.517 \to -0.745$), inducing a self-consistent $\pi$-phase pairing domain wall ($\Delta_j < 0$ between $j_1$ and $j_2$, $\Delta_j > 0$ outside) while preserving $\Sigma_1(R) = -3/4$ across all separations.
