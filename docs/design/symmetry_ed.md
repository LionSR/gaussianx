# Symmetry-resolved exact diagonalization

A ground state need not have zero momentum. On the periodic $3\times3$ Hubbard square with hopping $-t<0$, $U=4t$ and $(N_\downarrow,N_\uparrow)=(1,2)$, the lowest total energy is $-8.40724437390322\,t$. It occurs at $(\pm2\pi/3,0)$ and $(0,\pm2\pi/3)$. The scan described below gave 22 QuSpin blocks of total dimension 324. Their combined spectrum agreed with `fock.to_dense` on `FermionFock(18, (1, 2))` to within $4\times10^{-14}t$.

**Proposal.** For Hubbard, Hubbard–Holstein and spinless $t$–$V$, determine the conserved charges and permutation, spin and particle–hole symmetries of the current electronic Hamiltonian. Minimize over a complete decomposition. In non-Gaussian exact diagonalization (NGSED) the electronic minimum at fixed Gaussian phonons is exact up to solver tolerance. The minimization over phonons remains variational.

## Interface and division of work

The only new module, `gaussianx.ed.symmetry`, exposes `plan`. For $L$ sites it returns sector labels, dimensions, cost estimates and lists of `(site_map, q)` pairs. These go to the existing `QuSpinEDBackend`, which scans the sectors, labels spins and reuses matrices. QuSpin builds the bases and operators and applies them. SciPy supplies the eigensolvers.

```python
be = QuSpinEDBackend(L, n_dn, n_up, lattice=lat)  # QuSpinEDConfig(symmetry="auto")
plan = symmetry.plan(H_eff, n_particles=(n_dn, n_up), lattice=lat)
state, moments = be.solve_ground(H_eff, init_state=previous)
result = solve_ngsed_ground(lat, n_up, n_dn, U, omega, g, backend=be,
                            break_symmetry=1e-3, seed=42)
```

The backend calls `plan` internally. `symmetry="off"` keeps only the requested charges. User-specified blocks must pass the same symmetry checks and give a restricted minimum. The same plan serves `quspin_ground_state` for $t$–$V$. Accept a NetKet group as candidate maps or a lattice for geometric labels. Automatic discovery needs `gaussianx[ed,quspin]` with the APIs below, imported lazily. Explicit maps still work with QuSpin alone. Core `fock` and NGSED never import `ed`.

- **[NetKet 3.23.0][nk].** [`nk.graph.Lattice`][lat] supplies `translation_group()`, `point_group()` and `space_group()`. [`SpaceGroup`][sg] computes `little_group(k)`, `one_arm_irreps(k)` and the characters `space_group_irreps(k)` for the star of $k$. For other permutations use [`netket.utils.group.PermutationGroup`][pg] (also `nk.symmetry.group`), `character_table()` and `irrep_matrices()`.
- **NetKet operators.** [`SpinOrbitalFermions`][spins] accepts `n_fermions_per_spin` and `Spin` accepts `total_sz`. [`GraphOperator`][graphop] repeats terms on colored bonds. The signed actions from [`nk.symmetry.canonical_representation`][canon] and [`spin_flip_representation`][flip] give [`Representation.projector`][rep]. Use `NetKetEDBackend` and [`nk.exact.lanczos_ed`][nked] for small checks. The solver still uses vectors of the full constrained dimension and `symmetry_adapted_basis()` forms dense projectors.
- **QuSpin 1.0.1.** The [fermion source][qs] and [`spin_basis_general`][spin] specify one scalar eigenvalue $e^{-2\pi i q/m}$ per generator of order $m$. A consistent simultaneous assignment is a one-dimensional representation of the generated subgroup. There is no matrix irrep argument. [`quspin.tools.block_tools.block_ops`][blocks] evolves across supplied blocks. `basis.get_proj` embeds a block for small checks. Neither selects a complete list.
- **Crystallography.** [spgrep 0.3.8][spg] supplies `get_spacegroup_irreps` for little-group matrices. Bilbao's [REPRES][bilbao] induces full space-group representations. NetKet handles finite lattices and extra graph permutations directly, so neither is a dependency.

## Which symmetries survive?

Use `ed._common.canonicalize_fermion` for `Hubbard` and `OperatorSum`. In NGSED apply it to the new `EffectiveHubbardHamiltonian` after every phonon update. Include fields, diagonal hopping, $U_i$, $V_{ij}$, twists and constants. Nonzero density-dependent `peierls_omega` remains unsupported.

For each monomial count creations minus annihilations for each spin. These changes test $N_\downarrow,N_\uparrow$ separately. Their sum and difference test $N_e,2S_z$. Reject incompatible fixed charges. Convert down-first order once to [`spinful_fermion_basis_general`][basis] with `Nf=(n_up,n_dn)` and `up|down` strings. Use `spinless_fermion_basis_general` with `Nf=n` for $t$–$V$.

**Sites.** Color sites by onsite terms and bonds by coupling tuples. For undirected integer edge colors [`nk.graph.Graph.automorphisms()`][graph] calls [igraph 1.0.0 `Graph.get_isomorphisms_vf2`][ig]. Call igraph directly for vertex colors or directed edges carrying $(t_{ij},V_{ij})$ with complex hopping. [NetworkX 3.7][nx] offers `DiGraphMatcher.isomorphisms_iter()` with node and edge predicates but adds a dependency. Relabel every term under each candidate and compare coefficients including fermionic signs via [`FermionOperator2nd.to_normal_order()`][fer]. Coalesce only roundoff in analytically equal coefficients before coloring. Report the maximum change and require group closure.

**Spin.** Test the spin swap $F$ on the same coefficients. Its simple QuSpin map $i\mapsto-i-1$ preserves fixed counts only at $S_z=0$. Test $\mathrm{SU}(2)$ by normal ordering $[H,S^+]$ with NetKet before restricting the space. Spin-independent hopping, total-density interactions and onsite Hubbard repulsion pass.

**Particle–hole symmetry.** At half filling take signs $\eta_i$ from a bipartite coloring or `PeriodicLattice.sublattice_signs()`. The unitary map $C c_{i\sigma}^\dagger C^{-1}=\eta_i c_{i\sigma}$ requires $t_{ij}=-\eta_i\eta_j t_{ji}$ off diagonal. Under $n_{i\sigma}\mapsto1-n_{i\sigma}$ check all linear terms and constants modulo the fixed charges. Use centered `z` strings, `simple_symm=False` and a negative map on all modes, relabeling sites so QuSpin's $(-1)^j$ matches $\eta$. At unequal counts test $FC$ if $C$ exchanges the sectors.

If a mode permutation $p$ sends $\eta$ to $\zeta\eta$, commuting it past $C$ gives $\det(p)\zeta^{N_e}$. The determinant comes from permuting the filled state $C|0\rangle$. A minus sign pairs sectors. On the half-filled spinless four-site ring, imposing $C$ and one-site translation together gave **eight states instead of six**. There $C$ relates $k$ to $k+\pi$. Keep both momenta. Split both particle–hole parities only when compatible and report any omitted symmetry.

## A complete sector scan

Put NetKet sites in gaussianx order. `PermutationGroup.to_array()` lists preimages. Passing these to QuSpin gives the NetKet phase $e^{-ik\cdot a}$ for active translation by $a$, as checked on a four-site one-particle ring. Remove duplicate maps. For tilted cells use `PeriodicLattice.pos_neighbors` and `q_grid` to identify independent translations and their characters. Set QuSpin’s `block_order` so each subgroup element occurs once as an ordered product of generator powers. Check the product of the orders against the subgroup size.

1. The geometric group of the square torus is the finite quotient $T\rtimes C_{4v}$ of $p4m$. Intersect it with the coupling symmetries. Enumerate **every** character of the surviving translations. At $k$ use only the little group fixing that character, $pk=k$ modulo reciprocal vectors. Thus inversion is a parity only at $2k=0$ modulo reciprocal vectors. Include both spin parities at every eligible $k$.
2. For $C_{4v}$ take all four eigenvalues of the quarter turn $r$. At eigenvalues $\pm1$ also split by a mirror $s$. Retain $+i$ and $-i$ separately. Since $srs^{-1}=r^{-1}$, the mirror exchanges these two rows of the two-dimensional irrep $E$. For $C_{2v}$ use both independent mirrors. For cyclic groups take every character. A trivial stabilizer needs no split. QuSpin warns for noncommuting maps. Require each new generator to preserve the preceding character and verify the resulting blocks.
3. The uniform nearest-neighbor [4 × 4 torus][cube] is the four-cube, with $2^4\cdot 4!=384$ automorphisms versus 128 geometric ones. Extra maps need not normalize $T$. When the couplings permit, use Gray order $00,01,11,10$ on each axis and try the four commuting bit flips of [`nk.graph.Hypercube`][hyper] in place of square translations. A character with $w$ minus signs has stabilizer $S_w\times S_{4-w}$. For $w=2$ split both swaps. For $S_3$ split a three-cycle, adding a swap only at eigenvalue $1$. For $S_4$ first split the Klein group of double transpositions. Its trivial character leaves $S_3$ in the quotient. Each other character leaves one further swap. This gives $2\cdot10+8\cdot4+6\cdot4=76$ spatial rows before discarding empty blocks.

For other residual groups take all characters of a verified abelian subgroup. Every eigenspace splits under restriction, although a block may contain several irreps. Match rows by restricting NetKet characters to the chosen subgroup. Report only unambiguous labels. With $d_b$ the QuSpin `basis.Ns` of block $b$, require

$$
\sum_b d_b=\binom{L}{N_\downarrow}\binom{L}{N_\uparrow}
\quad\text{or}\quad
\sum_b d_b=\binom{L}{N_e}\quad\text{(spinless)}.
$$

Count each momentum and row once, with no further degeneracy factor. On small systems concatenate `get_proj(..., pcon=True)` columns and check unitarity, $HP_b=P_bH_b$, spectra and observables against `fock` in matched order. Skip only empty blocks. Use `eigh` for tiny ones. Report all sectors attaining $E_0=\min_b E_{0,b}$ within energy and residual tolerances, counting degeneracy at the specified charges. For multiplicities within a block, enlarge the independent starting block in [SciPy `lobpcg`][lob] until a gap is resolved. Flag unresolved ties.

## Spin, observables and iteration

For $M=(N_\uparrow-N_\downarrow)/2$ the anticommutation relations give

$$
S^2=M^2+N_e/2-\sum_{ij}
(c^\dagger_{i\uparrow}c_{j\uparrow})(c^\dagger_{j\downarrow}c_{i\downarrow}).
$$

Use QuSpin `+-|+-` with rows `[-1,i,j,j,i]` including $i=j$, plus the scalar. Diagonalize $S^2$ in each degenerate energy space. Accept $S$ only if the residual for $S(S+1)$ is small and spin symmetry holds. Since $F=i^{N_e}e^{-i\pi S_x}$, at $M=0$ its eigenvalue is $(-1)^{N_e/2+S}$. This fixes only the parity of $S$. A singlet is odd for two electrons and even for four.

**Measurements.** A block vector transforms by a character of its block group $B$. In its expectation the phases cancel, so replace $O$ by $|B|^{-1}\sum_{g\in B}U_g O U_g^\dagger$. Average whole products such as $n_i n_j$ and $b_\alpha^\dagger b_\beta$ before restriction. Stream one orbit at a time through [`quantum_LinearOperator`][ql] or reuse an existing matrix. Recover all spin-resolved `MatterMoments` and onsite and bond `PairCorrelations` with orbit multiplicities and complex phases. Use `Op_shift_sector` only for a definite transfer between matching symmetry sets. This replaces the full lift in `_obs_basis_and_vec` and uses $O(d_b)$ working memory beyond matrices and outputs.

**Iteration.** Keep `MatterBackend.solve_ground` unchanged. Return the winning vector and block identity in `matter_state`. Use the bridge's operator strings for one [`quantum_operator`][qo] per resident block, with invariant hopping sums in CSR and density sums in DIA. Complex characters or hoppings require complex matrices. Pass all updated coefficients to [SciPy 1.18.1 `eigsh`][eig] via `H.aslinearoperator(pars)`, `which="SA"`. Include the phonon constant once in the total energy. Reuse `v0` only for identical ordered bases, adding small seeded noise against crossings. Rebuild changed blocks or operator supports. Rescan at every step. If the blocks do not fit together, process one at a time and compare QuSpin [`save_zip` and `load_zip`][zip] with rebuilding.

NGSED uses `mom.one_rdm` and `mom.density_density` to update the phonons. A symmetric start can confine this iteration to symmetric solutions. By default run one extra branch, even on continuation, with a seeded inversion-even anisotropy of relative size $10^{-3}$ in the initial $\lambda_q$, keeping $q=0$ fixed. Set `break_symmetry=0` to opt out. Compare converged, unperturbed total energies after a final electronic scan. This tests rotation breaking. The momentum ansatz enforces translations. To test charge order use `solve_ngsmps_realspace_ground` with a staggered `init_density`.

## Cost and open questions

Estimate dimensions with `Representation.irrep_subspace_dims()` or, for a scalar row $\chi$, $d=|B|^{-1}\sum_{g\in B}\overline{\chi(g)}\,\mathrm{tr}\,U_g$ using [`PermutationOperatorFermion.trace()`][trace]. This trace gave all 22 dimensions in the opening example, from 4 to 18. Budget unsplit dimensions for particle–hole pairs until QuSpin counts them.

Let $b$ be the bytes per entry, 8 for real and 16 for complex double precision. Allow $bd$ bytes per vector, `ncv` vectors plus solver work, $bd$ per diagonal and $(b+i)\,\mathrm{nnz}+i(d+1)$ per CSR matrix with $i$-byte indices. Add $d$ pairs of representatives and normalization factors, and two tables of $2^p$ indices for $p$ prefix bits. Calibrate nonzeros per row, construction peaks and timings on small blocks.

At half filling on $4\times4$ with $U/t=4$, one measured block using translations, inversion and spin flip had 2.6 million states (20.8 MB per real vector) and peaked at 5.9 GB. Setup took about 300 s, the first solve 9 s and a warm solve 3 s.

**Which reductions pay for setup?** On the same hardware, at matching coefficients, thread count and tolerance, compare translations, compatible parities, little groups, cube and particle–hole splits. Record group orders, dimensions, basis and matrix times, cold and warm solves, observables and peak resident memory. For $R$ electronic solves sum setup, one cold and $R-1$ warm solves over all blocks, adding measurements, reloads and rebuilds. Require agreement of energies and multiplicities, then choose the fastest complete scan fitting memory. The main uncertainties are reuse as symmetry changes and the cost of pair measurements.

[nk]: https://github.com/netket/netket/releases/tag/v3.23.0
[lat]: https://netket.readthedocs.io/en/stable/api/_generated/graph/netket.graph.Lattice.html
[sg]: https://netket.readthedocs.io/en/stable/api/_generated/graph/netket.graph.space_group.SpaceGroup.html
[pg]: https://netket.readthedocs.io/en/stable/api/_generated/symmetry/netket.symmetry.group.PermutationGroup.html
[canon]: https://netket.readthedocs.io/en/stable/api/_generated/symmetry/netket.symmetry.canonical_representation.html
[rep]: https://netket.readthedocs.io/en/latest/api/_generated/symmetry/netket.symmetry.Representation.html
[nked]: https://netket.readthedocs.io/en/latest/api/_generated/exact/netket.exact.lanczos_ed.html
[qs]: https://quspin.github.io/QuSpin/modules/quspin/basis/basis_general/fermion.html
[spin]: https://quspin.github.io/QuSpin/generated/quspin.basis.spin_basis_general.html
[blocks]: https://quspin.github.io/QuSpin/generated/quspin.tools.block_tools.block_ops.html
[spg]: https://spglib.github.io/spgrep/api/api_core.html
[bilbao]: https://cryst.ehu.es/rep/repres_doc.html
[graph]: https://netket.readthedocs.io/en/stable/api/_generated/graph/netket.graph.Graph.html
[ig]: https://python.igraph.org/en/1.0.0/api/igraph.GraphBase.html#get_isomorphisms_vf2
[nx]: https://networkx.org/documentation/stable/reference/algorithms/isomorphism.vf2.html
[fer]: https://netket.readthedocs.io/en/stable/api/_generated/operator/netket.operator._fermion2nd.FermionOperator2nd.html
[cube]: https://homes.lorentz.leidenuniv.nl/~jmjvanl/4x4.pdf
[lob]: https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.lobpcg.html
[ql]: https://quspin.github.io/QuSpin/generated/quspin.operators.quantum_LinearOperator.html
[qo]: https://quspin.github.io/QuSpin/generated/quspin.operators.quantum_operator.html
[eig]: https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.eigsh.html
[trace]: https://netket.readthedocs.io/en/stable/api/_generated/operator/netket.operator.permutation.PermutationOperatorFermion.html
[flip]: https://netket.readthedocs.io/en/stable/api/_generated/symmetry/netket.symmetry.spin_flip_representation.html
[graphop]: https://netket.readthedocs.io/en/stable/api/_generated/operator/netket.operator.GraphOperator.html
[spins]: https://netket.readthedocs.io/en/latest/api/_generated/hilbert/netket.hilbert.SpinOrbitalFermions.html
[basis]: https://quspin.github.io/QuSpin/generated/quspin.basis.spinful_fermion_basis_general.html
[hyper]: https://netket.readthedocs.io/en/stable/api/_generated/graph/netket.graph.Hypercube.html
[zip]: https://quspin.github.io/QuSpin/operators.html
