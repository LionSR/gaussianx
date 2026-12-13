# A two-site Lang–Firsov calculation

[Run the example](bond.py) for one electron in a bonding orbital with zero boson first moments. The two independent thermal oscillators have $\omega=1.25$, $g=0.63$, $T=0.5$ and hopping $-t=-1$. Only the oscillator reference is thermal. This is a fixed trial state, not the interacting thermal equilibrium.

For $[x_i,p_j]=2i\delta_{ij}$ and $U_S=\exp(i p^T\lambda n)$, the displacement is $U_S^\dagger x U_S=x-2\lambda n$. Write the potential as $x^TK_xx/4+x^TB_xn$. Its transformed linear and density coefficients are

$$
G=B_x-K_x\lambda,\qquad
V=2(\lambda^T K_x\lambda-\lambda^TB_x-B_x^T\lambda),
$$

with induced energy $n^TVn/2$. For ordinary Holstein, $K_x=\omega I$, $B_x=gI$, and $\lambda=(g/\omega)I$ cancels $G$. For the ion convention of [Knörzer et al., S15–S31](https://arxiv.org/abs/2108.13730), $B_x=-2\bar F_z I$ and the paper's residual has the **opposite** sign from $G$ above.

After subtracting the free oscillator energy, the predicted result is

$$
E=-t\exp[-(g/\omega)^2\coth(\omega/2T)]-g^2/\omega=-1.0587479987.
$$

Rescaling $\bar x=x/\sqrt{\omega}$ and $\bar p=\sqrt{\omega}p$ leaves both this energy and the hopping dressing $0.7412279987$ invariant. This checks a change of coordinates only, not equivalence to the full trapped-ion Hamiltonian with long-range parity strings.
