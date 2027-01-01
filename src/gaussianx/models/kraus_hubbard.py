r"""Hubbard models of the Gaussian and quartet calculations of Kraus and Cirac.

- Kraus and Cirac, New J. Phys. 12, 113004 (2010), arXiv:1005.5284: generalized Hartree–Fock states
  of the square lattice, also in a harmonic trap (`trapped_hubbard`), and their spin correlations.
- Kraus, Lewenstein and Cirac, Phys. Rev. A 88, 022335 (2013), arXiv:1305.4577: states of paired pairs
  (`vqs.QuartetGaussian`). `quartet_alternating_step` is one step of their descent. The paper scripts otherwise
  minimize with `minimizers.minimize`.

Gibbs states, ramps and mean-field starts are in `hubbard_equilibrium`, `hubbard_evolution` and
`hubbard_fgs`.
"""

from __future__ import annotations

from copy import replace

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..gaussian import fermions
from ..operator.hubbard import Hubbard
from ..vqs.gaussian import FermionGaussian
from ..vqs.quartet import CollinearGeminals, QuartetGaussian


def harmonic_trap(shape: tuple[int, int]) -> Array:
    r"""Return the squared distance of every site from the centre of the lattice, the trap of unit strength."""
    x, y = (jnp.arange(L) - (L - 1) / 2 for L in shape)
    return (x[:, None] ** 2 + y**2).ravel()


def trapped_hubbard(shape: tuple[int, int], u: float, trap: float) -> Hubbard:
    r"""Return the square Hubbard model of arXiv:1005.5284 in a trap of strength $V_t$, Eqs. (30) and (31).

    $$
    H = -\sum_{\langle xy\rangle\sigma} (c^\dagger_{x\sigma} c_{y\sigma} + \mathrm{h.c.})
        + u \sum_x n_{x\uparrow} n_{x\downarrow} + V_t \sum_x |x - x_0|^2 n_x
    $$

    has open boundaries and the centre $x_0$ of the lattice. The uniform system, $V_t = 0$, is periodic.
    """
    return Hubbard.square(shape, U=u, pbc=trap == 0.0).with_potential(trap * harmonic_trap(shape))


def rotate_spin_axis(state: FermionGaussian | QuartetGaussian, theta: float | Array):
    r"""Rotate every spin by `theta` about the $y$ axis, which tilts an axis along $z$ towards $x$.

    The modes are ordered as (all down, all up). The energy of the Hubbard model does not change.
    """
    c, s = jnp.cos(theta / 2), jnp.sin(theta / 2)
    return state.rotate(jnp.kron(jnp.array([[c, s], [-s, c]]), jnp.eye(state.n_modes // 2)))


def spin_correlations(state: FermionGaussian, shape: tuple[int, int]) -> tuple[Array, Array, Array]:
    r"""Return the spin correlations on a periodic lattice, averaged over all origins $x$.

    With $m_x = n_{x\uparrow} - n_{x\downarrow}$ these are $C(y) = \langle m_x m_{x+y} \rangle$,
    $A(y) = \langle n_{x\uparrow} n_{x+y\downarrow} \rangle$ and the structure factor
    $S(k) = \sum_y e^{-ik\cdot y} C(y)$. `QuartetGaussian.spin_correlations_from_origin` returns the same
    three arrays for a single origin.
    """
    n, D = fermions.density_correlations(state.Gamma_f)
    cells = np.indices(shape).reshape(2, -1)
    shifted = np.ravel_multi_index(cells[:, :, None] + cells[:, None, :], shape, mode="wrap")
    V = len(shifted)
    pairs = (D + jnp.outer(n, n)).reshape(2, V, 2, V)
    # The selected pairs have the axes x, y and the spins of the sites x and x + y.
    mean = pairs[:, np.arange(V)[:, None], :, shifted].mean(axis=0)
    signs = jnp.array([-1.0, 1.0])
    C = (mean @ signs @ signs).reshape(shape)
    return C, mean[:, 1, 0].reshape(shape), jnp.fft.fft2(C).real


@jax.jit
def quartet_alternating_step(
    H: Hubbard, state: QuartetGaussian | CollinearGeminals, frame_step: Array, angle_step: Array
) -> tuple[QuartetGaussian | CollinearGeminals, Array]:
    r"""One frame step at fixed angles followed by an angle step at the new frame.

    This implements the alternating descent of arXiv:1305.4577, Eq. (83)
    and Appendix C, with the Frobenius metric for the orthogonal matrix
    and the Euclidean metric for the angles. For $g=\partial E/\partial O$
    the projected negative gradient is $A O$ with
    $A=(O g^T-g O^T)/2$. The Cayley map has the same first derivative
    as $\exp(h A)$ at $h=0$. The angle step uses $\partial_\beta E$
    evaluated *after* the Cayley map.

    Return the final state and the intermediate energy after the frame
    step. Both step lengths are prescribed. Check both changes of energy
    when using finite steps. The paper does not give the step lengths.
    """
    tangent = state.riemannian_grad(jax.grad(H.energy)(state))
    rotated = state.retract_step(replace(tangent, beta=jnp.zeros_like(state.beta)), -frame_step)

    def energy(beta):
        return H.energy(replace(rotated, beta=beta))

    value, slope = jax.value_and_grad(energy)(rotated.beta)
    return replace(rotated, beta=rotated.beta - angle_step * slope), value


__all__ = ["harmonic_trap", "quartet_alternating_step", "rotate_spin_axis", "spin_correlations", "trapped_hubbard"]
