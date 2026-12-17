"""Transfer only numeric orbitals to an optional, independent NetKet check.

Run the two commands in separate environments if desired. Neither package
needs to import the other. The signed hopping stencil below is independent
of the Nambu/Slater operator builders in VarGaussX.
"""

from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import tyro
from numpy.testing import assert_allclose


def export(path):
    """Write occupied orbitals for the first 16×4 row, not a pickle or weights."""
    from slater import check, evolve, start

    from vargaussx import operator

    shape = (16, 4)
    H = operator.Hubbard.square(shape, U=8.0)
    y = evolve(H, start(H, shape, 42), 800)
    energy = check(H, y, shape, 0.0)
    np.savez(path, down=y.down, up=y.up, energy=energy)


def verify(path):
    """Evaluate 576 normal-ordered terms in NetKet, no sampling or ED."""
    import netket as nk
    from netket.experimental.vqs import DeterminantVariationalState

    with np.load(path, allow_pickle=False) as data:
        params = {"M_0": jnp.asarray(data["down"]), "M_1": jnp.asarray(data["up"])}
        energy = float(data["energy"])
    hi = nk.hilbert.SpinOrbitalFermions(64, s=0.5, n_fermions_per_spin=(28, 28))
    state = DeterminantVariationalState(
        hi,
        generalized=False,
        restricted=False,
        param_dtype=jnp.float64,
        variables={"params": params},
    )
    terms = {}
    for x, y in np.ndindex(16, 4):
        i = 4 * x + y
        for j in (4 * ((x + 1) % 16) + y, 4 * x + (y + 1) % 4):
            for k in (0, 64):
                terms[f"{i + k}^ {j + k}"] = terms[f"{j + k}^ {i + k}"] = -1.0
        terms[f"{i}^ {i} {i + 64}^ {i + 64}"] = 8.0
    H = nk.operator.FermionOperator2nd(
        hi, terms=list(terms), weights=list(terms.values())
    ).to_normal_order()
    assert len(H.terms) == 576
    result = complex(state.expect(H).mean)
    print(f"E/N = {result / 64:.14g}, |δE| = {abs(result - energy):.2g}")
    assert_allclose(result, energy, atol=1.0e-10, rtol=0.0)


def main(action: Literal["export", "verify"], path: Path, /):
    """Export the orbitals from VarGaussX, or verify their energy in NetKet.

    Args:
        action: Which side of the transfer to run.
        path: NPZ file of the orbitals.
    """
    (export if action == "export" else verify)(path)


if __name__ == "__main__":
    with jax.enable_x64():
        tyro.cli(main)
