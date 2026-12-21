r"""A local spin operator flips two plaquette fluxes in the Kitaev honeycomb model."""

import jax
import numpy as np

import gaussianx as ng


def main():
    # Each A site has an x, a y and a z bond to a B site, in that order.
    lat = ng.lattice.Lattice.from_unit_cell(
        [[1, 0], [0.5, np.sqrt(3) / 2]],
        (2, 2),
        basis=[[0, 0], [1 / 3, 1 / 3]],
        bonds=[(0, 1, (-1, 0)), (0, 1, (0, -1)), (0, 1, (0, 0))],
    )
    exchange = np.zeros((3, 3, 3))
    axis = np.arange(3)
    exchange[axis, axis, axis] = [0.6, 0.8, 1.0]
    spins = ng.operator.SpinHamiltonian.from_lattice(lat, exchange=exchange)
    space = ng.fock.SpinFock(lat.n_sites)
    H = ng.fock.to_dense(spins, space)
    X, Y, Z = space.spin_ops(pauli=True)

    # Follow the z,x,y,z,x,y bonds around a hexagon. At each vertex the
    # Pauli operator in W points along the bond leaving the hexagon.
    loop = np.array([[0, 0], [0, 0], [1, 0], [1, -1], [1, -1], [0, -1]])
    local = Z[lat.site_index([0, 0])]
    flipped = []
    for cell in lat.cells:
        a, b, c, d, e, f = lat.site_index((cell + loop) % 2, [0, 1, 0, 1, 0, 1])
        W = X[a] @ Y[b] @ Z[c] @ X[d] @ Y[e] @ Z[f]
        np.testing.assert_array_equal(W @ H, H @ W)
        if np.array_equal(W @ local, -local @ W):
            flipped.append(tuple(cell.tolist()))
    # These are the two hexagons sharing the z bond in cell (0, 0).
    assert set(flipped) == {(0, 0), (1, 1)}
    print("Hexagons whose flux changes under Z at the origin", flipped)


if __name__ == "__main__":
    with jax.enable_x64():
        main()
