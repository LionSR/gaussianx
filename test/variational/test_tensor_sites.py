"""Local operators and Givens circuits of `gaussianx.tn`, which need no `quimb`."""

import sys

import jax.numpy as jnp
import numpy as np
import pytest

from gaussianx.tn import (
    BosonSite,
    LocalSite,
    SpinfulFermionSite,
    SpinlessFermionSite,
    SpinSite,
    correlation_matrix_to_givens_circuit,
)


@pytest.fixture(autouse=True)
def _quimb_blocked(monkeypatch):
    """Make `import quimb` raise during each test, whether or not an earlier test loaded it."""
    monkeypatch.setitem(sys.modules, "quimb", None)


def _commutator(a, b):
    return a @ b - b @ a


def _anticommutator(a, b):
    return a @ b + b @ a


def test_fermion_sites():
    electrons = SpinfulFermionSite()
    assert isinstance(electrons, LocalSite) and electrons.dim == 4 and electrons.fermionic
    for spin in ("up", "dn"):
        c, c_dag = electrons.op(f"c_{spin}"), electrons.op(f"c_{spin}_dag")
        np.testing.assert_allclose(_anticommutator(c, c_dag), electrons.op("I"), atol=1e-14)
    np.testing.assert_allclose(_anticommutator(electrons.op("c_up"), electrons.op("c_dn_dag")), 0.0, atol=1e-14)
    np.testing.assert_allclose(
        _commutator(electrons.op("Sx"), electrons.op("Sy")), 1j * electrons.op("Sz"), atol=1e-14
    )

    spinless = SpinlessFermionSite()
    assert isinstance(spinless, LocalSite) and spinless.dim == 2 and spinless.fermionic
    np.testing.assert_allclose(_anticommutator(spinless.op("c"), spinless.op("c_dag")), spinless.op("I"), atol=1e-14)


def test_boson_site_has_canonical_commutators_below_the_cutoff():
    bosons = BosonSite(cutoff=4)
    assert isinstance(bosons, LocalSite) and bosons.dim == 5 and not bosons.fermionic
    number = _commutator(bosons.op("a"), bosons.op("a_dag"))
    quadratures = _commutator(bosons.op("x"), bosons.op("p"))
    np.testing.assert_allclose(number[:4, :4], jnp.eye(4), atol=1e-14)
    np.testing.assert_allclose(quadratures[:4, :4], 2j * jnp.eye(4), atol=1e-14)


@pytest.mark.parametrize("spin, pauli", [(0.5, True), (0.5, False), (1.0, False)])
def test_spin_sites(spin, pauli):
    site = SpinSite(spin, pauli=pauli)
    assert isinstance(site, LocalSite) and site.dim == 2 * spin + 1
    expected = (2j if pauli else 1j) * site.op("Sz")
    np.testing.assert_allclose(_commutator(site.op("Sx"), site.op("Sy")), expected, atol=1e-14)


@pytest.mark.parametrize("is_complex", [False, True])
def test_givens_circuit_rebuilds_the_correlation_matrix(is_complex):
    """The gates of the Fishman-White circuit rotate a product state of three fermions into the Slater state."""
    rng = np.random.default_rng(2026)
    L, n_fermions = 6, 3
    raw = rng.normal(size=(L, L)) + (1j * rng.normal(size=(L, L)) if is_complex else 0.0)
    orbitals = np.linalg.eigh(raw + raw.conj().T)[1][:, :n_fermions]
    correlations = orbitals.conj() @ orbitals.T
    occupied, gates = correlation_matrix_to_givens_circuit(correlations, tol=1e-12)
    assert sum(occupied) == n_fermions
    assert is_complex or all(gate.is_real() for gate in gates)
    rotation = np.eye(L, dtype=raw.dtype)
    for gate in gates:
        pair = slice(gate.site, gate.site + 2)
        rotation[:, pair] = rotation[:, pair] @ gate.matrix_2x2(force_complex=is_complex)
    np.testing.assert_allclose((rotation * occupied) @ rotation.conj().T, correlations.conj(), atol=1e-12)
