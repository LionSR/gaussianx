"""Calibrated trapped-ion chains of `arXiv:2110.03227`, SM Secs. V.C (transition) and VI.A (dynamics)."""

from __future__ import annotations

from jax import Array

from gaussianx.models.rabi_hubbard import RabiHubbardSystem, rabi_hubbard_ion_chain

# Each entry: (spacings_um, measured_modes_mhz, delta_b_khz, delta_r_khz)
_QPT_EXPERIMENTS: dict[
    int, tuple[tuple[float, ...], tuple[float, ...], float, float]
] = {
    2: (
        (5.262,),
        (2.3995, 2.4577),
        88.0,
        -32.5,
    ),
    6: (
        (5.847, 5.164, 4.990, 5.164, 5.847),
        (2.3527, 2.386, 2.415, 2.439, 2.459, 2.4732),
        171.49,
        -73.54,
    ),
    10: (
        (7.188, 6.071, 5.596, 5.427, 5.250, 5.427, 5.596, 6.071, 7.188),
        (2.3590, 2.378, 2.393, 2.409, 2.423, 2.435, 2.446, 2.455, 2.462, 2.4675),
        152.96,
        -67.94,
    ),
    14: (
        (
            7.585, 6.385, 5.807, 5.477, 5.267, 5.168, 5.119,
            5.168, 5.267, 5.477, 5.807, 6.385, 7.585,
        ),
        (
            2.3582, 2.373, 2.387, 2.400, 2.412, 2.424, 2.434,
            2.444, 2.453, 2.461, 2.468, 2.473, 2.478, 2.4821,
        ),
        179.36,
        -72.40,
    ),
    16: (
        (
            7.764, 6.737, 6.018, 5.644, 5.437, 5.283, 5.195, 5.183,
            5.195, 5.283, 5.437, 5.644, 6.018, 6.737, 7.764,
        ),
        (
            2.3524, 2.365, 2.377, 2.388, 2.399, 2.410, 2.419, 2.428,
            2.437, 2.444, 2.451, 2.457, 2.463, 2.468, 2.471, 2.4744,
        ),
        175.22,
        -72.90,
    ),
}

_DYNAMICS_EXPERIMENTS: dict[
    int, tuple[tuple[float, ...], tuple[float, ...], float, float]
] = {
    2: (
        (5.266,),
        (2.3837, 2.4422),
        31.25,
        -27.25,
    ),
    4: (
        (6.536, 6.113, 6.536),
        (2.4021, 2.4264, 2.4460, 2.4607),
        31.28,
        -27.28,
    ),
    16: (
        (
            7.772, 6.608, 5.993, 5.615, 5.378, 5.251, 5.116, 5.176,
            5.116, 5.251, 5.378, 5.615, 5.993, 6.608, 7.772,
        ),
        (
            2.3442, 2.357, 2.370, 2.381, 2.393, 2.403, 2.413, 2.422,
            2.431, 2.439, 2.446, 2.452, 2.458, 2.463, 2.467, 2.4700,
        ),
        65.0,
        -61.0,
    ),
}


def _calibrated_chain(
    table: dict[int, tuple[tuple[float, ...], tuple[float, ...], float, float]],
    tag: str,
    n_sites: int,
    g: float | Array,
    trap_shift_khz: float,
) -> RabiHubbardSystem:
    if n_sites not in table:
        raise ValueError(f"No calibrated chain of {n_sites} ions; expected one of {sorted(table)}.")
    spacings_um, measured_mhz, delta_b_khz, delta_r_khz = table[n_sites]
    return rabi_hubbard_ion_chain(
        spacings_um,
        max(measured_mhz),
        delta_b_khz,
        delta_r_khz,
        g,
        trap_shift_khz=trap_shift_khz,
        measured_modes_mhz=measured_mhz,
        label=f"{tag}_exp_N{n_sites}",
    )


def rabi_hubbard_qpt_experiment(
    n_sites: int, g: float | Array, *, trap_shift_khz: float = 0.0
) -> RabiHubbardSystem:
    r"""Chain of 2, 6, 10, 14 or 16 ions used for the phase transition (SM Sec. V.C, Fig. 2).

    `g` is in $\mathrm{rad}/\mathrm{ms}$. `trap_shift_khz` shifts every phonon frequency, for
    example by $\pm 0.3$ for the $\pm 300\,\mathrm{Hz}$ band in Fig. 2.
    """
    return _calibrated_chain(_QPT_EXPERIMENTS, "qpt", n_sites, g, trap_shift_khz)


def rabi_hubbard_dynamics_experiment(
    n_sites: int, g: float | Array, *, trap_shift_khz: float = 0.0
) -> RabiHubbardSystem:
    r"""Chain of 2, 4 or 16 ions used for the quench dynamics (SM Sec. VI.A, Fig. 3).

    The collective modes $\delta_k$ have both signs and $\omega_0 = 2\pi\times 2\,\mathrm{kHz}$.
    `g` is in $\mathrm{rad}/\mathrm{ms}$.
    """
    return _calibrated_chain(_DYNAMICS_EXPERIMENTS, "dyn", n_sites, g, trap_shift_khz)
