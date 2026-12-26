r"""Figures 5 and 7–17 and Table I of J. E. Bourassa et al., `arXiv:2103.05530`, PRX Quantum 2, 040315 (2021).

The Wigner function of a bosonic qubit is a sum of Gaussians (`gaussianx.vqs.WignerGaussianSum`). Beam splitters,
lossy gates and homodyne measurements act on cat states, number states and Gottesman–Kitaev–Preskill (GKP) states.
Figs. 7 and 8 repeat two circuits in a Fock space with at most 49 photons per mode.

Run from the repository root::

    python benchmarks/lcgs_boson/reproduce_2103_05530.py                   # less than a minute
    python benchmarks/lcgs_boson/reproduce_2103_05530.py --stage collect   # `data_2103/` and the figures

`--cluster` takes 1,500 instead of 500 samples for Figs. 14, 16 and 17 and a finer grid for Fig. 14, also in
`--stage collect`. `--stage plot` only draws the figures (`figures_2103.py`).
"""

import json
import math
from argparse import ArgumentParser
from functools import partial
from pathlib import Path
from time import perf_counter

import figures_2103
import jax
import jax.numpy as jnp
import numpy as np
import qutip
import xarray as xr
from scipy.linalg import expm
from scipy.special import eval_hermite, factorial

from gaussianx import plotting
from gaussianx.experiment import Config, Run, finished, read_arrays, sweep_cli, write_arrays
from gaussianx.gaussian import wigner
from gaussianx.models import bosonic_codes
from gaussianx.vqs import WignerGaussianSum

HERE = Path(__file__).parent
DATA = HERE / "data_2103"
ASSETS = HERE.parents[1] / "docs" / "assets" / "benchmarks" / "bourassa_2021_bosonic"
SPACING = math.sqrt(math.pi)  # distance between the bins of a GKP qubit, for hbar = 1


# --- States ---


def squeezing(db: float) -> float:
    r"""Squeezing parameter $r$ of `db` decibels, $10 \log_{10} e^{2r}$."""
    return db * math.log(10.0) / 20.0


def squeezed_vacuum(r: float, quadrature: str) -> WignerGaussianSum:
    r"""Vacuum in which the variance of the `quadrature` is smaller by $e^{-2r}$."""
    covariance = wigner.squeezed_covariance_blocks(r, 0.0 if quadrature == "q" else math.pi)
    return WignerGaussianSum.from_terms(jnp.ones(1), jnp.zeros((1, 2)), covariance)


def gkp(state: str, epsilon: float = 0.1, weight_tol: float = 1e-10) -> WignerGaussianSum:
    r"""GKP state $|0\rangle$, $|+\rangle$, $|{+}i\rangle$ or magic $|M\rangle$ with the envelope $e^{-\epsilon n}$."""
    theta, phi = {"0": (0.0, 0.0), "+": (0.5, 0.0), "+i": (0.5, -0.5), "M": (0.5, -0.25)}[state]
    return WignerGaussianSum.from_gkp(
        math.sqrt(epsilon), theta=theta * math.pi, phi=phi * math.pi, weight_tol=weight_tol
    )


def fourier(state: WignerGaussianSum) -> WignerGaussianSum:
    """Hadamard gate of a GKP qubit: rotation of phase space by a right angle."""
    return state.apply_cptp(wigner.rotation_symplectic(0.5 * math.pi), 0.0)


# --- Fock space with a cutoff ---


def oscillator(cutoff: int, x: np.ndarray) -> np.ndarray:
    """Wave functions of the first `cutoff` number states (first axis) at the points `x`."""
    n = np.arange(cutoff)[:, None]
    return eval_hermite(n, x) * np.exp(-0.5 * x**2) / np.sqrt(2.0**n * factorial(n) * math.sqrt(math.pi))


def beam_splitter(psi: np.ndarray, theta: float, phi: float) -> np.ndarray:
    r"""Apply $\exp[\theta (e^{i\phi} a_1^\dagger a_2 - \mathrm{h.c.})]$ to a two-mode state.

    The total number of photons is conserved. Each of its sectors is rotated exactly, and components beyond the cutoff
    of either mode are dropped afterwards.
    """
    cutoff, out = len(psi), np.zeros_like(psi, dtype=complex)
    for total in range(2 * cutoff - 1):
        hop = theta * np.exp(1j * phi) * np.sqrt(np.arange(1, total + 1) * np.arange(total, 0, -1))
        n = np.arange(max(0, total - cutoff + 1), min(total, cutoff - 1) + 1)
        rotation = expm(np.diag(hop, -1) - np.diag(hop.conj(), 1))
        out[n, total - n] = rotation[np.ix_(n, n)] @ psi[n, total - n]
    return out


def photon_loss(cutoff: int, eta: float, lost: int = 15) -> list[np.ndarray]:
    """Kraus operators for the loss of fewer than `lost` photons at the transmissivity `eta`."""
    kraus = [np.diag(eta ** (0.5 * np.arange(cutoff)))]
    lower = np.diag(np.sqrt(np.arange(1, cutoff)), 1)
    for k in range(1, lost):
        kraus.append(math.sqrt((1.0 - eta) / k) * kraus[-1] @ lower)
    return kraus


def fock_wigner(rho: np.ndarray, q: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Wigner function `W[p, q]` of a density matrix in the number basis."""
    return qutip.wigner(qutip.Qobj(rho), q, p, g=math.sqrt(2.0))


# --- Figures. `compute` returns the variables of one file of `data_2103/` with their dimensions. ---


class NumberStates(Config):
    """Fig. 5: infidelity of the n + 1 thermal states with squeezing parameter r that stand for n photons."""

    photons: tuple[int, ...] = (1, 2, 3)

    def compute(self) -> dict:
        def infidelity(n, r):
            weights, _, covariances = map(np.asarray, wigner.fock_lcg_params(n, r=r))
            nbar = covariances[:, 0, 0] - 0.5
            return 1.0 - weights @ (nbar**n / (1.0 + nbar) ** (n + 1))

        def overlap(a, b):
            """Tr(a b) from the Wigner functions."""
            product = partial(wigner.pair_overlap, hilbert_schmidt=True)
            pairs = jax.vmap(jax.vmap(product, (None, None, 0, 0)), (0, 0, None, None))
            (c_a, mu_a, S_a), (c_b, mu_b, S_b) = a.terms(), b.terms()
            return (c_a @ pairs(mu_a, S_a, mu_b, S_b) @ c_b).real

        rs = np.geomspace(0.01, 0.5, 25)
        photon = WignerGaussianSum.from_fock
        return {
            "rs": ("rs", rs),
            **{f"n{n}": ("rs", [infidelity(n, r) for r in rs]) for n in self.photons},
            "F_n1_r01_overlap_check": overlap(photon(1, r=0.1), photon(1, r=1e-5)),
        }


class CatInterference(Config):
    """Fig. 7: two even cat states on a balanced beam splitter, and photon loss in the first output."""

    alphas: tuple[float, ...] = (2.0, 4.0, 6.0)
    eta: float = 0.99
    cutoff: int = 50

    def compute(self) -> dict:
        p = np.linspace(-2.0, 2.0, 121)
        out = {"p_grid": ("p_grid", p)}
        transmission, noise = wigner.loss_channel(self.eta)
        first_output = np.eye(2, 4) @ wigner.beamsplitter_symplectic(0.25 * math.pi)
        for i, alpha in enumerate(self.alphas):
            q = np.linspace(-3.0 * alpha, 3.0 * alpha, 141)
            cat = WignerGaussianSum.from_cat(alpha)
            state = cat.kron(cat).apply_cptp(transmission @ first_output, noise)

            coherent = qutip.coherent(self.cutoff, alpha, method="analytic").full()[:, 0]
            even = coherent * (np.arange(self.cutoff) % 2 == 0) * math.sqrt(2.0 / (1.0 + math.exp(-2.0 * alpha**2)))
            psi = beam_splitter(np.outer(even, even), 0.25 * math.pi, 0.0)
            rho = psi @ psi.conj().T
            rho = sum(K @ rho @ K.T for K in photon_loss(self.cutoff, self.eta))
            out |= {
                f"q_{i}": (f"q_{i}", q),
                f"W_lcg_{i}": (("p_grid", f"q_{i}"), state.eval_grid(q, p)),
                f"W_fock_{i}": (("p_grid", f"q_{i}"), fock_wigner(rho, q, p)),
                f"tr_fock_{i}": np.trace(rho).real,
            }
        return out


class Teleportation(Config):
    r"""Fig. 8: a GKP state $|+\rangle$ and a momentum-squeezed vacuum pass a CZ gate and photon loss.

    The outcome $p = 0$ for the first mode teleports the GKP state to the second one.
    """

    epsilon: float = 0.01
    ancilla_db: float = 15.0
    eta: float = 0.99
    cutoff: int = 50

    def compute(self) -> dict:
        u = np.linspace(-5.0, 5.0, 201)
        grid = u * SPACING
        r = squeezing(self.ancilla_db)
        transmission, noise = wigner.loss_channel(self.eta, 2)
        pair = gkp("+", self.epsilon).kron(squeezed_vacuum(r, "p"))
        pair = pair.apply_cptp(transmission @ wigner.cz_symplectic(), noise)
        state = pair.homodyne_conditional(0.0, 0, quadrature="p")
        return {
            "grid_u": ("q", u),
            "W_lcg": (("p", "q"), math.pi * state.eval_grid(grid, grid)),
            "W_fock": (("p", "q"), math.pi * fock_wigner(self.fock_state(r), grid, grid)),
        }

    def fock_state(self, r: float) -> np.ndarray:
        """The same circuit with a cutoff. The CZ gate consists of two beam splitters and two squeezers."""
        cutoff = self.cutoff
        n = np.arange(cutoff)
        peaks = SPACING * np.arange(-15, 16)
        first = np.exp(-self.epsilon * n) * oscillator(cutoff, peaks).sum(axis=1)
        second = np.zeros(cutoff)
        second[::2] = np.cumprod(np.r_[1.0, math.tanh(r) * np.sqrt(1.0 - 1.0 / n[2::2])]) / math.sqrt(math.cosh(r))
        r_cz = -math.asinh(0.5)
        theta = 0.5 * math.atan2(1.0 / math.cosh(r_cz), math.tanh(r_cz))
        squeeze = qutip.squeeze(cutoff, r_cz).full()
        psi = beam_splitter(np.outer(first / np.linalg.norm(first), second), theta - 0.5 * math.pi, 0.5 * math.pi)
        psi = beam_splitter(squeeze @ psi @ squeeze.T, theta, 0.5 * math.pi)
        kraus = photon_loss(cutoff, self.eta)
        zero_momentum = (-1j) ** n * oscillator(cutoff, np.zeros(1))[:, 0]
        kept = np.array([zero_momentum @ K for K in kraus]) @ psi
        rho = kept.T @ kept.conj()
        rho = sum(K @ rho @ K.T for K in kraus)
        return rho / np.trace(rho).real


class ExampleStates(Config):
    """Fig. 9: Wigner functions of a GKP state, an even cat state and one photon."""

    alpha: float = 2.0
    photon_r: float = 0.05

    def compute(self) -> dict:
        grid = np.linspace(-5.0, 5.0, 201)
        states = {
            "gkp": gkp("0"),
            "cat": WignerGaussianSum.from_cat(self.alpha),
            "fock": WignerGaussianSum.from_fock(1, r=self.photon_r),
        }
        images = {f"W_{name}": (("p", "q"), state.eval_grid(grid, grid)) for name, state in states.items()}
        return {"grid": ("q", grid)} | images


class HomodyneSamples(Config):
    """Fig. 10: homodyne outcomes for a cat state and a GKP state, and their exact distributions."""

    alpha: float = 2.0
    samples: int = 2000
    seed: int = 202103

    def compute(self) -> dict:
        x = np.linspace(-6.0, 6.0, 601)
        keys = iter(jax.random.split(jax.random.key(self.seed), 4))
        out = {"xs": ("xs", x)}
        for name, state, unit in (("cat", WignerGaussianSum.from_cat(self.alpha), 1.0), ("gkp", gkp("0"), SPACING)):
            for quadrature in "qp":
                samples = state.sample_homodyne(next(keys), self.samples, quadrature=quadrature) / unit
                density = unit * state.homodyne_marginal(x * unit, 0, quadrature=quadrature)
                out[f"{name}_{quadrature}_samp"] = ("sample", samples)
                out[f"{name}_{quadrature}_pdf"] = ("xs", density)
        return out


class InlineSqueezing(Config):
    """Fig. 11: measurement-based squeezing of the vacuum with a squeezed ancilla and an imperfect detector."""

    targets: tuple[float, ...] = (0.3, 1.0, 2.0)
    ancilla: float = 1.2
    eta: float = 0.99
    seed: int = 16

    def compute(self) -> dict:
        rng = np.random.default_rng(self.seed)
        matrix = "quadrature", "quadrature_2"
        out = {"r_targets": ("r_targets", np.array(self.targets))}
        vacuum = squeezed_vacuum(0.0, "q")
        for i, target in enumerate(self.targets):
            average = vacuum.apply_cptp(*bosonic_codes.mbsq_avg_cptp(target, self.ancilla, eta_det=self.eta))
            # One shot: the momentum of the ancilla is measured behind a beam splitter, and the outcome displaces p.
            angle = math.acos(math.exp(-target))
            transmission, noise = wigner.loss_channel([1.0, self.eta])
            pair = vacuum.kron(squeezed_vacuum(self.ancilla, "q"))
            pair = pair.apply_cptp(transmission @ wigner.beamsplitter_symplectic(angle), noise)
            variance = pair.covariances()[3, 3]
            outcome = rng.normal(0.0, math.sqrt(variance))
            shot = pair.homodyne_conditional(outcome, 1, quadrature="p")
            feedforward = math.tan(angle) / math.sqrt(self.eta)
            mean = shot.alpha[0] + jnp.array([0.0, feedforward * outcome])
            # The variance of p is that of one shot plus that of its mean, which is proportional to the outcome.
            total = shot.covariances()[1, 1] + (mean[1] / outcome) ** 2 * variance
            out |= {
                f"S_id_{i}": (matrix, wigner.squeezed_covariance_blocks(target)),
                f"S_avg_{i}": (matrix, average.covariances()),
                f"S_ss_{i}": (matrix, shot.covariances()),
                f"mu_ss_{i}": ("quadrature", mean),
                f"tot_var_err_{i}": abs(total - average.covariances()[1, 1]),
            }
        return out


class PhaseGate(Config):
    r"""Figs. 12, 13 and Table I: a phase gate with measurement-based squeezing turns $|+\rangle$ into $|{+}i\rangle$.

    Panel (a) is the state $|{+}i\rangle$ itself. The other panels have the ancilla squeezing in dB and the detector
    efficiency of `gates`. The paper prints the square roots of these efficiencies, and `efficiency_as_printed` is
    the last one if that is taken literally.
    """

    gates: tuple[tuple[float, float], ...] = ((14.0, 1.0), (10.0, 0.98), (6.0, 0.95))
    efficiency_as_printed: float = 0.95**2

    def compute(self) -> dict:
        def after_gate(db, eta):
            return gkp("+").apply_cptp(*bosonic_codes.realistic_pgate_cptp(1.0, squeezing(db), eta_det=eta))

        u, u_marg = np.linspace(-4.0, 4.0, 181), np.linspace(-7.0, 7.0, 701)
        states = {"a": gkp("+i")} | {panel: after_gate(*gate) for panel, gate in zip("bcd", self.gates)}
        out = {"grid_u": ("q", u), "u_marg": ("u_marg", u_marg)}
        for panel, state in states.items():
            out[f"W_{panel}"] = ("p", "q"), state.eval_grid(u * SPACING, u * SPACING)
        states["literal"] = after_gate(self.gates[-1][0], self.efficiency_as_printed)
        for panel in ("a", "b", "d", "literal"):
            # q - p and q + p in place of position and momentum. The outcome +1 of Y has even and odd bins there.
            rotated = states[panel].apply_cptp(np.array([[1.0, -1.0], [1.0, 1.0]]), 0.0)
            for name, quadrature in (("qm", "q"), ("qp", "p")):
                even = rotated.gkp_bin_probability(quadrature=quadrature)
                out[f"P_{name}_{panel}"] = even if name == "qm" else 1.0 - even
                if panel != "literal":
                    density = rotated.homodyne_marginal(u_marg * SPACING, 0, quadrature=quadrature)
                    out[f"pdf_{name}_{panel}"] = "u_marg", density
        return out


class ClusterTeleportation(Config):
    r"""Fig. 14: a GKP state $|0\rangle$ is teleported to a squeezed vacuum with lossy optical elements.

    `points` losses and `points` values of the ancilla squeezing. For every outcome $p_0$ of the first mode, the
    second one is displaced by $-p_0$ and read out in the bases of X and Z.
    """

    points: int
    shots: int
    detector: float = 0.99
    seed: int = 202114

    def compute(self) -> dict:
        losses, squeezings = np.linspace(0.001, 0.1, self.points), np.linspace(6.0, 15.0, self.points)
        # Standard deviations down to 1e-10 need all peaks of the lattice.
        data = gkp("0", weight_tol=0.0)
        keys = jax.random.split(jax.random.key(self.seed), (self.points, self.points))
        probabilities = np.array([
            [self.readout(data, squeezing(db), 1.0 - loss, key) for loss, key in zip(losses, row)]
            for db, row in zip(squeezings, keys)
        ])
        out = {"losses": ("losses", losses), "sq_dbs": ("sq_dbs", squeezings), "n_shots": self.shots}
        for i, basis in enumerate("xz"):
            out[f"mean_{basis}"] = ("sq_dbs", "losses"), probabilities[:, :, i].mean(axis=-1)
            out[f"std_{basis}"] = ("sq_dbs", "losses"), probabilities[:, :, i].std(axis=-1)
        return out

    def readout(self, data: WignerGaussianSum, r: float, eta: float, key) -> tuple[np.ndarray, np.ndarray]:
        """Probabilities of the qubit state 0 in the bases of X and Z for every shot."""
        pair = data.kron(squeezed_vacuum(r, "p")).apply_cptp(*wigner.loss_channel(eta, 2))
        pair = pair.apply_cptp(*bosonic_codes.realistic_cz_cptp(r, eta, self.detector))
        pair = pair.apply_cptp(*wigner.loss_channel([self.detector, 1.0]))
        outcomes = pair.sample_homodyne(key, self.shots, 0, quadrature="p")
        even_bins = partial(pair.gkp_bin_probability_given, outcomes, [0, 1, 0, 0])
        return even_bins([0, 0, 0, 1]), even_bins([0, -1, 1, 0])  # p_1 and the displaced position q_1 - p_0


class MagicStates(Config):
    r"""Fig. 15: a GKP magic state, and $|+\rangle$ after a T gate with this state for two outcomes of its momentum.

    The outcome 0 needs no correction, and the outcome $\sqrt{\pi}$ a phase gate.
    """

    def compute(self) -> dict:
        u = np.linspace(-4.0, 4.0, 161)
        magic = gkp("M")
        pair = gkp("+").kron(fourier(magic)).apply_cptp(wigner.cz_symplectic(), 0.0)

        def after(outcome):
            state = pair.homodyne_conditional(outcome, 1, quadrature="p")
            return state.compress(1e-12, merge_tol=1e-6, relative=False)

        states = {"a": magic, "b": after(0.0), "c": after(SPACING).apply_cptp(wigner.phase_gate_symplectic(), 0.0)}
        images = {
            f"W_{panel}": (("p", "q"), math.pi * state.eval_grid(u * SPACING, u * SPACING))
            for panel, state in states.items()
        }
        return {"grid_u": ("q", u)} | images


class TGate(Config):
    r"""Figs. 16 and 17: Pauli readout after a T gate on $|+\rangle$, for `shots` outcomes of the magic state.

    Without `losses` all gates are perfect, and the squeezing of the magic state varies (Fig. 16). With `losses` every
    optical element has this loss, the ancillas are squeezed by `ancilla_db`, and the detectors are imperfect (Fig. 17).
    """

    shots: int
    seed: int
    magic_db: tuple[float, ...] = (10.0,)
    losses: tuple[float, ...] | None = None
    ancilla_db: float = 12.0
    detector: float = 0.99

    def compute(self) -> dict:
        dim, values = ("dbs", self.magic_db) if self.losses is None else ("losses", self.losses)
        statistics = []
        for i, value in enumerate(values):
            key = jax.random.fold_in(jax.random.key(self.seed), i)
            data = gkp("+", weight_tol=1e-4)
            if self.losses is None:
                pair = data.kron(fourier(gkp("M", 10.0 ** (-value / 10.0), weight_tol=1e-4)))
                pair, even, odd = pair.apply_cptp(wigner.cz_symplectic(), 0.0), None, None
            else:
                pair = data.kron(fourier(gkp("M", weight_tol=1e-4)))
                pair, even, odd = self.lossy_gates(pair, 1.0 - value)
            readout = bosonic_codes.gkp_tgate_pauli_readout(
                pair, key=key, n_shots=self.shots, even_cptp=even, odd_cptp=odd
            )
            statistics.append(readout)
        columns = {name: (dim, [row[name] for row in statistics]) for name in statistics[0]}
        return {dim: (dim, np.array(values)), "n_shots": self.shots} | columns

    def lossy_gates(self, pair: WignerGaussianSum, eta: float):
        """The two modes before the detector, and the corrections of the first one for even and odd outcomes."""
        r = squeezing(self.ancilla_db)
        pair = pair.apply_cptp(*wigner.loss_channel(eta, 2))
        pair = pair.apply_cptp(*bosonic_codes.realistic_cz_cptp(r, eta, self.detector))
        pair = pair.apply_cptp(*wigner.loss_channel([1.0, self.detector]))
        # Without the phase gate, the first mode passes a beam splitter with the same loss.
        gate = bosonic_codes.realistic_pgate_cptp(1.0, r, eta_init=eta, eta_bs=eta, eta_det=self.detector)
        return pair, wigner.loss_channel(eta), gate


# --- Runs, files and figures ---


def grid(large: bool) -> dict[str, list[Config]]:
    """One calculation for each file of `data_2103/`."""
    shots = 1500 if large else 500
    calculations = {
        "fig5_fock_infidelity": NumberStates(),
        "fig7_cat_bs_fock50": CatInterference(),
        "fig8_gkp_teleport_fock50": Teleportation(),
        "fig9_wigner_states": ExampleStates(),
        "fig10_homodyne_sampling": HomodyneSamples(),
        "fig11_mb_squeezing": InlineSqueezing(),
        "fig12_fig13_table1_pgate": PhaseGate(),
        "fig14_gkp_teleport_contours": ClusterTeleportation(points=21 if large else 15, shots=shots),
        "fig15_tgate_wigner": MagicStates(),
        "fig16_tgate_magic_sweep": TGate(shots=shots, seed=202116, magic_db=tuple(map(float, range(4, 14)))),
        "fig17_tgate_loss": TGate(shots=shots, seed=202117, losses=(0.0, 0.005, 0.01, 0.02, 0.05, 0.1)),
    }
    return {name: [config] for name, config in calculations.items()}


def compute(config: Config, run: Run) -> dict[str, float]:
    begin = perf_counter()
    with jax.enable_x64():
        write_arrays(run.arrays_path, xr.Dataset(jax.device_get(config.compute())))
    return {"seconds": perf_counter() - begin}


def table_1(data: dict) -> dict:
    """Probability of the outcome +1 of Y from q - p and from q + p, and the values printed in the paper."""
    rows = (
        ("a", "|+i^eps>_gkp, eps=0.1", 0.995, 0.995),
        ("b", "r_anc=14 dB, eta=1.00", 0.999, 0.922),
        ("d", "r_anc=6 dB, eta=0.95", 0.952, 0.872),
    )

    def ours(panel):
        return {f"gx_{name}": float(data[f"P_{name}_{panel}"]) for name in ("qm", "qp")}

    return {
        "rows": [
            {"key": panel, "label": label, **ours(panel), "pub_qm": minus, "pub_qp": plus}
            for panel, label, minus, plus in rows
        ],
        "literal_sqrt_eta_095": {"eta": PhaseGate().efficiency_as_printed, **ours("literal")},
    }


def collect(calculations: dict[str, list[Config]], root: Path) -> None:
    for name, [config] in finished(calculations, root):
        path = Run.of(config, root).arrays_path
        write_arrays(DATA / f"{name}.nc", read_arrays(path))
        if isinstance(config, PhaseGate):
            table = table_1(read_arrays(path, as_dict=True))
            (DATA / "table1_pgate_readout.json").write_text(json.dumps(table, indent=2))


@plotting.style()
def plot() -> None:
    for name, figure in figures_2103.draw(DATA):
        asset = ASSETS / f"repro_2103_{name.split('_')[0]}.webp"
        plotting.savefig(figure, HERE / f"{name.replace('_', '_2103_', 1)}.pdf", webp=asset, close=True)


if __name__ == "__main__":
    parser = ArgumentParser(add_help=False)
    parser.add_argument("--cluster", action="store_true")
    options, others = parser.parse_known_args()
    calculations = grid(options.cluster)
    sweep_cli(calculations, compute, partial(collect, calculations), HERE / "runs", plot=plot, argv=others)
