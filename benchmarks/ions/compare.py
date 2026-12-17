"""Collect the 48-site runs and compare them with the published panels."""

from pathlib import Path

import numpy as np
import pandas as pd
import tyro
from matplotlib.figure import Figure

from gaussianx import plotting

from .ground import tag
from .solve import COEFFICIENT, HOPPING

HERE = Path(__file__).parent
KEYS = ["N", "N_e", "xi", "F_z", "hopping", "coefficient"]
# Main-text phonon numbers of the DMRG states of Fig. 3, zero point included in n_s.
PANELS = pd.DataFrame(
    {
        "panel": ["a", "b", "c", "d"],
        "N_e": 12,
        "xi": [2.1, -2.1, -2.1, -2.1],
        "F_z": [1.6, 0.6, 1.2, 1.5],
        "n_c_DMRG": [0.64, 0.093, 0.65, 2.06],
        "n_s_DMRG": [0.51, 0.52, 0.75, 0.5],
    }
)
STRUCTURE = (("a", 24, -2.4, 2.1), ("b", 12, -2.1, 0.6), ("c", 12, -2.1, 1.2))


def calibrated(table: pd.DataFrame) -> pd.DataFrame:
    """Rows at the default hopping and stiffness coefficient."""
    return table[(table["hopping"] == HOPPING) & (table["coefficient"] == COEFFICIENT)]


def collect(results: Path) -> pd.DataFrame:
    """Every start of every run, with the plotted energy per site E/(2N)."""
    frames = [pd.read_csv(path) for path in sorted(results.glob("*/*.csv"))]
    starts = pd.concat(frames, ignore_index=True).drop_duplicates(
        KEYS + ["seed", "fraction"]
    )
    return starts.assign(plotted=starts["energy"] / (2 * starts["N"]))


def families(starts: pd.DataFrame) -> pd.DataFrame:
    """Lowest Slater and paired energies of each parameter set."""
    slater = starts[starts["seed"] != "paired"]
    paired = starts[starts["seed"] == "paired"].set_index(KEYS)
    best = slater.loc[slater.groupby(KEYS)["plotted"].idxmin()].set_index(KEYS)
    grouped = slater.groupby(KEYS)["plotted"]
    spread = grouped.max() - grouped.min()
    count = grouped.agg(lambda e: e.round(5).nunique())
    out = best[
        ["seed", "fraction", "plotted", "gradient", "velocity", "cdw", "n_coherent"]
    ]
    out = out.rename(columns={"plotted": "slater"}).assign(
        n_fluctuation=best["n_fluctuation"] + 0.5,
        start_spread=spread,
        distinct_minima=count,
        paired=paired["plotted"],
        paired_number_variance=paired["number_variance"],
        paired_anomalous=paired["largest_anomalous"],
        paired_n_fluctuation=paired["n_fluctuation"] + 0.5,
        paired_gradient=paired["gradient"],
    )
    return out.reset_index()


def energies(table: pd.DataFrame) -> pd.DataFrame:
    """Supplementary Fig. 3 under each tested calibration."""
    published = pd.read_csv(HERE / "s3.csv")
    rows = table[(table["N"] == 48) & table["xi"].abs().eq(3)].copy()
    # The half-filled alternative assumes m = 1: the coupling entered is F_z/√2.
    half = rows["N_e"] == 24
    rows["F_z"] = np.where(half, rows["F_z"] * np.sqrt(2), rows["F_z"]).round(3)
    rows = rows.merge(published, on=["xi", "F_z"])
    rows["slater_minus_NGS"] = rows["slater"] - rows["E_NGS_published"]
    rows["paired_minus_NGS"] = rows["paired"] - rows["E_NGS_published"]
    columns = [
        *KEYS,
        "panel",
        "E_NGS_published",
        "E_DMRG_published",
        "slater",
        "paired",
        "slater_minus_NGS",
        "paired_minus_NGS",
        "paired_number_variance",
        "per_pixel",
    ]
    return rows[columns].sort_values(["xi", "hopping", "coefficient", "N_e", "F_z"])


def sizes(starts: pd.DataFrame) -> pd.DataFrame:
    """Half filling at ξ = 3: energy per site and coherent phonons by seed.

    A separated state has n_c near 4 F_z²/2 instead of 4 F_z²/4, so the
    coherent number tells whether a start kept or lost its texture.
    """
    rows = starts[(starts["xi"] == 3) & (2 * starts["N_e"] == starts["N"])]
    rows = calibrated(rows[rows["seed"] != "paired"])
    best = rows.loc[rows.groupby(["N", "F_z", "seed"])["plotted"].idxmin()]
    wide = best.pivot(
        index=["N", "F_z"], columns="seed", values=["plotted", "n_coherent", "gradient"]
    )
    wide.columns = [f"{value}_{seed}" for value, seed in wide.columns]
    return wide.assign(
        ps_minus_free=wide["plotted_ps"] - wide["plotted_free"]
    ).reset_index()


def state(results: Path, N_e, xi, F_z, suffix=""):
    name = tag(48, N_e, xi, F_z, HOPPING, COEFFICIENT) + suffix
    found = sorted(results.glob(f"*/{name}.npz"))
    if not found:
        return None
    with np.load(found[-1]) as data:
        return dict(data)


def density_structure(data):
    """(1/N) Σ ⟨n_i n_j⟩ cos q(i − j): the plotted curve is S44 divided by four."""
    return data["q"], data["structure"] / 4


@plotting.style()
def figure(results: Path, table: pd.DataFrame):
    fig = Figure(figsize=(11, 10.5))
    grid = fig.add_gridspec(4, 4)
    published = pd.read_csv(HERE / "s3.csv")
    default = calibrated(table)
    default = default[(default["N"] == 48) & (default["N_e"] == 12)]
    for column, (panel, xi) in enumerate((("a", -3.0), ("b", 3.0))):
        ax = fig.add_subplot(grid[0, 2 * column : 2 * column + 2])
        reference = published[published["panel"] == panel]
        ours = default[default["xi"] == xi].sort_values("F_z")
        ax.plot(
            reference["F_z"],
            reference["E_NGS_published"],
            "o",
            color=plotting.GRAY,
            ms=6,
            mfc="none",
            label="Published NGS, digitized",
        )
        ax.plot(
            reference["F_z"],
            reference["E_DMRG_published"],
            "x",
            color=plotting.INK,
            ms=4,
            label="Published DMRG, digitized",
        )
        ax.plot(
            ours["F_z"],
            ours["slater"],
            "-",
            color=plotting.BLUE,
            label="Slater reference",
        )
        paired = ours.dropna(subset="paired")
        ax.plot(
            paired["F_z"],
            paired["paired"],
            "--",
            color=plotting.RUST,
            label="Paired reference, fixed mean number",
        )
        ax.set(
            xlabel="$F_z$",
            ylabel="$E/2N$",
            title=rf"S3({panel})   ·   $\xi={xi:g}$, $\nu=1/4$",
        )
        ax.legend()
    for column, row in PANELS.iterrows():
        data = state(results, row["N_e"], row["xi"], row["F_z"])
        if data is None:
            continue
        ax = fig.add_subplot(grid[1, column])
        image = ax.imshow(
            data["Pi"],
            origin="lower",
            extent=(0.5, 48.5, 0.5, 48.5),
            **plotting.signed_colors(),
        )
        fig.colorbar(image, ax=ax, shrink=0.8)
        ax.set(
            xlabel="Spin index $i$",
            ylabel="Phonon index $j$",
            title=rf"$\Pi_{{ji}}$ at $({row['F_z']},\,{row['xi']})$",
        )
        ax = fig.add_subplot(grid[2, column])
        ax.plot(np.arange(1, 49), data["density"], "o-", ms=2.5, label="Slater")
        other = state(results, row["N_e"], row["xi"], row["F_z"], "_paired")
        if other is not None:
            ax.plot(
                np.arange(1, 49),
                other["density"],
                "--",
                color=plotting.RUST,
                label="Paired",
            )
        ax.set(
            xlabel="Spin index $i$",
            ylabel=r"$\langle c_i^\dagger c_i\rangle$",
            ylim=(-0.02, 1.02),
            title=f"S4({'efgh'[column]})",
        )
        if column == 0:
            ax.legend(loc="upper right")
    for column, (panel, N_e, xi, F_z) in enumerate(STRUCTURE):
        data = state(results, N_e, xi, F_z)
        if data is None:
            continue
        ax = fig.add_subplot(grid[3, column])
        q, S = density_structure(data)
        window = abs(q - np.pi) <= (0.4 if panel == "a" else 2.6)
        ax.plot(q[window] / np.pi, S[window])
        ax.set(
            xlabel=r"$q/\pi$",
            ylabel="$S(q)/4$",
            title=rf"S5({panel})   ·   $F_z={F_z}$, $\xi={xi}$",
        )
    plotting.savepdf(fig, HERE / "ground.pdf")


def main(results: Path):
    """Write starts.csv, families.csv, energies.csv, sizes.csv, panels.csv and ground.pdf.

    Args:
        results: directory whose subdirectories hold the outputs of
            benchmarks.ions.ground.
    """
    starts = collect(results)
    table = families(starts)
    options = {"index": False, "lineterminator": "\n", "float_format": "%.8g"}
    starts.drop(columns="seconds").to_csv(HERE / "starts.csv", **options)
    table.to_csv(HERE / "families.csv", **options)
    published = energies(table)
    published.to_csv(HERE / "energies.csv", **options)
    wide = sizes(starts)
    wide.to_csv(HERE / "sizes.csv", **options)
    print(wide.to_string(index=False))
    panels = PANELS.merge(calibrated(table), on=["N_e", "xi", "F_z"])
    panels.to_csv(HERE / "panels.csv", **options)
    print(published.to_string(index=False))
    print(panels.to_string(index=False))
    figure(results, table)


if __name__ == "__main__":
    tyro.cli(main)
