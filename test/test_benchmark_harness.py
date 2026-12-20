"""Shared benchmark harness: CSV tables and figure export."""

import shutil
from pathlib import Path
import subprocess
import sys

import pytest

from gaussianx import experiment, plotting

ROWS = [
    {"panel": "a", "N": 4, "E": -1.25, "note": "x,y"},
    {"panel": "b", "N": 8, "E": 1e-12},
]


def test_csv_round_trip(tmp_path):
    path = tmp_path / "new" / "dir" / "table.csv"
    columns = ["note", "E", "N", "panel"]
    assert experiment.write_rows(path, ROWS, columns) == path
    assert b"\r" not in path.read_bytes()
    rows = experiment.read_rows(path)
    assert list(rows[0]) == columns
    assert rows[0] == {"note": "x,y", "E": "-1.25", "N": "4", "panel": "a"}
    assert rows[1]["note"] == ""
    typed = experiment.read_rows(path, types={"N": int, "E": float})
    assert typed[1]["N"] == 8 and typed[1]["E"] == 1e-12 and typed[1]["panel"] == "b"

    experiment.write_rows(path, ROWS[:1])
    assert list(experiment.read_rows(path)[0]) == list(ROWS[0])
    experiment.write_rows(path, [[1, "a"], [2, "b"]], ["i", "s"])
    assert experiment.read_rows(path, types={"i": int}) == [{"i": 1, "s": "a"}, {"i": 2, "s": "b"}]

    empty = tmp_path / "empty.csv"
    assert experiment.write_rows(empty, []) is None and not empty.exists()
    with pytest.raises(ValueError):
        experiment.write_rows(empty, ROWS, ["panel"])
    experiment.write_rows(empty, ROWS, ["panel"], extras="ignore")
    assert experiment.read_rows(empty) == [{"panel": "a"}, {"panel": "b"}]


def test_plotting_import_is_lazy():
    code = (
        "import sys, gaussianx.plotting, gaussianx.experiment;"
        "bad = [m for m in ('matplotlib', 'PIL', 'pandas') if m in sys.modules];"
        "assert not bad, bad"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_savefig(tmp_path):
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with plotting.style():
        fig, ax = plt.subplots(figsize=(3, 2))
        ax.plot([0, 1], [0, 1])
        plotting.box_spines(ax)
        assert ax.spines["top"].get_visible()
        pdf = plotting.savefig(fig, tmp_path / "fig.pdf")
        assert b"CreationDate" not in pdf.read_bytes()
        Image = pytest.importorskip("PIL.Image")
        if not shutil.which("pdftoppm"):
            pytest.skip("WebP export needs pdftoppm.")
        webp = plotting.savefig(fig, webp=tmp_path / "web" / "fig.webp", max_width=300, close=True)
    assert not plt.fignum_exists(fig.number)
    with Image.open(webp) as image:
        assert image.format == "WEBP" and 0 < image.width <= 300


def test_arrays_round_trip(tmp_path):
    np = pytest.importorskip("numpy")
    xr = pytest.importorskip("xarray")
    pytest.importorskip("netCDF4")
    rng = np.random.default_rng(0)
    dataset = xr.Dataset(
        {
            "G": (("u", "i", "j"), rng.normal(size=(3, 40, 40)) + 1j * rng.normal(size=(3, 40, 40)), {"units": "1"}),
            "big": (("row", "col"), np.tile(np.arange(200.0), (200, 1))),
            "E": ("u", [-1.0, -2.5, 1e-12], {"quantity": "total energy"}),
            "label": ("u", ["a", "b", "c"]),
            "steps": ((), 7),
        },
        coords={"u": [1.0, 2.0, 4.0]},
        attrs={"source": "computed"},
    )
    path = tmp_path / "new" / "arrays.nc"
    assert experiment.write_arrays(path, dataset) == path
    assert [p.name for p in path.parent.iterdir()] == ["arrays.nc"]
    xr.testing.assert_identical(experiment.read_arrays(path), dataset)

    # Other languages see two real arrays; repeated values compress.
    raw = xr.load_dataset(path, engine="netcdf4")
    assert {"G_re", "G_im"} <= set(raw) and "G" not in raw and raw.G_im.dtype == np.float64
    assert path.stat().st_size < dataset.big.nbytes

    # A plain mapping of arrays with a table of dimension names, as scripts keep their caches.
    plain = {"x": np.arange(3.0), "M": np.eye(3) * 1j, "ok": np.array([True, False, True]), "n": np.asarray(4)}
    experiment.write_arrays(path, plain, {"x": ("i",), "M": ("i", "j"), "ok": ("i",)})
    back = experiment.read_arrays(path, as_dict=True)
    assert set(back) == set(plain)
    assert all(back[k].dtype == v.dtype and np.array_equal(back[k], v) for k, v in plain.items())
    assert experiment.read_arrays(path).M.dims == ("i", "j")
    with pytest.raises(ValueError):
        experiment.write_arrays(path, dataset, {"E": ("u",)})
    experiment.write_arrays(path, dataset)

    again = tmp_path / "again.nc"
    experiment.write_arrays(again, dataset)
    assert again.read_bytes() == path.read_bytes()
    with pytest.raises(ValueError):
        experiment.write_arrays(again, dataset.assign(G_re=dataset.E))
    with pytest.raises(ValueError):
        experiment.write_arrays(again, dataset.assign(E=dataset.E.assign_attrs(complex_part="re")))


def test_saved_arrays_are_readable():
    pytest.importorskip("netCDF4")
    for path in sorted((Path(__file__).parents[1] / "benchmarks").rglob("*.nc")):
        dataset = experiment.read_arrays(path)
        unnamed = [d for d in dataset.dims if str(d).startswith(("dim_", "phony_dim"))]
        assert not unnamed, f"{path}: unnamed dimensions {unnamed}"
