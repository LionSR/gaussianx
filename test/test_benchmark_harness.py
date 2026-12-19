"""Shared benchmark harness: CSV tables and figure export."""

import shutil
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


@pytest.mark.skipif(sys.platform == "win32", reason="resource is Unix-only")
@pytest.mark.parametrize(("platform", "ru_maxrss"), [("darwin", 3 * 2**20), ("linux", 3 * 2**10)])
def test_peak_rss_mb_counts_mebibytes(monkeypatch, platform, ru_maxrss):
    # Linux keeps the parent's peak across fork and exec, so a real allocation
    # cannot be measured reliably; check the unit conversion on each platform.
    import resource
    from types import SimpleNamespace

    assert experiment.peak_rss_mb() > 1
    monkeypatch.setattr(sys, "platform", platform)
    monkeypatch.setattr(resource, "getrusage", lambda who: SimpleNamespace(ru_maxrss=ru_maxrss))
    assert experiment.peak_rss_mb() == 3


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
