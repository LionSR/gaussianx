"""Offline tests for the guide. Only the documentation dependencies are needed."""

import re
import shutil
import unittest
from copy import deepcopy
from html import unescape
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

import msgspec
import numpy as np
import pytest
from benchmark_audit import audit_digest, resolve_audit
from benchmark_data import (
    check_tags,
    DATA,
    ROOT,
    anchor,
    catalog,
    check_page,
    coverage,
    item_tags,
    matching_rows,
    notes,
    observations,
    paper_badges,
    public_page,
    read,
    row_anchor,
    rows,
    sources,
    tag_config,
    target_label,
    targets,
    visible_tags,
)
from benchmark_measurements import resolve_measurements, scalar
from benchmark_pages import (
    checklist,
    comparisons,
    contribution_prompt,
    grouped_notes,
    link_sources,
    navigation,
    overview,
    panels,
    paper_page,
    report_fields,
    report_form,
    report_link,
    settings,
)
from benchmark_queue import Report, build_queue, queue, report_spec, resolved
from benchmark_subject import validate_subject
from benchmark_views import (
    explore_data,
    explorer,
    layout,
    limit_label,
    linked_tasks,
    positions,
)
from gaussianx.experiment import write_arrays
from paper_coverage import coverage_counts


class BenchmarkPagesTest(unittest.TestCase):
    def test_optional_independent_scores(self):
        for tags, question, expected in (
            ([], False, []),
            (["s1"], False, ["s1"]),
            (["c2"], False, ["c2"]),
            ([], True, ["open"]),
            (["c3", "s4"], True, ["s4", "c3", "open"]),
        ):
            with self.subTest(tags=tags, question=question):
                note = {
                    "id": "note-width",
                    "note": "Peak widths",
                    "body": "Measured in eV.",
                    "tags": tags,
                }
                if question:
                    note["question"] = {}
                check_page({"path": "example.md", "notes": [note], "content": []})
                assert visible_tags(note, "note") == expected

    def test_scores_and_titles(self):
        def check(*items):
            check_page(
                {
                    "path": "test.md",
                    "content": [],
                    "notes": [
                        {
                            "id": "note-width",
                            "note": "Peak widths",
                            "body": "Uncertain.",
                            **item,
                        }
                        for item in items
                    ],
                }
            )

        for tags in (
            ["s0"],
            ["c6"],
            ["s3", "s5"],
            ["c2", "c2"],
            ["open"],
            ["partial"],
            [True],
            "s1",
        ):
            with self.subTest(tags=tags), pytest.raises(ValueError):
                check({"tags": tags})
        for field in ("severity", "confidence", "status"):
            with self.subTest(field=field), pytest.raises(ValueError):
                check({field: 2})
        with pytest.raises(ValueError, match="duplicate anchor"):
            check({}, {"note": "Peak widths!"})
        with pytest.raises(ValueError, match="invalid reference"):
            check({"refs": ["fig5"]})
        with pytest.raises(ValueError, match="page notes"):
            check_page({"path": "duplicate.md", "content": [{"figure": {"notes": []}}]})

    def test_open_notes_have_one_destination(self):
        pages = catalog()
        questions = grouped_notes(pages)["open"]
        text = (
            checklist(queue(pages))
            .split("## Open questions", 1)[1]
            .split("\n## ", 1)[0]
        )
        assert len(questions) == text.count('class="queue-task"')
        for page in pages.values():
            for note in notes(page):
                url = f"{page['path']}#{anchor(note)}"
                assert text.count(f"[Current comparison]({url})") == \
                    int("question" in note and not resolved(note["question"])), \
                    url

    def test_paper_sections_nest_under_one_title(self):
        for page in catalog().values():
            with self.subTest(path=page["path"]):
                text = paper_page(
                    page, "https://example.org/", "https://example.org/repo"
                )
                headings = re.findall(r"^(#+) ", text, flags=re.MULTILINE)
                assert headings.count("#") == 1
                assert headings[0] == "#"
                for parent, child in pairwise(headings):
                    assert len(child) <= len(parent) + 1

    def test_versioned_sources_and_pdf_fallback(self):
        page = {
            "path": "test.md",
            "papers": [
                {"arxiv": "2404.14148v1", "references": {"eq13": "S2.E13"}},
                {"arxiv": "2103.05530v1", "references": {"tablei": "page=22"}},
            ],
        }
        assert sources(page) == \
            {
                "eq13": "https://arxiv.org/html/2404.14148v1#S2.E13",
                "tablei": "https://arxiv.org/pdf/2103.05530v1#page=22",
            }
        page["papers"][1]["references"]["eq13"] = "page=4"
        with pytest.raises(ValueError, match="duplicate reference"):
            sources(page)

    def test_comparisons_follow_the_papers(self):
        page = catalog()["chiral"]
        refs = []
        for block in page["content"]:
            figure = block.get("figure", {})
            if "paper" in figure and "calculation" in figure:
                refs.append(figure["paper"]["ref"])
        assert refs == \
            ["0904-fig3", "1308-fig2", "1308-fig3"] \
            + [f"1405-fig{i}" for i in (2, 3, 4, 5, 7, 8, 9, 10, 12, 12, 12, 13)]
        text = paper_page(page, "https://example.org/", "https://example.org/repo")
        assert "### Fig. 4 · Phase diagram { #wahl-2014-fig-4 }" in text
        assert "#### Top · Boundary spectrum { #wahl-2014-fig-12-top }" in text
        assert '<a id="fig-1-critical-correlations-and-the-gapped-crossover">' in text

    def test_a_schematic_has_no_calculation_and_a_check_has_no_paper(self):
        page = catalog()["dispersion"]
        text = paper_page(page, "https://example.org/", "https://example.org/repo")
        blocks = text.split('<div class="fig-pair"')[1:]
        figures = [entry["figure"] for entry in page["content"] if "figure" in entry]
        kinds = [("paper" in fig, "calculation" in fig) for fig in figures]
        assert set(kinds) == {(True, False), (False, True), (True, True)}
        for (paper, calculation), block in zip(kinds, blocks, strict=True):
            assert ("fig-paper" in block) == paper
            assert ("fig-calculation" in block) == (paper and calculation)
            assert ("fig-pair-caption" in block) == (calculation and not paper)
            assert ("fig-pair-grid single" in block) == (paper != calculation)
        with pytest.raises(ValueError, match="single paper image"):
            check_page(
                {
                    "path": "example.md",
                    "content": [{"figure": {"paper": {"image": ["a.webp", "b.webp"]}}}],
                }
            )

    def test_figure_labels_point_to_their_own_paper(self):
        for page in catalog().values():
            for block in page["content"]:
                paper = block.get("figure", {}).get("paper", block.get("caption"))
                if paper and "ref" in paper:
                    with self.subTest(path=page["path"], source=paper["source"]):
                        url = page["urls"][paper["ref"]]
                        arxiv = re.search(r"arXiv:(\d{4}\.\d{4,5})", paper["source"])
                        if arxiv:
                            assert f"/{arxiv[1]}v" in url

    def test_units_links_use_the_verified_equation_groups(self):
        # The PDF's A17 is displayed as 46 in HTML. Its first row contains the term.
        page = catalog()["cavity-kondo"]
        html = paper_page(page, "https://example.org/", "https://example.org/repo")
        for label, key, target in (
            ("12", "eq12", "S2.EGx9"),
            ("13", "eq13", "S2.E13"),
            ("A17", "eqa17", "A1.EGx34"),
        ):
            assert f"[({label})][{key}]" in html
            assert f"[{key}]: https://arxiv.org/html/2404.14148v1#{target}" in html

    def test_duplicate_keys_cannot_silently_replace_a_source(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "duplicate.yml"
            path.write_text(
                "references:\n  eq13: S2.E13\n  eq13: S2.E14\n", encoding="utf-8"
            )
            with pytest.raises(ValueError, match="duplicate key"):
                read(path)

    def test_comparison_table_shares_the_paper_links(self):
        url = catalog()["spins"]["urls"]["2204-eq21"]
        assert f"[spins.2204-eq21]: {url}" in comparisons(site=True)
        with pytest.raises(ValueError, match="missing arXiv reference"):
            link_sources("[Eq. (99)][missing]", {}, "example.yml")

    def test_comparison_table_links_to_files_directories_and_local_panels(self):
        from guide_pages import _rewrite_links

        guide = _rewrite_links(
            comparisons(site=True), "benchmarks/README.md", "benchmarks/table.md"
        )
        assert "/tree/main/benchmarks/impurity/quench)" in guide
        assert "/blob/main/benchmarks/impurity/quench.py)" in guide
        assert "(gaussian_tn/kraus_wahl_gfpeps.md#wahl-2014-fig-4)" in guide


class CatalogueTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pages = catalog()
        cls.tasks = queue(cls.pages)["tasks"]
        cls.data = explore_data(cls.pages, cls.tasks)

    def test_authored_records_have_a_single_unambiguous_shape(self):
        source = read((DATA / self.pages["dicke"]["path"]).with_suffix(".yml"))
        changes = (
            lambda p: p.update(comptue="CPU"),
            lambda p: p.update(measurements={"width": {"metric": "sites"}}),
            lambda p: p.update(
                measurements={
                    "width": {
                        "metric": "sites",
                        "local": {"file": "a.csv", "field": "x", "wheer": {}},
                    }
                }
            ),
            lambda p: p["notes"][0].update(soucre={"commit": "lost"}),
            lambda p: p["notes"][0].pop("id"),
            lambda p: p["content"].append({"figuer": {}}),
            lambda p: p["content"].append({"section": "Title", "text": "lost"}),
            lambda p: p["content"].append({"level": 2, "text": "lost"}),
            lambda p: next(b["table"] for b in p["content"] if "table" in b).update(
                align=["left"]
            ),
        )
        for change in changes:
            page = deepcopy(source)
            change(page)
            with (
                self.subTest(change=change),
                pytest.raises(ValueError, match="dicke.yml"),
            ):
                validate_subject(page, "dicke.yml")

    def test_titles_order_and_nearby_prose_do_not_determine_identity(self):
        page = deepcopy(self.pages["dicke"])
        note = page["notes"][0]
        original = anchor(note)
        note["note"] = "Reworded title"
        assert anchor(note) == original
        row = next(row for row in rows(page) if not targets(row))
        existing = row_anchor(row)
        next(block["ledger"] for block in page["content"] if "ledger" in block)[
            "rows"
        ].reverse()
        assert row_anchor(row) == existing
        page = deepcopy(self.pages["hubbard"])
        before = positions(page)["1005-tablei"]
        extra = {
            "id": "values-independent",
            "guide": "Separate check",
            "columns": ["n", "E"],
            "rows": [["2", "-1"]],
        }
        page["content"].insert(before, {"table": extra})
        check_page(page)
        assert positions(page)["1005-tablei"] == before + 1

    def test_reserved_names_and_invalid_table_rows(self):
        for change in (
            lambda n, t, r: n.update(aliases=[n["id"]]),
            lambda n, t, r: n.update(aliases=["comparison-fig2"]),
            lambda n, t, r: n.update(refs=["fig2(z99)"]),
            lambda n, t, r: t.update(row_headers=0),
            lambda n, t, r: t.update(guide="  "),
            lambda n, t, r: t["rows"].append(t["rows"][0]),
            lambda n, t, r: r.pop("id"),
        ):
            page = deepcopy(self.pages["dicke"])
            table = next(b["table"] for b in page["content"] if "table" in b)
            change(
                page["notes"][0], table, next(r for r in rows(page) if not targets(r))
            )
            with self.subTest(change=change), pytest.raises(ValueError):
                check_page(page)

    def test_extended_data_figure_labels(self):
        assert target_label("2502-figed6(g,h)") == "Extended Data Fig. 6(g,h)"
        assert target_label("figed12") == "Extended Data Fig. 12"
        assert target_label("figs6") == "Fig. S6"

    def test_panels_match_individually_and_in_groups(self):
        page = self.pages["thermal-pairing"]
        for label in ("fig1", "fig1(a,b)", "fig1(a-b)", "fig1(a–b)"):
            assert [targets(row) for row in matching_rows(page, [label])] == \
                [["fig1(a)"], ["fig1(b)"]]
        assert len(matching_rows(page, ["fig1(b)"])) == 1
        assert matching_rows(page, ["fig1(c)"]) == []
        for bad in ("fig1(a,a)", "fig1(b-a)", "fig1(,a)"):
            with pytest.raises(ValueError):
                matching_rows(page, [bad])

    def test_grouped_panel_links_reach_the_correct_plots(self):
        page = deepcopy(self.pages["thermal-pairing"])
        note = page["notes"][0]
        note["refs"] = ["fig3(c–d)"]
        view = layout(page)
        assert view["links"]["fig3(c–d)"]["url"] == "#comparison-fig3-c"
        note["refs"] = ["fig3(b,c)"]
        view = layout(page)
        second = next(b for b in view["blocks"] if "comparison-fig3-c" in b["ids"])
        assert note["id"] in [item["entry"]["id"] for item in second["related"]]

    def test_each_relationship_has_two_directions_and_one_visible_link(self):
        keys = {(r["system"], r["id"]): r for r in self.data["records"]}
        assert len(keys) == len(self.data["records"])
        for (system, key), record in keys.items():
            if record["kind"] == "comparison":
                for finding in record["findings"]:
                    assert key in keys[system, finding]["comparisons"]
                for table in record["tables"]:
                    assert table in self.data["tables"][system]
            if record["kind"] == "note":
                for row in record["comparisons"]:
                    assert key in keys[system, row]["findings"]
        for system, page in self.pages.items():
            text = paper_page(
                page, "https://example.org/", "https://example.org/repo", self.tasks
            )
            assert "Compare values" not in text
            for row in rows(page):
                anchor = row_anchor(row)
                line = next(
                    line for line in text.splitlines() if f'id="{anchor}"' in line
                )
                with self.subTest(system=system, anchor=anchor):
                    assert sorted(
                        re.findall(r'class="finding-link" href="#([^"]+)"', line)
                    ) == sorted(keys[system, anchor]["findings"])

    def test_performance_is_searchable_and_independent_of_review(self):
        view = explorer(self.data)
        assert any("0.54234375" in item["search"] for item in view["records"])
        tables = [r for r in view["records"] if r["kind"] == "table"]
        assert len(tables) == sum(map(len, self.data["tables"].values()))
        assert any(r["system"] == "gauge" and "-64.255949" in r["search"] for r in tables)
        # A standalone table can be indexed without a paper target.
        standalone = {
            (system, key)
            for system, group in self.data["tables"].items()
            for key, table in group.items()
            if not targets(table)
        }
        assert standalone
        assert sorted(standalone) == sorted(
            (r["system"], r["id"]) for r in tables if not r["targets"]
        )
        page = deepcopy(self.pages["bose-hubbard"])
        [record] = [
            r
            for r in view["records"]
            if r["system"] == "bose-hubbard" and r["id"] == "note-dispersion-size"
        ]
        assert "68,921" in record["search"]
        assert record["fields"]["performance"] == ["problem-size"]
        assert record["sources"][0]["measurement"] == "dispersion-sites"
        assert not visible_tags(coverage(page)["fig2"], "performance")
        note = next(n for n in notes(page) if n["id"] == record["id"])
        for tags in (
            ["runtime", "algorithm"],
            ["problem-size"],
            ["memory", "algorithm", "s1"],
            ["saved-output"],
        ):
            note["tags"] = tags
            with pytest.raises(ValueError, match="performance"):
                check_page(page)
        note["tags"] = ["problem-size", "saved-output"]
        note["sources"] = [
            {"file": "benchmarks/bose_hubbard/dispersion_and_spectra.py"}
        ]
        with pytest.raises(ValueError, match="saved measurement"):
            check_page(page)

    def test_timing_and_memory_share_a_file_but_require_distinct_metrics(self):
        page = deepcopy(self.pages["trapped-ions"])
        profile = next(
            r for r in self.data["records"] if r["id"] == "note-dipolar-profile"
        )
        for value in ("0.04517 s", "0.9621 s", "1.366 GiB", "5.72 GiB"):
            assert value in profile["evidence"]
        assert sum("measurement" in s for s in profile["sources"]) == 4
        text = paper_page(
            page, "https://example.org/", "https://example.org/repo", self.tasks
        )
        assert text.count(
                'href="https://example.org/repo/blob/main/benchmarks/ions/profile.csv"'
            ) == \
            1
        assert 'profile.py#L28-L75">profile.py, lines 28–75</a>' in text
        finding = next(n for n in notes(page) if n["id"] == profile["id"])
        finding["sources"] = [{"measurement": "gradient-48"}]
        with pytest.raises(ValueError, match="saved measurement.*memory"):
            check_page(page)
        finding["tags"] = ["runtime", "saved-output"]
        finding["limits"] = [page["measurements"]["gradient-48"]]
        with pytest.raises(ValueError, match="invalid comparison limit"):
            check_page(page)

    def test_measurement_selector_must_identify_exactly_one_row(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "values.csv").write_text("n,q,x\n8,0,1\n8,1,1\n")
            source = {"file": "values.csv", "field": "x", "where": {"n": 8, "q": 0}}
            assert scalar(source, root) == 1
            for where in ({"n": 8}, {"q": 2}, {"missing": "1"}, {}, {"n": True}):
                with self.subTest(where=where), pytest.raises(ValueError):
                    scalar(dict(source, where=where), root)

    def test_difference_types_are_shared_and_values_stay_on_records(self):
        view = explorer(self.data)
        filters = {field["name"]: dict(field["options"]) for field in view["filters"]}
        assert "limits" not in filters
        assert "metric" not in filters
        assert filters["reason"].keys() <= tag_config()["groups"]["reason"]["tags"].keys()
        assert "8 vs 16 sites" not in filters["reason"].values()
        row = next(
            r
            for r in view["records"]
            if r["system"] == "charge-order"
            and r["kind"] == "comparison"
            and "1910-fig2" in r["targets"]
        )
        assert "size" in row["fields"]["reason"]
        assert "partial" in row["fields"]["coverage"]
        assert limit_label(row["limits"][0]) == "8 vs 16 sites"
        for item in view["records"]:
            for name, values in item["fields"].items():
                assert set(values) <= filters[name].keys()

    def test_each_task_has_one_index_entry_and_links_from_its_comparisons(self):
        records = self.data["records"]
        ids = [
            key
            for entry in records
            if entry["kind"] != "comparison"
            for key in entry.get("tasks", [])
        ]
        assert sorted(ids) == sorted(self.tasks)
        for key, task in self.tasks.items():
            with self.subTest(task=key):
                page = self.pages[task["page"]]
                links = linked_tasks(page, self.tasks)
                assert any(key in tasks for tasks in links.values())
                assert any(
                        key in r.get("tasks", [])
                        for r in records
                        if r["kind"] == "comparison"
                    )
                for source in task["sources"].values():
                    assert source["url"] in page["urls"].values()

    def test_notes_and_individual_parts_follow_their_targets(self):
        for page in self.pages.values():
            rendered = layout(page)
            for note in notes(page):
                for entry in observations(note):
                    with self.subTest(note=entry["id"]):
                        assert set(targets(entry)) <= rendered["links"].keys()
                        matches = [
                            r
                            for r in self.data["records"]
                            if r["system"] == page["illustration"]
                            and r["url"].endswith("#" + entry["id"])
                        ]
                        assert len(matches) == 1
                        assert matches[0]["targets"] == targets(entry)
        dicke = layout(self.pages["dicke"])
        fig2 = next(b for b in dicke["blocks"] if "comparison-fig2" in b["ids"])
        photon = next(n for n in fig2["attached"] if "fig2(b)" in targets(n))
        assert visible_tags(photon, "scores") == ["s3", "c5"]
        assert "eqa2" in targets(photon)
        windt = layout(self.pages["purification"])
        for ref in ("tableiv", "tablev", "tablevi"):
            block = next(
                b
                for b in windt["blocks"]
                if (
                    "ledger" in b
                    if ref == "tableiv"
                    else "comparison-" + ref in b["ids"]
                )
            )
            attached = block["attached"] + [link["entry"] for link in block["related"]]
            assert any(
                    ref in targets(n) and visible_tags(n, "scores") == ["s4", "c4"]
                    for n in attached
                )
        assert windt["links"]["tableiv"]["url"].startswith("https://arxiv.org/")

    def test_paper_assessments_are_reviewed_separately(self):
        page = deepcopy(self.pages["dicke"])
        assert coverage_counts(self.pages).total == len(self.data["papers"])
        page["papers"][0]["tags"] = ["full"]
        with pytest.raises(ValueError, match="conflicts"):
            coverage_counts({"dicke": page})
        page["papers"][0]["tags"] = []
        with pytest.raises(ValueError, match="reviewed"):
            check_page(page)

    def test_reference_provenance_is_independent_of_coverage(self):
        page = deepcopy(self.pages["geometry"])
        row = next(r for r in rows(page) if r.get("refs"))
        for assessment in ("full", "calculated"):
            page["papers"][0]["tags"] = [assessment]
            row["tags"] = ["matched", "published"]
            check_page(page)
            assert coverage_counts({"test": page}).by_tag[assessment] == 1
            assert visible_tags(row, "ledger") == ["matched", "published"]
            row["tags"] = ["partial", "published"]
            with pytest.raises(ValueError, match="conflicts"):
                coverage_counts({"test": page})

    def test_complete_match_requires_comparisons_at_the_stated_settings(self):
        page = deepcopy(self.pages["geometry"])
        row = next(r for r in rows(page) if r.get("refs"))
        for tags in (["compared", "published"], ["reference"], ["theory"]):
            row["tags"] = tags
            with pytest.raises(ValueError):
                coverage_counts({"test": page})
        row["tags"] = ["matched", "published"]
        row["refs"] = [row["refs"][0] + "(a)"]
        assert coverage_counts({"test": page}).by_tag["full"] == 1
        row["tags"] = ["reference", "published"]
        with pytest.raises(ValueError, match="beside a calculation"):
            check_tags(row, "row", "test")
        row["tags"] = ["matched"]
        page["content"].append({"ledger": {"rows": [{"tags": ["partial"]}]}})
        with pytest.raises(ValueError, match="conflicts"):
            coverage_counts({"test": page})

    def test_a_panel_cannot_classify_another_paper(self):
        page = {
            "papers": [
                {
                    "arxiv": "1234.0001v1",
                    "tags": ["partial"],
                    "references": {"a": "F1"},
                },
                {
                    "arxiv": "1234.0002v2",
                    "tags": ["calculated"],
                    "references": {"b": "F2"},
                },
            ],
            "content": [
                {
                    "ledger": {
                        "rows": [
                            {"refs": ["a"], "tags": ["partial", "size"]},
                            {"refs": ["b"], "tags": ["compared", "published"]},
                        ]
                    }
                }
            ],
        }
        assert paper_badges(page) == []
        assert coverage_counts({"test": page}).by_tag["calculated"] == 1
        page["papers"][1]["tags"] = ["partial"]
        assert paper_badges(page) == ["partial"]

    def test_bad_ledger_declarations_cannot_be_silently_rendered(self):
        for changes in (
            {"tags": []},
            {"tags": ["matched", "partial"]},
            {"tags": ["partial", "size"]},
            {"refs": ["unknown"]},
            {"refs": ["fig5"]},
            {"status": "Partial"},
        ):
            page = deepcopy(self.pages["charge-order"])
            row = coverage(page)["1910-fig2"]
            row.update(changes)
            with self.subTest(changes=changes), pytest.raises(ValueError):
                check_page(page)

    def test_artifacts_must_give_one_unambiguous_value(self):
        with TemporaryDirectory() as directory:
            root = Path(directory) / "benchmarks"
            root.mkdir()
            (root / "summary.json").write_text(
                '{"run": {"count": 8, "flag": true}}', encoding="utf-8"
            )
            (root / "table.csv").write_text("n,x\n8,1\n8,2\n", encoding="utf-8")
            (root.parent / "other.json").write_text('{"x":100}', encoding="utf-8")
            times = {
                "runs": np.zeros((3, 8)),
                "L": np.array(8, dtype=np.int32),
                "flag": np.array(True),
            }
            np.savez(root / "times.npz", **times)
            write_arrays(root / "times.nc", times, {"runs": ("g", "run")})
            for spec in (
                {"file": "summary.json", "field": "run/count"},
                {"file": "table.csv", "field": "n"},
                *(
                    {"file": name, "field": "runs", "axis": 1}
                    for name in ("times.npz", "times.nc")
                ),
                *({"file": name, "field": "L"} for name in ("times.npz", "times.nc")),
            ):
                with self.subTest(source=spec):
                    assert scalar(spec, root) == 8
            for spec in (
                {"file": "../other.json", "field": "x"},
                {"file": "table.csv", "field": "x"},
                {"file": "table.csv", "field": "missing"},
                {"file": "summary.json", "field": "run"},
                {"file": "summary.json", "field": "run/flag"},
                *(
                    {"file": name, **selector}
                    for name in ("times.npz", "times.nc")
                    for selector in (
                        {"field": "runs", "axis": 2},
                        {"field": "runs"},
                        {"field": "flag"},
                        {"field": "missing"},
                        {"field": "L", "axis": 0},
                    )
                ),
            ):
                with self.subTest(source=spec), pytest.raises(ValueError):
                    scalar(spec, root)


class AuditTest(unittest.TestCase):
    def test_independent_audit_is_separate_from_credit_and_review(self):
        base = read(DATA / "lgt/sala_2018_lgt.yml")
        base.pop("audit", None)
        report = {
            "date": "2026-12-19",
            "by": "Independent reviewer",
            "verdict": "findings",
            "report": "https://example.org/report",
            "digest": audit_digest(base, ROOT / "benchmarks"),
        }
        base["audit"] = report
        validate_subject(base, "gauge.yml")
        resolve_audit(base, ROOT / "benchmarks")
        pages = catalog()
        work = queue(pages)["tasks"]
        audited = dict(pages, gauge=dict(pages["gauge"], audit=base["audit"]))
        data = explore_data(audited, work)
        assert data["audits"]["gauge"]["state"] == "findings"
        assert "digest" not in data["audits"]["gauge"]
        assert data["records"] == explore_data(pages, work)["records"]

    def test_claims_and_cited_data_outdate_an_audit_but_code_does_not(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        (root / "gap.csv").write_text("N,gap\n8,0.12\n")
        (root / "run.py").write_text("N = 8\n")
        base = "https://example.org/blob/main/benchmarks/"
        record = {"result": f"Gap 0.12 in [data]({base}gap.csv), [code]({base}run.py)"}
        resolve_audit(record, root)
        assert "audit" not in record
        audit = {
            "date": "2026-12-19",
            "by": "A. Reader",
            "verdict": "findings",
            "report": "https://example.org/report",
            "digest": audit_digest(record, root),
        }

        def state(**changes):
            page = {**record, "audit": audit, **changes}
            resolve_audit(page, root)
            return page["audit"]["state"]

        assert state() == "findings"
        (root / "run.py").write_text("N = 10\n")
        assert state() == "findings"
        assert state(result=record["result"] + ".") == "changed"
        (root / "gap.csv").write_text("N,gap\n8,0.13\n")
        assert state() == "changed"

    def test_compressed_table_has_its_own_audit_digest(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        path = root / "data.csv.gz"
        path.write_bytes(b"first")
        record = {"result": "[Evidence](benchmarks/data.csv.gz)"}
        digest = audit_digest(record, root)
        (root / "data.csv").write_text("Different table")
        assert audit_digest(record, root) == digest
        path.write_bytes(b"second")
        assert audit_digest(record, root) != digest


class NewPaperTest(unittest.TestCase):
    """A paper arrives as one record. No list, sidebar entry or table names it."""

    def test_a_new_record_reaches_every_derived_view(self):
        before = catalog()
        total = coverage_counts(before).total
        record = (DATA / "impurities/mochida_2024_cavity_kondo.yml").read_text(
            encoding="utf-8"
        )
        for old, new in (
            ("illustration: cavity-kondo\n", "illustration: new-paper\n"),
            ("arxiv: 2404.14148v1\n", "arxiv: 2404.99999v1\n"),
            ("label: Cavity Kondo effect\norder: 180\n", "label: New paper\n"),
        ):
            assert record.count(old) == 1
            record = record.replace(old, new)
        with TemporaryDirectory() as root:
            data = Path(root) / "benchmarks"
            shutil.copytree(DATA, data)
            (data / "impurities/new_2099_paper.yml").write_text(
                record, encoding="utf-8"
            )
            catalog.cache_clear()
            self.addCleanup(catalog.cache_clear)
            with (
                mock.patch("benchmark_data.DATA", data),
                mock.patch("benchmark_pages.DATA", data),
            ):
                pages = catalog()
                index = overview(pages, grouped_notes(pages))
                sidebar = navigation(pages)
                table = comparisons(site=True)
                counts = coverage_counts(pages)

        # A record without `order` follows the existing ones.
        assert list(pages) == [*before, "new-paper"]
        assert sidebar[list(read(DATA / "index.yml")["groups"]).index("impurities")][
                "Spin impurities"
            ][-2:] == \
            [
                {
                    "Cavity Kondo effect": "benchmarks/impurities/mochida_2024_cavity_kondo.md"
                },
                {"New paper": "benchmarks/impurities/new_2099_paper.md"},
            ]
        assert "**New paper**" in index
        assert "](impurities/new_2099_paper.md)" in index
        assert counts.total == total + 1
        assert f"**{total + 1} papers**" in index
        # Its rows join the section named by `comparison.section`.
        assert table.count("| Cavity-enhanced Kondo (`2404.14148`) |") == 2
        assert table.count("\n## ") == comparisons(site=True).count("\n## ")


class QueueTest(unittest.TestCase):
    def setUp(self):
        self.protocol = read(DATA / "protocol.yml")
        self.page = {
            "path": "demo/chain.md",
            "label": "A chain",
            "illustration": "chain",
            "papers": [
                {
                    "arxiv": "2404.14148v1",
                    "authors": "Example",
                    "references": {"fig2": "S3.F2"},
                }
            ],
            "content": [{"section": "A small chain", "id": "chain-result"}],
        }
        self.page["urls"] = sources(self.page)
        self.run = {
            "group": "size",
            "page": "chain",
            "anchor": "chain-result",
            "refs": ["fig2(a)"],
            "needs": "compute",
            "target": {"sites": 100},
            "baseline": {"sites": 20},
            "observables": ["gap"],
            "compare": "Compare gaps at equal filling.",
        }
        self.spec = {
            "title": "Queue",
            "intro": "Start here.",
            "groups": {"size": "Lattice size"},
            "runs": {"chain-gap": self.run},
            "checks": {},
            "questions": "Questions.",
        }
        self.result = {
            "evidence": "https://example.org/run/1",
            "finding": "The difference is within reading error.",
        }

    def tasks(self):
        return build_queue({"chain": self.page}, self.spec, self.protocol)["tasks"]

    def test_one_setting_drives_the_row_task_and_export(self):
        self.page["measurements"] = {
            "chain": {"metric": "sites", "local": 20, "paper": 120}
        }
        row = {
            "item": "Fig. 2",
            "description": "Gap",
            "tags": ["partial"],
            "limits": ["chain"],
            "refs": ["fig2"],
        }
        self.page["content"].append({"ledger": {"rows": [row]}})
        self.run["baseline"] = {"sites": {"measurement": "chain", "side": "local"}}
        resolve_measurements(self.page, DATA)
        for sites in (20, 40):
            self.page["measurements"]["chain"]["local"] = sites
            task = self.tasks()["chain-gap"]
            assert task["baseline"]["sites"] == sites
            assert task["target"]["sites"] == 100
            assert "size" in task["tags"]
            assert limit_label(row["limits"][0]) == f"{sites} vs 120 sites"
            [entry, _] = explore_data({"chain": self.page}, {"chain-gap": task})[
                "records"
            ]
            assert entry["limits"][0]["local"] == sites
        self.run["baseline"]["sites"]["measurement"] = "unknown"
        with pytest.raises(ValueError, match="unknown measurement"):
            self.tasks()

    def test_completed_run_does_not_change_the_original_comparison(self):
        row = {"refs": ["fig2"], "description": "Gap", "tags": ["partial", "size"]}
        self.page["papers"][0]["tags"] = ["partial"]
        self.page["content"].append({"ledger": {"rows": [row]}})
        check_page(self.page)
        assert row["item"] == "Fig. 2"
        assert "partial" in self.tasks()["chain-gap"]["tags"]
        self.run["result"] = {**self.result, "outcome": "matched"}
        after = self.tasks()["chain-gap"]
        assert "done" in after["tags"]
        assert "matched" in after["tags"]
        assert "partial" not in after["tags"]
        assert row["tags"] == ["partial", "size"]

    def test_equal_measurements_on_other_targets_cannot_supply_a_task(self):
        self.page["measurements"] = {
            name: {"metric": "sites", "local": 20} for name in ("chain", "different")
        }
        self.page["content"].append(
            {
                "ledger": {
                    "rows": [
                        {"refs": ["fig2"], "limits": ["chain"]},
                        {"id": "coverage-other", "limits": ["different"]},
                    ]
                }
            }
        )
        resolve_measurements(self.page, DATA)
        self.run["baseline"] = {"sites": {"measurement": "different", "side": "local"}}
        with pytest.raises(ValueError, match="unknown measurement"):
            self.tasks()

    def test_deferred_run_preserves_evidence_without_requesting_work(self):
        self.run["deferred"] = "Revisit if a longer chain is needed."
        self.run["result"] = {
            **self.result,
            "outcome": "partial",
            "limits": "The chain has only 20 sites.",
        }
        data = build_queue({"chain": self.page}, self.spec, self.protocol)
        task = data["tasks"]["chain-gap"]
        assert task["status"] == "deferred"
        assert task["target"] == self.run["target"]
        assert "deferred" in task["tags"]
        assert "partial" in task["tags"]
        assert {"run", "done"}.isdisjoint(task["tags"])
        html = checklist(data)
        assert 'id="task-chain-gap"' in html
        assert self.run["deferred"] in html
        assert self.result["evidence"] in html
        assert 'id="prompt-chain-gap"' not in html
        assert "chain-gap" not in checklist(data, site=False)
        self.run["result"]["outcome"] = "matched"
        with pytest.raises(ValueError, match="completed run"):
            self.tasks()
        del self.run["deferred"]
        assert self.tasks()["chain-gap"]["status"] == "done"

    def test_validate_instead_of_silently_dropping_an_entry(self):
        original = deepcopy(self.run)
        for key, value in (
            ("group", "missing"),
            ("page", "missing"),
            ("anchor", "missing"),
            ("refs", ["fig9"]),
            ("refs", ["fig2", "fig2"]),
            ("refs", []),
            ("target", {}),
            ("baseline", {"spins": 2}),
            ("target", {"size": True}),
            ("target", {"size": float("nan")}),
            ("needs", "gpu"),
            ("observables", [" "]),
            ("issue", True),
            ("proposed_by", []),
            ("proposed_by", [{"name": "Pat", "github": "pat"}] * 2),
            ("deferred", " "),
            ("done", True),
            ("status", "closed"),
            ("compare", ""),
        ):
            with (
                self.subTest(key=key, value=value),
                pytest.raises(ValueError, match="chain-gap"),
            ):
                self.spec["runs"]["chain-gap"] = {**original, key: value}
                self.tasks()
        self.spec["runs"]["chain-gap"] = original
        self.spec["checks"]["chain-gap"] = {
            k: v for k, v in original.items() if k != "group"
        }
        with pytest.raises(ValueError, match="duplicate task ID"):
            self.tasks()

    def test_classification_requires_evidence_and_respects_the_scope(self):
        for result in (
            {"outcome": "matched"},
            {**self.result, "outcome": "verified"},
            {**self.result, "outcome": "partial"},
            {**self.result, "outcome": "matched", "evidence": "later"},
        ):
            with self.subTest(result=result), pytest.raises(ValueError):
                self.run["result"] = result
                self.tasks()
        for outcome in ("partial", "inferred", "open", "matched"):
            with self.subTest(outcome=outcome):
                self.run["result"] = {
                    **self.result,
                    "outcome": outcome,
                    "limits": "This panel only.",
                }
                assert self.tasks()["chain-gap"]["status"] == \
                    ("done" if outcome == "matched" else "open")

    def test_queue_links_back_to_the_source_of_a_question(self):
        self.page["notes"] = [{
            "id": "note-gap",
            "note": "The gap",
            "refs": ["fig2"],
            "question": {"id": "check-gap", "needs": "source",
                         "target": {"sites": 100}, "observables": ["gap"]},
            "next_check": "Check the [chain](#chain-result) and [paper](https://example.org/#a).",
        }]
        data = build_queue({"chain": self.page}, self.spec, self.protocol)
        for site, dest in [(True, "demo/chain.md"), (False, "https://sirui-lu.com/gaussianx/benchmarks/demo/chain/")]:
            page = checklist(data, site=site)
            assert f"[chain]({dest}#chain-result)" in page
            assert "[paper](https://example.org/#a)" in page
        assert "](#chain-result)" in data["tasks"]["check-gap"]["compare"]

    def test_question_follows_its_note_through_review(self):
        question = {
            "id": "check-gap",
            "needs": "source",
            "target": {"sites": 100},
            "observables": ["gap"],
        }
        note = {
            "id": "note-gap",
            "note": "The gap",
            "question": question,
            "refs": ["fig2"],
        }
        self.page["notes"] = [note]
        with pytest.raises(ValueError, match="The gap"):
            self.tasks()
        note["next_check"] = "Find the plotted lattice size."
        assert self.tasks()["check-gap"]["compare"] == note["next_check"]
        assert "open" in item_tags(note)
        question["result"] = {**self.result, "outcome": "verified"}
        assert self.tasks()["check-gap"]["status"] == "done"
        assert "open" not in item_tags(note)
        question["result"]["outcome"] = "matched"
        with pytest.raises(ValueError, match="verified"):
            self.tasks()

    def test_paper_links_in_questions_survive_copying_to_prompts_and_reports(self):
        note = {
            "id": "note-gap",
            "note": "The gap",
            "refs": ["fig2"],
            "question": {
                "id": "check-gap",
                "needs": "source",
                "target": {"sites": 100},
                "observables": ["gap"],
            },
            "next_check": "Read the [data](#chain-result) and [paper](https://arxiv.org/abs/2404.14148v1).",
        }
        self.page["notes"] = [note]
        data = build_queue({"chain": self.page}, self.spec, self.protocol)
        task = data["tasks"]["check-gap"]
        for text in (
            contribution_prompt("check-gap", task, data["protocol"]),
            report_fields("check-gap", task, data["protocol"])["Claim"],
        ):
            assert "](https://sirui-lu.com/gaussianx/benchmarks/demo/chain/#chain-result)" in text
            assert "](https://arxiv.org/abs/2404.14148v1)" in text
        assert task["compare"] == note["next_check"]
        assert "](#chain-result)" in note["next_check"]

    def test_panel_ranges_keep_gaps_and_panel_letters(self):
        names = ["Fig. " + i for i in ["2", "3", "4", "6", "7", "8", "10(b)"]]
        assert panels(names) == "Figs. 2–4, 6–8, 10(b)"
        assert panels(["Table I", "Table II"]) == "Table I, Table II"

    def test_contributor_report_matches_the_protocol(self):
        data = queue(catalog())
        spec = data["protocol"]
        form = report_form(spec)
        inputs = {b["id"]: b for b in form["body"] if "id" in b}
        assert set(inputs) == {"claim", "evidence", "comparison", "limits"}
        for name, hint in spec["fields"].items():
            field = inputs[name.lower()]
            assert field["validations"]["required"]
            assert field["attributes"]["description"] == hint
        for key, task in data["tasks"].items():
            with self.subTest(task=key):
                fields = report_fields(key, task, spec)
                claim = fields["Claim"]
                query = parse_qs(urlsplit(report_link(key, task, claim)).query)
                assert query["template"] == ["reproduction.yml"]
                assert query["claim"] == [claim]
                assert key in query["title"][0]
                for source in task["sources"].values():
                    assert source["arxiv"] in claim
                    assert source["panel"] in claim
                    assert "/" + source["arxiv"] + "#" in source["url"]

    def test_prompts_follow_open_tasks_and_their_sources(self):
        data = queue(catalog())
        prompts = {
            key: unescape(text)
            for key, text in re.findall(
                r'id="prompt-([^"]+)"[^>]*>(.*?)</textarea>', checklist(data), re.DOTALL
            )
        }
        for key, task in data["tasks"].items():
            with self.subTest(key=key):
                if task["status"] != "open":
                    assert key not in prompts
                    continue
                prompt = prompts[key]
                assert prompt == contribution_prompt(key, task, data["protocol"])
                expected = task["compare"].replace("](#", f"]({public_page(task['path'])}#")
                assert expected in prompt
                assert settings(task["target"]) in prompt
                if "baseline" in task:
                    assert settings(task["baseline"]) in prompt
                for source in task["sources"].values():
                    assert "/abs/" + source["arxiv"] in prompt
                assert data["protocol"]["needs"][task["needs"]]["evidence"] in prompt
                assert f"benchmarks/contributions/{key}-" in prompt
                assert "benchmark_pages.py --check" in prompt

    def test_evidence_keeps_credit_and_review_separate(self):
        self.run["proposed_by"] = [{"name": "A & B"}]
        before = build_queue({"chain": self.page}, self.spec, self.protocol)
        item = {
            "task": "chain-gap",
            "comparison": "The gap is < 0.1.",
            "limits": "Only 20 sites.",
            "contributors": [{"name": "C", "github": "reader"}],
            "evidence": "benchmarks/data.csv#L2",
            "file": "benchmarks/contributions/chain-gap-first.yml",
        }
        with (
            patch("benchmark_queue.read", side_effect=[self.spec, self.protocol]),
            patch(
                "benchmark_queue.load_contributions", return_value={"chain-gap": [item]}
            ),
        ):
            after = queue({"chain": self.page})
        assert checklist(before, site=False) == checklist(after, site=False)
        task = after["tasks"]["chain-gap"]
        assert task["status"] == "open"
        assert "result" not in task
        assert task["contributions"] == [item]
        html = checklist(after)
        for text in (
            "Proposed by",
            "A &amp; B",
            "/reader",
            "/blob/main/" + item["evidence"],
            "gap is &lt; 0.1.",
            "Only 20 sites.",
        ):
            assert text in html

        self.run["result"] = {**self.result, "outcome": "matched"}
        closed = build_queue({"chain": self.page}, self.spec, self.protocol)
        assert 'id="prompt-chain-gap"' not in checklist(closed)

    def test_protocol_must_describe_all_outcomes_and_evidence_types(self):
        for group, key in (
            ("needs", "source"),
            ("fields", "Comparison"),
            ("outcomes", "partial"),
        ):
            spec = deepcopy(report_spec(self.protocol))
            spec[group].pop(key)
            with self.subTest(key=key), pytest.raises(ValueError, match=key):
                msgspec.convert(spec, type=Report)

