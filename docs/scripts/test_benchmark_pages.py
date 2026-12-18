"""Offline tests for the guide. Only the documentation dependencies are needed."""

import re
import unittest
from copy import deepcopy
from itertools import pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlsplit

from benchmark_data import DATA, anchor, catalog, check_page, notes, read, sources
from benchmark_pages import (
    checklist,
    codes,
    comparisons,
    grouped_notes,
    link_sources,
    panels,
    paper_page,
    report_fields,
    report_form,
    report_link,
)
from benchmark_queue import build_queue, queue, resolved


class BenchmarkPagesTest(unittest.TestCase):
    def test_optional_independent_scores(self):
        for fields, expected in (
            ({}, []),
            ({"severity": 1}, ["s1"]),
            ({"confidence": 2}, ["c2"]),
            ({"question": {}}, ["unresolved"]),
            (
                {"severity": 4, "confidence": 3, "question": {}},
                ["s4", "c3", "unresolved"],
            ),
        ):
            with self.subTest(fields=fields):
                note = {"note": "Peak widths", **fields}
                check_page({"path": "example.md", "content": [note]})
                self.assertEqual(codes(note), expected)

    def test_scores_and_titles(self):
        for field in ("severity", "confidence"):
            for value in (0, 6, 1.5, True, "2"):
                with (
                    self.subTest(field=field, value=value),
                    self.assertRaises(ValueError),
                ):
                    check_page(
                        {"path": "test.md", "content": [{"note": "X", field: value}]}
                    )
        with self.assertRaisesRegex(ValueError, "duplicate note title"):
            check_page(
                {
                    "path": "test.md",
                    "content": [
                        {"note": "Peak widths"},
                        {"figure": {"notes": [{"note": "Peak widths!"}]}},
                    ],
                }
            )

    def test_open_notes_have_one_destination(self):
        pages = catalog()
        questions = grouped_notes(pages)["unresolved"]
        text = (
            checklist(queue(pages))
            .split("## Open questions", 1)[1]
            .split("## Reviewed results", 1)[0]
        )
        self.assertEqual(len(questions), text.count('class="queue-task"'))
        for page in pages.values():
            for note in notes(page):
                url = f"{page['path']}#{anchor(note)}"
                self.assertEqual(
                    text.count(f"]({url})"),
                    int("question" in note and not resolved(note["question"])),
                    url,
                )

    def test_paper_sections_nest_under_one_title(self):
        for page in catalog().values():
            with self.subTest(path=page["path"]):
                text = paper_page(
                    page, "https://example.org/", "https://example.org/repo"
                )
                headings = re.findall(r"^(#+) ", text, flags=re.MULTILINE)
                self.assertEqual(headings.count("#"), 1)
                self.assertEqual(headings[0], "#")
                for parent, child in pairwise(headings):
                    self.assertLessEqual(len(child), len(parent) + 1)

    def test_versioned_sources_and_pdf_fallback(self):
        page = {
            "path": "test.md",
            "papers": [
                {"arxiv": "2404.14148v1", "references": {"eq13": "S2.E13"}},
                {"arxiv": "2103.05530v1", "references": {"tablei": "page=22"}},
            ],
        }
        self.assertEqual(
            sources(page),
            {
                "eq13": "https://arxiv.org/html/2404.14148v1#S2.E13",
                "tablei": "https://arxiv.org/pdf/2103.05530v1#page=22",
            },
        )
        page["papers"][1]["references"]["eq13"] = "page=4"
        with self.assertRaisesRegex(ValueError, "duplicate reference"):
            sources(page)

    def test_comparisons_follow_the_papers(self):
        page = catalog()["chiral"]
        refs = []
        for block in page["content"]:
            figure = block.get("figure", {})
            if "paper" in figure and "calculation" in figure:
                refs.append(figure["paper"]["ref"])
        self.assertEqual(
            refs,
            ["0904-fig3", "1308-fig2", "1308-fig3"]
            + [f"1405-fig{i}" for i in (2, 3, 4, 5, 7, 8, 9, 10, 12, 12, 12, 13)],
        )
        text = paper_page(page, "https://example.org/", "https://example.org/repo")
        self.assertIn("### Fig. 4 · Phase diagram { #wahl-2014-fig-4 }", text)
        self.assertIn("#### Top · Boundary spectrum { #wahl-2014-fig-12-top }", text)
        self.assertIn(
            '<a id="fig-1-critical-correlations-and-the-gapped-crossover">', text
        )

    def test_a_schematic_has_no_calculation_and_a_check_has_no_paper(self):
        page = catalog()["dispersion"]
        text = paper_page(page, "https://example.org/", "https://example.org/repo")
        blocks = text.split('<div class="fig-pair"')[1:]
        self.assertIn("fig-paper", blocks[0])
        self.assertNotIn("fig-calculation", blocks[0])
        self.assertNotIn("fig-paper", blocks[1])
        self.assertIn("fig-pair-caption", blocks[1])
        for block in blocks[:2]:
            self.assertIn("fig-pair-grid single", block)
        with self.assertRaisesRegex(ValueError, "single paper image"):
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
                            self.assertIn(f"/{arxiv[1]}v", url)

    def test_units_links_use_the_verified_equation_groups(self):
        # The PDF's A17 is displayed as 46 in HTML. Its first row contains the term.
        page = catalog()["cavity-kondo"]
        html = paper_page(page, "https://example.org/", "https://example.org/repo")
        for label, key, target in (
            ("12", "eq12", "S2.EGx9"),
            ("13", "eq13", "S2.E13"),
            ("A17", "eqa17", "A1.EGx34"),
        ):
            self.assertIn(f"[({label})][{key}]", html)
            self.assertIn(
                f"[{key}]: https://arxiv.org/html/2404.14148v1#{target}", html
            )

    def test_duplicate_keys_cannot_silently_replace_a_source(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "duplicate.yml"
            path.write_text(
                "references:\n  eq13: S2.E13\n  eq13: S2.E14\n", encoding="utf-8"
            )
            with self.assertRaisesRegex(ValueError, "duplicate key"):
                read(path)

    def test_comparison_table_shares_the_paper_links(self):
        url = catalog()["spins"]["urls"]["2204-eq21"]
        self.assertIn(f"[spins.2204-eq21]: {url}", comparisons())
        with self.assertRaisesRegex(ValueError, "missing arXiv reference"):
            link_sources("[Eq. (99)][missing]", {}, "example.yml")

    def test_comparison_table_links_to_files_directories_and_local_panels(self):
        from guide_pages import _rewrite_links

        guide = _rewrite_links(
            comparisons(), "benchmarks/README.md", "benchmarks/table.md"
        )
        self.assertIn("/tree/main/benchmarks/impurity/quench)", guide)
        self.assertIn("/blob/main/benchmarks/impurity/quench.py)", guide)
        self.assertIn("(gaussian_tn/kraus_wahl_gfpeps.md#wahl-2014-fig-4)", guide)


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
            ("done", True),
            ("status", "closed"),
            ("compare", ""),
        ):
            with (
                self.subTest(key=key, value=value),
                self.assertRaisesRegex(ValueError, "chain-gap"),
            ):
                self.spec["runs"]["chain-gap"] = {**original, key: value}
                self.tasks()
        self.spec["runs"]["chain-gap"] = original
        self.spec["checks"]["chain-gap"] = {
            k: v for k, v in original.items() if k != "group"
        }
        with self.assertRaisesRegex(ValueError, "duplicate task ID"):
            self.tasks()

    def test_classification_requires_evidence_and_respects_the_scope(self):
        for result in (
            {"outcome": "matched"},
            {**self.result, "outcome": "verified"},
            {**self.result, "outcome": "partial"},
            {**self.result, "outcome": "matched", "evidence": "later"},
        ):
            with self.subTest(result=result), self.assertRaises(ValueError):
                self.run["result"] = result
                self.tasks()
        for outcome in ("partial", "inferred", "open", "matched"):
            with self.subTest(outcome=outcome):
                self.run["result"] = {
                    **self.result,
                    "outcome": outcome,
                    "limits": "This panel only.",
                }
                self.assertEqual(
                    self.tasks()["chain-gap"]["status"],
                    "done" if outcome == "matched" else "open",
                )

    def test_question_follows_its_note_through_review(self):
        question = {
            "id": "check-gap",
            "needs": "source",
            "refs": ["fig2"],
            "target": {"sites": 100},
            "observables": ["gap"],
        }
        note = {"note": "The gap", "question": question}
        self.page["content"].append(note)
        with self.assertRaisesRegex(ValueError, "The gap"):
            self.tasks()
        note["next_check"] = "Find the plotted lattice size."
        self.assertEqual(self.tasks()["check-gap"]["compare"], note["next_check"])
        self.assertIn("unresolved", codes(note))
        question["result"] = {**self.result, "outcome": "verified"}
        self.assertEqual(self.tasks()["check-gap"]["status"], "done")
        self.assertNotIn("unresolved", codes(note))
        question["result"]["outcome"] = "matched"
        with self.assertRaisesRegex(ValueError, "verified"):
            self.tasks()

    def test_panel_ranges_keep_gaps_and_panel_letters(self):
        names = ["Fig. " + i for i in ["2", "3", "4", "6", "7", "8", "10(b)"]]
        self.assertEqual(panels(names), "Figs. 2–4, 6–8, 10(b)")
        self.assertEqual(panels(["Table I", "Table II"]), "Table I, Table II")

    def test_contributor_report_matches_the_protocol(self):
        data = queue(catalog())
        spec = data["protocol"]
        form = report_form(spec)
        inputs = {b["id"]: b for b in form["body"] if "id" in b}
        self.assertEqual(set(inputs), {"claim", "evidence", "comparison", "limits"})
        for name, hint in spec["fields"].items():
            field = inputs[name.lower()]
            self.assertTrue(field["validations"]["required"])
            self.assertEqual(field["attributes"]["description"], hint)
        for key, task in data["tasks"].items():
            with self.subTest(task=key):
                fields = report_fields(key, task, spec)
                claim = fields["Claim"]
                query = parse_qs(urlsplit(report_link(key, task, claim)).query)
                self.assertEqual(query["template"], ["reproduction.yml"])
                self.assertEqual(query["claim"], [claim])
                self.assertIn(key, query["title"][0])
                for source in task["sources"].values():
                    self.assertIn(source["arxiv"], claim)
                    self.assertIn(source["panel"], claim)
                    self.assertIn("/" + source["arxiv"] + "#", source["url"])

    def test_protocol_must_describe_all_outcomes_and_evidence_types(self):
        for group, key in (
            ("needs", "source"),
            ("fields", "Comparison"),
            ("outcomes", "partial"),
        ):
            saved = self.protocol["report"][group].pop(key)
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                self.tasks()
            self.protocol["report"][group][key] = saved


if __name__ == "__main__":
    unittest.main()
