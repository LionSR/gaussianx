"""Offline tests for the guide. Only the documentation dependencies are needed."""

import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmark_data import anchor, catalog, check_page, notes, read, sources
from benchmark_pages import (
    checklist,
    codes,
    comparisons,
    grouped_notes,
    link_sources,
    paper_page,
)


class BenchmarkPagesTest(unittest.TestCase):
    def test_optional_independent_scores(self):
        for fields, expected in (
            ({}, []),
            ({"severity": 1}, ["s1"]),
            ({"confidence": 2}, ["c2"]),
            ({"open": True}, ["unresolved"]),
            (
                {"severity": 4, "confidence": 3, "open": True},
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
        queue = checklist(pages, questions).split("### Open questions", 1)[1]
        for page in pages.values():
            for note in notes(page):
                url = f"{page['path']}#{anchor(note)}"
                self.assertEqual(
                    queue.count(f"]({url})"), int(note.get("open", False)), url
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
                for parent, child in zip(headings, headings[1:]):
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


if __name__ == "__main__":
    unittest.main()
