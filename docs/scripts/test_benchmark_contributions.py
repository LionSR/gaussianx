"""Offline checks for attribution and unreviewed benchmark evidence."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import msgspec
import yaml
from benchmark_contributions import Credits, finding_sources, load_contributions


class CreditTest(unittest.TestCase):
    def test_credit_schema_is_shared_with_proposals(self):
        authors = [
            {"name": "J. Chen"},
            {
                "name": "Renée Lai",
                "github": "r-lai",
                "orcid": "0000-0002-1825-0097",
                "affiliation": "University A",
            },
            {"name": "李明", "orcid": "0000-0002-1694-233X"},
        ]
        credits = msgspec.convert(authors, type=Credits)
        self.assertEqual(msgspec.to_builtins(credits), authors)

    def test_credit_fields(self):
        for bad in (
            [],
            [{}],
            [{"name": "   "}],
            [{"name": "<b>J</b>"}],
            [{"name": "J", "email": "a@example.org"}],
            [{"name": "J", "affiliation": " "}],
            *(
                [{"name": "J", "github": value}]
                for value in ("@sam", "a--b", "-a", "b-", "a" * 40, "a/b", "a\n")
            ),
            *(
                [{"name": "J", "orcid": value}]
                for value in (
                    "0000-0002-1825-0098",
                    "0000000218250097",
                    "0000-0002-1694-233x",
                )
            ),
        ):
            with self.subTest(bad=bad), self.assertRaises(msgspec.ValidationError):
                msgspec.convert(bad, type=Credits)


class SubmissionTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("benchmark_contributions.ROOT", self.root))
        self.directory = self.root / "benchmarks/contributions"
        self.tasks = {"check-gap": {"status": "open"}}
        self.record = {
            "task": "check-gap",
            "evidence": "https://example.org/data#L3",
            "comparison": "The gap agrees within 0.02 for 0<q<1 (Fig. 1), with E>0.",
            "limits": "Only the 4 × 4 lattice.",
        }

    def write(self, name="gap.yml", **changes):
        self.directory.mkdir(parents=True, exist_ok=True)
        path = self.directory / name
        path.write_text(yaml.safe_dump({**self.record, **changes}), encoding="utf-8")
        return path

    def load(self):
        return load_contributions(self.tasks, self.directory)

    def test_order_and_anonymous_submission(self):
        self.assertEqual(self.load(), {})
        self.write("second.yml")
        person = [{"name": "Maya", "github": "mai-y"}]
        source = "benchmarks/data.csv"
        (self.root / source).write_text("n,E\n2,0.2\n4,0.1\n")
        self.write("first.yml", contributors=person, evidence=source + "#L2-L3")
        self.assertEqual(
            self.load(),
            {
                "check-gap": [
                    {
                        **self.record,
                        "file": "benchmarks/contributions/first.yml",
                        "contributors": person,
                        "evidence": source + "#L2-L3",
                    },
                    {**self.record, "file": "benchmarks/contributions/second.yml"},
                ]
            },
        )
        self.assertEqual(self.tasks, {"check-gap": {"status": "open"}})

    def test_invalid_slug_and_linked_submission(self):
        source = self.write("Bad Name.yml")
        with self.assertRaisesRegex(ValueError, "filename"):
            self.load()
        moved = source.rename(self.root / "other.yml")
        (self.directory / "linked.yml").symlink_to(moved)
        with self.assertRaisesRegex(ValueError, "regular contribution"):
            self.load()

    def test_existing_file_requires_a_real_row(self):
        source = self.root / "table.csv"
        source.write_text("N,gap\n2,0.12\n")
        for line in ("#L3", "#L1-L3"):
            self.write("gap.yaml", evidence=source.name + line)
            with self.assertRaisesRegex(ValueError, "table.csv has no line 3"):
                self.load()

    def test_unknown_or_missing_fields(self):
        for change in (
            {"task": "missing"},
            {"outcome": "matched"},
            {"status": "done"},
            {"comparison": "{tag:matched}"},
            {"comparison": " "},
            {"limits": None},
            {"limits": "[link](https://example.org)"},
            {"contributors": []},
            {"contributors": [{"name": "A"}] * 2},
            {
                "contributors": [
                    {"name": n, "orcid": "0000-0002-1825-0097"} for n in ("A", "B")
                ]
            },
            {
                "contributors": [
                    {"name": "A", "github": "Sam"},
                    {"name": "B", "github": "sam"},
                ]
            },
        ):
            with (
                self.subTest(change=change),
                self.assertRaisesRegex(ValueError, "gap.yml"),
            ):
                self.write(**change)
                self.load()

    def test_evidence(self):
        for value in (
            "http://example.org/x",
            "https:///x",
            "https://user:pass@example.org",
            "https://example.org:a",
            "https://a.org https://b.org",
            "https://bad%20host/evidence.csv",
            "https://..",
            "https://example.org/a](file:x)",
            "/etc/hosts",
            "../gap.yml",
            "benchmarks/contributions/../missing",
            "missing.csv",
            "benchmarks/contributions",
            "benchmarks/contributions/gap.yml#L3-L1",
        ):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "gap.yml"),
            ):
                self.write(evidence=value)
                self.load()

    def test_reject_external_link(self):
        outside = Path(self.enterContext(TemporaryDirectory())) / "private.csv"
        outside.write_text("external")
        (self.root / "data.csv").symlink_to(outside)
        self.write(evidence="data.csv")
        with self.assertRaises(ValueError):
            self.load()

    def test_invalid_yaml_and_duplicate_keys(self):
        path = self.write()
        for content in ("[", "task: a\ntask: b\n", "task: check-gap\n"):
            with (
                self.subTest(content=content),
                self.assertRaisesRegex(ValueError, "gap.yml"),
            ):
                path.write_text(content)
                self.load()

    def test_duplicate_files(self):
        self.write()
        self.write("new.yml")
        with self.assertRaisesRegex(ValueError, "duplicate contribution"):
            self.load()

    def test_submission_id_does_not_depend_on_yaml_extension(self):
        self.write()
        self.write("gap.yaml", limits="A different limit")
        with self.assertRaisesRegex(ValueError, "duplicate submission id"):
            self.load()

    def test_only_the_selected_submission_supplies_public_credit(self):
        person = [{"name": "A & B", "github": "ab"}]
        self.write("anon.yml")
        self.write("named.yaml", comparison="A different result", contributors=person)
        task = self.tasks["check-gap"]
        task.update(
            page="chain",
            sources={"fig2(a)": {}},
            contributions=self.load()["check-gap"],
        )
        entry = {
            "id": "note-gap",
            "refs": ["fig2(a,b)"],
            "sources": [{"submission": "named"}],
        }
        page = {"illustration": "chain", "path": "chain.md", "notes": [entry]}

        def linked():
            return finding_sources(page, self.tasks)["note-gap"][0]

        self.assertEqual(linked()["contributors"], person)
        self.assertEqual(linked()["file"], "benchmarks/contributions/named.yaml")
        self.assertEqual(task["status"], "open")
        entry["sources"] = [{"submission": "anon"}]
        self.assertNotIn("contributors", linked())
        entry["refs"] = ["fig2(b)"]
        with self.assertRaisesRegex(ValueError, "different target"):
            linked()
        entry.update(refs=["fig2"], question={"id": "another-task"})
        with self.assertRaisesRegex(ValueError, "different target or task"):
            linked()
        page["illustration"] = "other"
        with self.assertRaisesRegex(ValueError, "unknown submission"):
            linked()

    def test_original_commit_is_a_citation_even_for_a_retired_file(self):
        commit = {"commit": "a" * 40, "file": "old/report.md#L7-L9"}
        note = {"id": "note-example", "sources": [commit]}
        page = {"path": "chain.md", "illustration": "chain", "notes": [note]}
        self.assertEqual(finding_sources(page, {}), {"note-example": [commit]})
        for sources in (
            [dict(commit, commit="a" * 7)],
            [dict(commit, file="../x")],
            [dict(commit, file="old/report.md#L5-L2")],
            [dict(commit, name="User")],
            [dict(commit, submission="gap")],
            [commit, commit],
            [{"file": "old/report.md"}],
            [{"submission": "unknown"}],
            [],
            ["old.md"],
        ):
            with (
                self.subTest(sources=sources),
                self.assertRaisesRegex(ValueError, "chain.md#note-example"),
            ):
                note["sources"] = sources
                finding_sources(page, {})


if __name__ == "__main__":
    unittest.main()
