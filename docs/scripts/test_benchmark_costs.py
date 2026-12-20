"""One charge per allocation, including references used by several papers."""

import csv
from unittest import TestCase

from benchmark_costs import account, costs_for, reports
from benchmark_data import ROOT, catalog
from benchmark_pages import protocol


class ComputationalCost(TestCase):
    def setUp(self):
        self.stages = {"ref": {"papers": ["paper1", "paper2"]}}
        self.row = dict(
            allocation="1",
            stage="ref",
            state="completed",
            elapsed_s="900",
            cores="8",
            accelerators="1",
            device="V100",
            cpu_s="5423",
            max_rss_kib="4513",
            start_utc="2026-01-02T03:04:05Z",
        )

    def test_shared_time_and_partial_measurements(self):
        rows = [
            self.row | dict(allocation=str(j), state=state)
            for j, state in enumerate(("completed", "timeout", "running", "failed"))
        ]
        rows[2].update(cpu_s="", max_rss_kib="")
        total, model = account(self.stages, rows)
        self.assertEqual(model, "V100")
        self.assertEqual(
            total["ref"],
            dict(count=4, core=8 * 3600, gpu=3600, failed=4 * 3600, active=1),
        )

    def test_invalid_assignments(self):
        with self.assertRaisesRegex(ValueError, "repeated"):
            account(self.stages, [self.row, self.row])
        for bad in (
            dict(stage="lost"),
            dict(cores="-1"),
            dict(accelerators="0"),
            dict(cpu_s="nan"),
            dict(max_rss_kib="-10"),
            dict(state="unrecognized"),
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                account(self.stages, [self.row | bad])
        with self.assertRaisesRegex(ValueError, "Missing allocations"):
            account(self.stages, [])

    def test_report_and_paper_pages_share_the_same_entries(self):
        page = protocol(site=False)
        self.assertIn("#choosing-a-paper", page)
        self.assertIn("#computational-cost", page)
        for r in reports():
            self.assertIn(r["as_of"], page)
            for k in ("core", "gpu", "failed", "active", "count"):
                self.assertEqual(
                    r["total"][k], sum(row[k] for row in r["totals"].values())
                )
        pages = catalog()
        for key in ("hubbard", "binding"):
            self.assertTrue(
                any("projection" in ids for _, ids in costs_for(pages[key]))
            )

    def test_hubbard_sources_identify_version_and_member(self):
        path = ROOT / "benchmarks/resources/hubbard/sources.csv"
        with path.open(newline="", encoding="utf-8") as f:
            entries = list(csv.DictReader(f))
        known = {
            paper.get("arxiv")
            for page in catalog().values()
            for paper in page["papers"]
        }
        seen = set()
        for row in entries:
            revision = row["revision"]
            with self.subTest(revision=revision, target=row["target"]):
                self.assertIn(revision, known)
                self.assertTrue(row["target"])
                self.assertGreater(int(row["bytes"]), 0)
                self.assertRegex(row["sha256"], r"^[a-f0-9]{64}$")
                self.assertTrue(row["url"].startswith("https://"))
                key = row["url"], row["member"]
                self.assertNotIn(key, seen)
                seen.add(key)
                if row["member"]:
                    self.assertEqual(row["url"], f"https://arxiv.org/src/{revision}")
                elif row["form"] == "Article PDF":
                    self.assertEqual(row["url"], f"https://arxiv.org/pdf/{revision}")
        for revision in {row["revision"] for row in entries}:
            self.assertIn((f"https://arxiv.org/pdf/{revision}", ""), seen)
        revisions = {row["revision"] for row in entries}
        for report in reports():
            if report["folder"].endswith("/hubbard"):
                for stage in report["stages"].values():
                    self.assertTrue(set(stage["papers"]) <= revisions)
