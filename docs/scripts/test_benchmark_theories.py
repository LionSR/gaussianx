"""Synthetic measurements for testing the experimental comparisons offline."""

import csv
import gzip
import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

from benchmark_data import check_page, sources
from benchmark_pages import navigation_label, paper_page
from benchmark_queue import build_queue, json_text
from benchmark_subject import validate_subject
from benchmark_theories import observations, resolve_theories, score
from benchmark_views import explore_data


def row(theory="a", point="p", prediction=10, finding="within", **fields):
    """The measured value is 10 and the reported interval is [9, 13]."""
    return {
        "task": "chain-gap",
        "theory": theory,
        "id": point,
        "observable": "Gap",
        "value": 10,
        "err_lo": 1,
        "err_hi": 3,
        "prediction": prediction,
        "mc_se": "",
        "finding": finding,
        "reason": "",
        "distance": 1,
        "branch": "odd",
        "time": 2,
        "x_label": "",
        **fields,
    }


def task(*keys, count=1):
    return {
        "id": "chain-gap",
        "data": "gap.csv",
        "observation": "The gap is finite.",
        "compare": "Compare the gap at each separation.",
        "target": {"measurements": count},
        "coordinates": {"distance": "Distance", "branch": "Parity"},
        "theories": {
            key: {
                "coverage": "reference" if key == "fit" else "compared",
                "implementation": f"solve-{key}",
                "settings": "Four sites.",
                "result": f"Prediction {key}.",
                "image": f"{key}.png",
                "alt": f"Gap from {key}.",
            }
            for key in keys
        },
    }


def subject():
    return {
        "title": "Excitation gap",
        "illustration": "chain",
        "label": "Chain",
        "experiment_group": "Spins",
        "citation": "The original experiment.",
        "source_data": {"Version 6": "https://example.org/data/v6"},
        "conventions": "The spacing is one.",
        "implementations": {
            "solve-a": {"modules": ["spin"], "compute": "Fixed time step."},
            "solve-b": {"method": "Diagonalize the chain."},
        },
        "papers": [
            {
                "arxiv": "9901.00001v1",
                "authors": "Example",
                "references": {"fig1": "F1"},
                "tags": ["partial"],
                "comparison": "Gap",
                "coverage": "One figure.",
            }
        ],
        "theories": {
            key: {
                "label": key.upper(),
                "model": "Chain",
                "method": f"Method {key}.",
                "origin": "independent",
            }
            for key in ("a", "b")
        },
        "content": [
            {"section": "What is the gap?", "id": "gap"},
            {
                "figure": {
                    "paper": {
                        "image": "gap.png",
                        "alt": "Measured gap.",
                        "ref": "fig1",
                        "source": "Fig. 1",
                        "caption": "Measured excitation gap.",
                    },
                    "task": task("a", "b"),
                }
            },
        ],
    }


def work_queue(pages):
    queue = dict(
        title="Checks", intro="Compare gaps.", runs={}, checks={}, groups={},
        questions="Questions",
    )
    fields = {k: k for k in ("Claim", "Evidence", "Comparison", "Limits")}
    return build_queue(pages, queue, {"report": dict(version=1, fields=fields)})["tasks"]


class TheoryTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def write(self, rows, name="gap.csv"):
        opener = gzip.open if name.endswith(".gz") else open
        with opener(self.root / name, "wt", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=row().keys())
            writer.writeheader()
            writer.writerows(rows)

    def test_errors_on_common_ids_and_calibration_on_its_own_ids(self):
        # Only p and q are common. A has errors 0 and -5, B has -3 and 3.
        # The calibration misses p. A third method has no predictions at all.
        self.write(
            [
                row("a", "p", 10),
                row("a", "q", 5, "outside"),
                row("a", "r", 100, "outside"),
                row("a", "s", None, "no_prediction", reason="absent"),
                row("b", "s", -100, "outside"),
                row("b", "r", 10, "inconclusive", mc_se=2, reason="sampling_error"),
                row("b", "q", 13, mc_se=1),
                row("b", "p", 7, "outside"),
                *(row("c", i, None, "no_prediction", reason="absent") for i in "pqrs"),
                row("fit", "p", None, "no_prediction", reason="unavailable"),
                *(row("fit", i) for i in "qrs"),
            ]
        )
        comparison = task("a", "b", "c", "fit", count=4)
        (group,) = score(comparison, self.root)
        (points,) = observations(comparison, self.root)["groups"].values()
        included = {k: {p["id"] for p in points if p["predictions"][k]["included"]}
                    for k in comparison["theories"]}
        self.assertEqual(included, {"a": {"p", "q"}, "b": {"p", "q"}, "c": set(),
                                    "fit": {"q", "r", "s"}})
        self.assertEqual((group["total"], group["common"], group["methods"]), (4, 2, 2))
        a, b, c, fit = group["scores"].values()
        for result in (a, b):
            self.assertEqual(
                (result["usable"], result["within"], result["count"]), (3, 1, 2)
            )
        self.assertEqual((a["missing"], b["inconclusive"], c["missing"]), (1, 1, 4))
        self.assertEqual((c["count"], c["within"], c["mae"]), (0, None, None))
        self.assertEqual((a["mae"], b["mae"]), (2.5, 3))
        self.assertTrue(fit["reference"])
        self.assertEqual((fit["within"], fit["count"], fit["mae"]), (3, 3, 0))
        winners = [k for k, s in group["scores"].items() if s["lowest_mae"]]
        self.assertEqual(winners, ["a"])

    def test_disjoint_and_single_method_support(self):
        self.write(
            [
                row("a", "p"),
                row("b", "p", None, "no_prediction", reason="absent"),
                row("a", "q", None, "no_prediction", reason="absent"),
                row("b", "q"),
                row("a", "r", 9, observable="Width"),
                row(
                    "b",
                    "r",
                    11,
                    "inconclusive",
                    observable="Width",
                    reason="unresolved",
                ),
            ]
        )
        gap, width = score(task("a", "b", count=3), self.root)
        self.assertEqual(
            (gap["observable"], gap["common"], gap["methods"]), ("Gap", 0, 2)
        )
        for result in gap["scores"].values():
            self.assertEqual((result["usable"], result["count"]), (1, 0))
            for field in ("mae", "within"):
                self.assertIsNone(result[field])
        a = width["scores"]["a"]
        self.assertEqual((width["methods"], a["within"], a["count"]), (1, 1, 1))
        self.assertFalse(a["lowest_mae"])

    def test_unreported_errors_do_not_become_zero_width_intervals(self):
        spec = task("a", "fit")
        missing = dict(
            finding="inconclusive", reason="no_interval", err_lo="", err_hi=""
        )
        self.write(row(k, **missing) for k in spec["theories"])
        (point,) = observations(spec, self.root)["groups"]["Gap"]
        self.assertEqual((point["lo"], point["hi"]), (None, None))
        self.assertEqual(point["predictions"]["a"]["diagnostic"]["source"], "experiment")
        (group,) = score(spec, self.root)
        self.assertEqual((group["common"], group["methods"]), (0, 0))
        self.assertEqual(group["exclusion"], "No experimental interval reported")
        for result in group["scores"].values():
            self.assertEqual((result["inconclusive"], result["mae"]), (1, None))

    def test_independent_numerical_failure_without_experimental_interval(self):
        spec = task("a", "b")
        broken = dict(source="prediction", label="The two starts disagree")
        spec["diagnostics"] = {"drift": broken}
        missing = dict(finding="inconclusive", err_lo="", err_hi="")
        self.write([row("a", reason="No width in table", **missing), row("b", reason="drift", **missing)])
        (point,) = observations(spec, self.root)["groups"]["Gap"]
        a, b = point["predictions"].values()
        self.assertEqual(a["diagnostic"]["source"], "experiment")
        self.assertEqual(b["diagnostic"], broken)
        self.assertFalse(a["included"] or b["included"])
        self.assertEqual(score(spec, self.root)[0]["scores"]["b"]["reason"], broken["label"])

    def test_point_export_preserves_uncertainty_coordinates_and_reasons(self):
        spec = dict(task("a", "b", count=2), data="gap.csv.gz")
        width = dict(observable="Width", x_label="Time", distance=0.25, branch="")
        self.write(
            [
                row("a", "p", 8, "inconclusive", mc_se=2, reason=" chain_check "),
                row("b", "p", None, "no_prediction", reason="not_run"),
                row("b", "q", 13, **width),
                row("a", "q", 13, **width),
            ],
            spec["data"],
        )
        data = json.loads(json_text(observations(spec, self.root)))
        self.assertEqual(data["task"], spec["id"])
        self.assertEqual(data["coordinates"], ["Distance", "Parity"])
        (p,) = data["groups"]["Gap"]
        (q,) = data["groups"]["Width"]
        self.assertEqual((p["id"], p["x"], p["x_label"]), ("p", [1, "odd"], "Distance"))
        self.assertEqual((q["id"], q["x"], q["x_label"]), ("q", [0.25, None], "Time"))
        self.assertEqual((p["value"], p["lo"], p["hi"]), (10, 1, 3))
        self.assertEqual(
            p["predictions"]["a"],
            dict(
                prediction=8,
                residual=-2,
                se=2,
                finding="inconclusive",
                included=False,
                reason="chain_check",
                diagnostic=dict(source="prediction", label="Chain check"),
            ),
        )
        self.assertEqual(
            p["predictions"]["b"],
            dict(
                prediction=None,
                residual=None,
                se=None,
                finding="no_prediction",
                included=False,
                reason="not_run",
                diagnostic=dict(source="prediction", label="Not run"),
            ),
        )
        self.assertEqual(q["predictions"]["b"]["residual"], 3)
        self.assertTrue(q["predictions"]["b"]["included"])

    def test_inversion_expands_only_the_map(self):
        self.write([row(), row(point="origin", time=0, distance=0)])
        spec = task("a", count=2)
        spec["coordinates"]["time"] = "Time"
        axes = ["time", "distance"]
        spec["plots"] = [dict(axes=axes, inversion=True)]
        data = observations(spec, self.root)
        self.assertTrue(data["plots"]["Gap"]["inversion"])
        self.assertEqual(len(data["groups"]["Gap"]), 2)
        self.write([row(), row(point="opposite", time=-2, distance=-1)])
        with self.assertRaisesRegex(ValueError, "ambiguous map cell"):
            observations(spec, self.root)
        spec["plots"] = [dict(axes=["distance"], inversion=True)]
        with self.assertRaisesRegex(ValueError, "inversion requires a map"):
            observations(spec, self.root)

    def test_profiles_and_maps_preserve_the_measurement_ids(self):
        # Two measurements coincide in space and time, but differ in parity.
        self.write([row(), row(point="q", branch="even")])
        spec = task("a", count=2)
        spec["coordinates"]["time"] = "Time"
        axes = ["time", "distance"]
        spec["plots"] = [dict(axes=axes, by=["branch"])]
        data = observations(spec, self.root)
        self.assertEqual(data["plots"], {"Gap": {"axes": [2, 0], "by": [1], "cell_size": [1, 1]}})
        self.assertEqual([p["id"] for p in data["groups"]["Gap"]], ["p", "q"])
        profile = dict(axes=["distance"], by=["branch"], observables=["Gap"])
        data = observations(dict(spec, plots=[profile]), self.root)
        self.assertEqual(data["plots"]["Gap"], {"axes": [0], "by": [1]})
        for plots, message in (
            ([dict(axes=axes)], "ambiguous map cell"),
            ([dict(axes=["unknown"])], "invalid plot coordinates"),
            ([dict(axes=axes, by=["time"])], "invalid plot coordinates"),
            ([dict(axes=["branch"])], "numerical plot coordinates"),
            ([dict(profile, observables=["Width"])], "unknown or repeated plot"),
            ([profile, profile], "unknown or repeated plot"),
        ):
            with self.subTest(plots=plots), self.assertRaisesRegex(ValueError, message):
                observations(dict(spec, plots=plots), self.root)

    def test_cell_spacing_and_scattered_coordinates(self):
        self.write([row(time=0.1, distance=0.0), row(point="q", time=0.3, distance=1.5)])
        spec = task("a", count=2)
        spec["coordinates"]["time"] = "Time"
        plot = dict(axes=["time", "distance"])
        spec["plots"] = [plot]
        with self.assertRaisesRegex(ValueError, "cell_size"):
            observations(spec, self.root)
        plot["cell_size"] = [0.1, 0.5]
        result = observations(spec, self.root)
        self.assertEqual(result["plots"]["Gap"]["cell_size"], [0.1, 0.5])
        self.assertEqual(len(result["groups"]["Gap"]), 2)
        plot["mark"] = "point"
        with self.assertRaisesRegex(ValueError, "cell_size"):
            observations(spec, self.root)
        del plot["cell_size"]
        self.assertNotIn("cell_size", observations(spec, self.root)["plots"]["Gap"])

    def test_map_colour_domain_includes_unresolved_estimates(self):
        spec = task("a")
        spec["coordinates"]["time"] = "Time"
        plot = dict(axes=["time", "distance"], color_domain="nonnegative", symlog=0.25)
        spec["plots"] = [plot]
        # A negative residual is compatible with a nonnegative observable.
        self.write([row(prediction=9)])
        data = observations(spec, self.root)
        self.assertEqual(data["plots"]["Gap"]["color_domain"], "nonnegative")
        self.assertEqual(data["plots"]["Gap"]["symlog"], 0.25)
        for bad in (row(value=-2, finding="outside"),
                    row(prediction=-1, finding="inconclusive", reason="drift")):
            self.write([bad])
            with self.assertRaisesRegex(ValueError, "nonnegative"):
                observations(spec, self.root)
        self.write([row(prediction="", finding="no_prediction", reason="omitted")])
        observations(spec, self.root)
        for constant in [0, -1, float("inf"), float("nan")]:
            with self.subTest(constant=constant), self.assertRaisesRegex(ValueError, "symlog"):
                observations(dict(spec, plots=[dict(plot, symlog=constant)]), self.root)
        plot["axes"] = ["time"]
        with self.assertRaisesRegex(ValueError, "requires a map"):
            observations(spec, self.root)

    def test_every_method_reports_every_id_exactly_once(self):
        pair = [row("a"), row("b")]
        for rows, message in (
            ([], "empty"),
            (pair[:1], "must report each ID"),
            (pair + [row("a")], "duplicate measurement"),
            (pair + [row("c")], "unknown task or theory"),
            (pair + [row(task="other")], "unknown task or theory"),
            (pair + [row("a", "q"), row("b", "q")], "declared 1 measurements, found 2"),
        ):
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                self.write(rows)
                observations(task("a", "b"), self.root)
        with self.assertRaisesRegex(ValueError, "declared 2 measurements, found 1"):
            self.write(pair)
            observations(task("a", "b", count=2), self.root)

    def test_all_methods_must_use_the_same_experimental_record(self):
        for change in (
            dict(value=11),
            dict(err_lo=2),
            dict(err_hi=4),
            dict(distance=2),
            dict(branch="even"),
            dict(observable="Width"),
            dict(x_label="Time"),
        ):
            with (
                self.subTest(change=change),
                self.assertRaisesRegex(ValueError, "different measurements"),
            ):
                self.write([row("a"), row("b", **change)])
                observations(task("a", "b"), self.root)
        with self.assertRaisesRegex(ValueError, "inconsistent abscissa"):
            self.write([row(), row(point="q", x_label="Time")])
            observations(task("a", count=2), self.root)

    def test_invalid_finding_or_numeric_input_names_the_line(self):
        for change in (
            dict(id=" "),
            dict(observable=""),
            dict(distance="nan"),
            dict(value="nan"),
            dict(prediction="inf"),
            dict(mc_se=-1),
            dict(err_hi=-1),
            dict(err_lo=""),
            dict(prediction=None),
            dict(mc_se=1.1),
            dict(prediction=8),
            dict(prediction=14),
            dict(prediction=9, finding="outside"),
            dict(prediction=13, finding="outside"),
            dict(finding="unclassified", reason="x"),
            dict(finding="inconclusive", reason=" "),
            dict(finding="no_prediction", prediction=None),
            dict(finding="no_prediction", reason="absent"),
            dict(finding="no_prediction", prediction=None, mc_se=0.1, reason="absent"),
        ):
            with (
                self.subTest(change=change),
                self.assertRaisesRegex(ValueError, r"gap\.csv:2:"),
            ):
                self.write([row(**change)])
                observations(task("a"), self.root)

    def test_required_columns_and_local_paths(self):
        self.write([row()])
        with self.assertRaisesRegex(ValueError, "missing columns.*field"):
            observations(dict(task("a"), coordinates={"field": "Field"}), self.root)
        (self.root / "subdir").mkdir()
        with self.assertRaisesRegex(ValueError, "invalid comparison table"):
            observations(dict(task("a"), data="../gap.csv"), self.root / "subdir")

    def test_ambiguous_or_incomplete_rows(self):
        # A repeated column can overwrite a discrepancy with a perfect fit.
        fields = list(row())
        values = list(row().values())
        for header, entries, message in (
            (
                fields + ["prediction"],
                list(row(prediction=999).values()) + [10],
                "duplicate column",
            ),
            (fields, values + [10], "row length"),
            (fields, values[:-1], "row length"),
        ):
            with self.subTest(header=header, entries=entries):
                with (self.root / "gap.csv").open("w", newline="") as stream:
                    csv.writer(stream).writerows([header, entries])
                with self.assertRaisesRegex(ValueError, message):
                    observations(task("a"), self.root)

    def test_many_theories_keep_a_column_per_observable(self):
        names = "abcde"
        page = subject()
        for key in names[2:]:
            page["theories"][key] = dict(page["theories"]["a"], label=key.upper())
            page["implementations"]["solve-" + key] = {"modules": ["spin"]}
        page["content"][-1]["figure"]["task"] = task(*names, count=2)
        self.write([
            *(row(k, "q", observable="Moment") for k in names),
            *(row(k) for k in names[:-1]),
            row("e", "p", None, "no_prediction", reason="absent"),
        ])
        validate_subject(page, "chain.yml")
        page.update(path="experiments/chain.md", urls=sources(page))
        resolve_theories(page, self.root)
        pages = {"chain": page}
        text = paper_page(page, "https://example.org/", "https://example.org/repo", work_queue(pages))
        self.assertIn("data-theory-rows", text)
        self.assertEqual(text.count('scope="col" data-observable='), 2)
        self.assertEqual(text.count('scope="row" data-score='), len(names))
        self.assertEqual(text.count('data-within="1/1"'), 9)
        self.assertIn('aria-label="No prediction"', text)
        self.assertIn('data-score="e" data-label="Moment"', text)

    def test_only_theories_supply_alternative_calculations(self):
        self.write([row(), row("b")])
        page = subject()
        page["content"][-1]["figure"]["task"]["plots"] = [
            dict(axes=["distance"], by=["branch"])
        ]
        validate_subject(page, "chain.yml")
        page.update(path="experiments/chain.md", urls=sources(page))
        resolve_theories(page, self.root)
        check_page(page)
        pages = {"chain": page}
        work = work_queue(pages)
        self.assertEqual(list(work), ["chain-gap"])
        self.assertEqual(work["chain-gap"]["evidence"], "measurements")
        self.assertEqual(work["chain-gap"]["observables"], ["Gap"])
        self.assertEqual(work["chain-gap"]["theories"], ["a", "b"])
        self.assertEqual(work["chain-gap"]["implementations"], {"a": "solve-a", "b": "solve-b"})
        duplicate = dict(page, illustration="ladder", path="experiments/ladder.md")
        with self.assertRaisesRegex(ValueError, "duplicate task ID"):
            work_queue(dict(pages, ladder=duplicate))
        export = explore_data(pages, work)
        self.assertEqual(export["experiment_groups"], {"chain": "Spins"})
        self.assertEqual(export["source_data"], {"chain": page["source_data"]})
        self.assertEqual(navigation_label(page), "Spins · Chain")
        self.assertEqual(export["theories"], {"chain": page["theories"]})
        self.assertEqual(export["implementations"], {"chain": page["implementations"]})
        self.assertEqual(export["conventions"]["chain"], "The spacing is one.")
        record = export["theory_tasks"]["chain-gap"]
        self.assertEqual((record["system"], record["anchor"]), ("chain", "gap"))
        self.assertEqual(record["point_file"], "points/chain-gap.json")
        self.assertEqual(record["theories"]["a"]["implementation"], "solve-a")
        self.assertEqual(record["published"]["ref"], "fig1")
        scores = record["scores"][0]["scores"]
        self.assertTrue(scores["a"]["lowest_mae"] and scores["b"]["lowest_mae"])
        self.assertEqual(export["records"][0]["theories"], ["a", "b"])
        text = paper_page(
            page, "https://example.org/", "https://example.org/repo", work
        )
        self.assertEqual(text.count('data-choice="published"'), 1)
        header = text.split("<details", 1)[0]
        self.assertIn("The original experiment.", header)
        self.assertIn('href="https://example.org/data/v6">Version 6</a>', header)
        self.assertEqual(text.count("The original experiment."), 1)
        self.assertEqual(text.count("Mean absolute error"), 1)
        self.assertIn("1 shared", text)
        self.assertNotIn('class="fig-error"><strong>', text)
        left, right = text.split('data-choice="a"')
        self.assertIn("Measured excitation gap.", left)
        self.assertIn('<details class="fig-source"', left)
        self.assertIn('title="Example · Fig. 1">Published · Spins group</a>', left)
        self.assertNotIn(">Published · Fig. 1</a>", left)
        self.assertNotIn("fig-method", left)
        self.assertIn("The spacing is one.", left)
        self.assertNotIn("Fixed time step.", left)
        self.assertNotIn("Diagonalize the chain.", left)
        method_a, method_b = right.split('data-theory="b"')
        self.assertIn('data-implementation="solve-a"', method_a)
        self.assertIn("Fixed time step.", method_a)
        self.assertNotIn("Diagonalize the chain.", method_a)
        self.assertIn("Diagonalize the chain.", method_b)
        self.assertNotIn("Fixed time step.", method_b)
        for key in ("a", "b"):
            self.assertIn(f'aria-controls="chain-gap--{key}-method"', right)
            self.assertIn(f'id="chain-gap--{key}-method"', right)
            self.assertIn(f'data-theory="{key}"', right)
            self.assertIn(f'data-score="{key}"', right)

    def test_visual_comparison_does_not_invent_observations(self):
        page = subject()
        figure = page["content"][-1]["figure"]
        del figure["paper"]["caption"]
        target = figure["task"]
        del target["data"], target["coordinates"]
        target.update(
            evidence="visual", target={"sites": 4}, observables=["Gap"], needs="data"
        )
        for change in (
            dict(data="gap.csv"), dict(plots=[]), dict(coordinates={}), dict(diagnostics={}),
            dict(target={"measurements": 1}), dict(observables=[]),
            dict(evidence="measurements"),
        ):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, "chain.yml"):
                copy = deepcopy(page)
                copy["content"][-1]["figure"]["task"].update(change)
                validate_subject(copy, "chain.yml")
        validate_subject(page, "chain.yml")
        page.update(path="experiments/chain.md", urls=sources(page))
        resolve_theories(page, self.root)
        check_page(page)
        work = work_queue({"chain": page})
        item = work["chain-gap"]
        self.assertEqual(item["evidence"], "visual")
        self.assertEqual(item["observables"], ["Gap"])
        self.assertEqual(item["theories"], ["a", "b"])
        self.assertNotIn("data", item)
        self.assertNotIn("point_file", target)
        self.assertEqual(target["scores"], [])
        text = paper_page(page, "https://example.org/", "https://example.org/repo", work)
        self.assertEqual(text.count('data-choice="published"'), 1)
        self.assertIn('href="' + page["urls"]["fig1"] + '">Original caption</a>', text)
        self.assertEqual(text.count('class="fig-method"'), 2)
        self.assertNotIn("fig-scores", text)
        self.assertNotIn("Mean absolute error", text)

    def test_unscored_predictions_stay_in_the_point_view(self):
        page = subject()
        page.update(path="experiments/chain.md", urls=sources(page))
        target = page["content"][-1]["figure"]["task"]
        target["target"]["measurements"] = 2
        rows = [
            row("a"), row("b", finding="inconclusive", reason="Missing calibration"),
            row("a", "q", observable="Width"),
            row("b", "q", 8, "inconclusive", observable="Width", reason="Missing calibration"),
        ]
        self.write(rows)
        resolved = deepcopy(page)
        resolve_theories(resolved, self.root)
        task = resolved["content"][-1]["figure"]["task"]
        self.assertEqual(task["column_notes"], {"b": "Missing calibration"})
        data = observations(task, self.root)
        self.assertEqual(data["groups"]["Width"][0]["predictions"]["b"]["residual"], -2)
        text = paper_page(resolved, "https://example.org/", "https://example.org/repo", {})
        self.assertEqual(text.count("Missing calibration"), 1)
        self.assertIn('data-theory="b" data-label="B"', text)
        self.assertNotIn('scope="col" data-score="b"', text)
        rows[-1]["reason"] = "Sampling error"
        self.write(rows)
        resolve_theories(page, self.root)
        self.assertFalse(target["column_notes"])

    def test_experimental_methods_belong_to_results(self):
        page = subject()
        figure = page["content"][-1]["figure"]
        del figure["task"]
        figure.update(calculation={"image": "a.png", "alt": "Gap A."}, result="Finite.")
        with self.assertRaisesRegex(ValueError, "figure.task.theories"):
            validate_subject(page, "chain.yml")
        for field in ("method", "modules", "compute", "method_label"):
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, "attach numerical"):
                validate_subject(dict(subject(), **{field: "All methods."}), "chain.yml")
        with self.assertRaisesRegex(ValueError, "give the procedure"):
            validate_subject(dict(subject(), implementations={"a": {}}), "chain.yml")
        self.write([row(), row("b")])
        page = dict(subject(), path="experiments/chain.md")
        choices = page["content"][-1]["figure"]["task"]["theories"]
        choices["b"]["implementation"] = "missing"
        with self.assertRaisesRegex(ValueError, "chain-gap/b: unknown implementation"):
            resolve_theories(deepcopy(page), self.root)
        choices["b"]["implementation"] = "solve-a"
        with self.assertRaisesRegex(ValueError, "implementations without a result"):
            resolve_theories(deepcopy(page), self.root)
        del page["implementations"]["solve-b"]
        implementation = page["implementations"]["solve-a"]
        implementation["code"] = {"Solver": "../absent.py"}
        with self.assertRaisesRegex(ValueError, "invalid implementation file"):
            resolve_theories(deepcopy(page), self.root)
        (self.root / "example.py").touch()
        implementation["code"]["Solver"] = "example.py"
        page["content"][-1]["figure"]["task"]["resources"] = {"Input": "missing.csv"}
        with self.assertRaisesRegex(ValueError, "invalid resource file"):
            resolve_theories(deepcopy(page), self.root)
        (self.root / "missing.csv").touch()
        resolve_theories(page, self.root)

    def test_task_schema(self):
        for change in (
            dict(id="invalid_id"),
            dict(target={}),
            dict(target={"Bad key": 1}),
            dict(observation=" "),
            dict(theories={}),
            dict(needs="unknown"),
            dict(plots=[dict(axes=[])]),
            dict(plots=[dict(axes=["x", "y", "z"])]),
            dict(plots=[dict(axes=["x", "y"], cell_size=[0, 0.1])]),
            dict(diagnostics={"drift": dict(source="invalid", label="Drift")}),
            dict(theories={"a": dict(task("a")["theories"]["a"], coverage="full")}),
        ):
            with (
                self.subTest(change=change),
                self.assertRaisesRegex(ValueError, "chain.yml"),
            ):
                page = subject()
                page["content"][-1]["figure"]["task"].update(change)
                validate_subject(page, "chain.yml")

    def test_task_and_theory_identity(self):
        self.write([row(), row("b")])
        page = dict(subject(), path="experiments/chain.md")
        section, block = page["content"]
        figure = block["figure"]
        definitions = page["theories"]
        for change, message in (
            (dict(content=[block]), "section anchor"),
            (dict(content=[section, block, block]), "unique ID"),
            (
                dict(content=[section, {"figure": {"task": figure["task"]}}]),
                "one paper",
            ),
            (
                dict(
                    content=[section, {"figure": dict(figure, result="Extra result.")}]
                ),
                "under its theories",
            ),
            (dict(theories={"a": definitions["a"]}), "unknown theories"),
            (
                dict(theories=dict(definitions, extra=definitions["a"])),
                "theories without a task",
            ),
            (
                dict(theories=dict(definitions, b=definitions["a"])),
                "labels must distinguish",
            ),
        ):
            with (
                self.subTest(message=message),
                self.assertRaisesRegex(ValueError, message),
            ):
                resolve_theories(deepcopy(dict(page, **change)), self.root)
        definitions["published"] = definitions.pop("a")
        choices = figure["task"]["theories"]
        choices["published"] = choices.pop("a")
        with self.assertRaisesRegex(ValueError, "published identifies the source"):
            resolve_theories(page, self.root)
