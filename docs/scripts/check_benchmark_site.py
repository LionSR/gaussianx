"""Exercise benchmark navigation, numerical tables and contribution drafts offline."""

import json
from math import isclose
from pathlib import Path
from sys import argv
from urllib.parse import parse_qs, urlsplit

import yaml
from playwright.sync_api import sync_playwright


def check_queue(page, site):
    page.goto("https://guide.test/benchmarks/queue/")
    row = page.locator('.queue-task[data-status="open"]').first
    if not row.count():
        # A fully reviewed queue has no submission controls.
        assert not page.locator("[data-submit]").count()
        return
    row.locator(":scope > summary").click()
    report = row.locator(".queue-actions a.queue-primary")
    assert report.is_visible()
    href = report.get_attribute("href")
    assert href.startswith("https://github.com/LionSR/gaussianx/issues/")
    assert row.locator("[data-submit]").is_hidden()
    page.add_script_tag(path=site / "javascripts/queue.js")
    assert row.locator(".queue-prompt").is_hidden()
    row.locator(".queue-assistant summary").click()
    key = row.locator(".queue-contribute").get_attribute("data-key")
    prompt = row.locator(".queue-prompt").input_value()
    assert "#task-" + key in prompt
    # Keep repeated instructions out of guide search.
    index = (site / "search/search_index.json").read_text()
    assert key in index and prompt.splitlines()[0] not in index

    row.locator("[data-submit]").click()
    form = row.locator("form")
    assert form.locator('[name="comparison"]').evaluate(
        "el => el === document.activeElement"
    )
    assert row.locator(".queue-prompt").is_hidden()
    record = {
        "evidence": "https://example.org/run#L3",
        "comparison": 'Peak "A" agrees.\nPeak B differs by 0.1 t₀.',
        "limits": "One panel.",
    }
    for name, value in record.items():
        form.locator(f'[name="{name}"]').fill(value)
    review = form.locator('[type="submit"]')
    draft = form.locator('[name="draft"]')
    review.click()
    assert draft.is_hidden()
    for name, value in record.items():
        assert form.locator(f'[data-value="{name}"]').text_content() == value
    form.locator(".queue-file summary").click()
    assert draft.is_visible()
    assert yaml.safe_load(draft.input_value()) == dict(record, task=key)

    form.locator("[data-add]").click()
    assert draft.is_hidden()
    assert not draft.input_value()
    form.locator('[name="name"]').fill("A & B")
    orcid = form.locator('[name="orcid"]')
    orcid.fill("0000-0002-1825-0098")
    review.click()
    assert draft.is_hidden()
    for identifier in ("0000-0002-1825-0097", "0000-0002-1694-233X"):
        orcid.fill("https://orcid.org/" + identifier)
        review.click()
        assert identifier in form.locator('[data-value="contributors"]').text_content()
        assert yaml.safe_load(draft.input_value()) == dict(
            record, task=key, contributors=[{"name": "A & B", "orcid": identifier}]
        )
    path = form.locator("[data-download]").get_attribute("download")
    link = urlsplit(form.locator("[data-new-file]").get_attribute("href"))
    assert link.hostname == "github.com"
    assert parse_qs(link.query) == {"filename": ["benchmarks/contributions/" + path]}
    assert report.get_attribute("href") == href
    form.locator("[data-remove]").click()
    assert form.locator(".queue-review").is_hidden()
    assert not form.locator("[data-download]").get_attribute("href")
    review.click()
    assert form.locator('[data-value="contributors"]').is_hidden()
    form.locator('[name="limits"]').fill("Another check.")
    assert not draft.input_value()
    assert form.locator(".queue-review").is_hidden()


def check_explorer(page, site):
    page.goto("https://guide.test/benchmarks/explore/")
    rows = page.locator(".bench-records > li")
    unpaged = rows.locator(".bench-record > a").evaluate_all(
        "links => links.map(a => a.href)"
    )
    page.add_script_tag(path=site / "javascripts/benchmarks.js")
    nav = page.locator(".bench-pages").first
    next_page = nav.locator('[data-move="1"]')
    reached = []
    while True:
        reached.extend(
            rows.locator(".bench-record > a").evaluate_all(
                "links => links.map(a => a.href)"
            )
        )
        assert len(reached) <= len(unpaged)
        if not nav.is_visible() or next_page.is_disabled():
            break
        next_page.click()
        assert "page" in parse_qs(urlsplit(page.url).query)
    assert reached == unpaged
    search = page.locator('.bench-explorer [name="find"]')
    search.fill("0.54234375")
    assert rows.locator('a[href$="#note-photon-density"]').count() == 1
    assert "page" not in parse_qs(urlsplit(page.url).query)
    search.fill("no-such-quantity-in-the-index")
    assert not rows.count()
    search.fill("")
    page.locator('.bench-explorer [name="performance"]').select_option("problem-size")
    assert rows.locator('a[href$="#note-dispersion-size"]').count() == 1


def check_experiments(page, site):
    """Every experimental comparison follows its task, with or without a score."""
    tasks = json.loads((site / "benchmarks/data.json").read_text())["theory_tasks"]
    page.goto("https://guide.test/benchmarks/experiments/")
    systems = page.locator("article h2 a:not(.headerlink)")
    targets = systems.evaluate_all("links => links.map(a => a.href)")
    questions = page.locator("article li a").evaluate_all(
        "links => links.map(a => a.href)"
    )
    assert targets and questions
    headings = []
    for url in targets:
        page.goto(url)
        citation = page.locator("article .experiment-citation")
        assert citation.is_visible() and not citation.locator("xpath=ancestor::details").count()
        assert not page.locator(".experiment-meta [data-implementation]").count()
        pairs = page.locator("article .fig-pair:has(.repro):has(.fig-pair-grid:not(.single))")
        # All choices remain readable with scripts disabled.
        for pair in pairs.all():
            task = tasks[pair.get_attribute("data-task")]
            assert pair.locator("[data-theory]").count() == len(task["theories"])
            assert pair.locator(".fig-scores").count() == int("data" in task)
        page.add_style_tag(path=site / "stylesheets/benchmarks.css")
        page.add_script_tag(path=site / "javascripts/gallery.js")
        for pair in pairs.all():
            task = tasks[pair.get_attribute("data-task")]
            left = pair.locator('[data-choice="published"]')
            assert not left.locator("select").count()
            source = left.locator("img").get_attribute("src")
            assert source.endswith(task["published"]["image"])
            picker = pair.locator("select.fig-theory")
            assert picker.count() == int(len(task["theories"]) > 1)
            method = pair.locator(".fig-method:visible")
            method.click()
            for name, result in task["theories"].items():
                if picker.count():
                    picker.select_option(value=name)
                assert left.locator("img").get_attribute("src") == source
                assert pair.locator(".fig-pane-canvas:visible img").last.get_attribute(
                    "src"
                ).endswith(result["image"])
                note = pair.locator("[data-theory]:visible")
                assert note.get_attribute("data-theory") == name
                assert note.locator("[data-implementation]").get_attribute(
                    "data-implementation"
                ) == result["implementation"]
            method.click()
        ids = page.locator("article h2").evaluate_all("els => els.map(h => h.id)")
        assert ids and all(ids), url
        headings.extend(f"{url}#{anchor}" for anchor in ids)
    assert questions == headings


def check_theories(page, site):
    """Compare two theories on the same measurements, with the plot libraries blocked."""
    data = json.loads((site / "benchmarks/data.json").read_text())
    comparable = [
        (task, group)
        for task in data["theory_tasks"].values()
        for group in task["scores"]
        if group["methods"] >= 2 and group["common"]
    ]
    if not comparable:
        # A single prediction can have a score without a second method to compare.
        return
    task, group = comparable[0]
    key = task["id"]
    path = next(
        r["url"].split("#")[0]
        for r in data["records"]
        if r["kind"] == "comparison" and key in r["tasks"]
    )
    url = "https://guide.test/benchmarks/" + path

    def serve_asset(route):
        route.fulfill(path=site / urlsplit(route.request.url).path[1:])

    images = [task["published"], *task["theories"].values()]
    for asset in (
        "javascripts/gallery.js",
        "javascripts/experiments.js",
        "stylesheets/benchmarks.css",
        "benchmarks/" + task["point_file"],
        *("assets/benchmarks/" + panel["image"] for panel in images),
    ):
        page.route("https://guide.test/" + asset, serve_asset)
    page.goto(url + "#" + task["anchor"])
    assert page.locator("article :target").get_attribute("id") == task["anchor"]
    pair = page.locator(f'.fig-pair[data-task="{key}"]')
    published = pair.locator('[data-choice="published"]')
    theory = pair.locator('.fig-pane:not([data-choice="published"])')
    picker = theory.locator("select")

    def check_panels(choice):
        assert picker.input_value() == choice
        assert pair.locator(".fig-pane-canvas:visible img").evaluate_all(
            "imgs => imgs.map(i => i.naturalWidth && i.src.split('/assets/benchmarks/').pop())"
        ) == [task["published"]["image"], task["theories"][choice]["image"]]

    first, second, *_ = task["theories"]
    assert pair.locator("select").count() == 1
    options = picker.evaluate("s => Array.from(s.options, o => o.value)")
    assert options == list(task["theories"])
    check_panels(first)
    method = theory.locator(".fig-method:visible")
    note = pair.locator("[data-theory]:visible")
    assert not note.count()
    method.click()
    assert note.get_attribute("data-theory") == first
    assert note.locator(".fig-implementation").get_attribute("data-implementation") == (
        task["theories"][first]["implementation"]
    )
    # Native selects handle the arrow keys differently on macOS and Linux.
    label = data["theories"][task["system"]][second]["label"]
    picker.press_sequentially(label)
    assert picker.evaluate("s => s === document.activeElement")
    check_panels(second)
    assert parse_qs(urlsplit(page.url).query)["view-" + key] == [second]
    assert note.get_attribute("data-theory") == second
    assert note.locator(".fig-implementation").get_attribute("data-implementation") == (
        task["theories"][second]["implementation"]
    )
    assert label in note.inner_text()
    if "limits" in task["theories"][second]:
        assert "Limits." in note.inner_text()
    assert method.get_attribute("aria-controls") == note.get_attribute("id")
    assert method.get_attribute("aria-expanded") == "true"
    method.click()
    assert not note.count()

    scores = pair.locator(".fig-scores")
    header = ".fig-key span" if second in task["column_notes"] else "th"
    assert scores.locator(header + ".is-selected").get_attribute("data-score") == second
    assert scores.locator("td.is-selected").evaluate_all(
        "cells => cells.map(c => c.dataset.score)"
    ) == [
        second for score in task["scores"]
        if not score["exclusion"] and second not in task["column_notes"]
    ]
    check_scores(page, scores, task, group, picker, second)

    page.set_viewport_size({"width": 1280, "height": 800})
    page.goto(f"{url}?view-{key}=published,{second}#{task['anchor']}")
    check_panels(second)
    assert published.bounding_box()["x"] < theory.bounding_box()["x"]
    page.set_viewport_size({"width": 375, "height": 800})
    assert published.bounding_box()["y"] < theory.bounding_box()["y"]
    assert abs(published.bounding_box()["x"] - theory.bounding_box()["x"]) < 1
    page.set_viewport_size({"width": 1280, "height": 800})
    assert published.bounding_box()["x"] < theory.bounding_box()["x"]


def check_scores(page, scores, task, group, picker, selected):
    """Check the mean absolute errors and signed differences for one observable."""
    entry = scores.locator("[data-observable]").filter(
        has=page.get_by_role("button", name=group["observable"], exact=True)
    )
    observable = entry.locator(".fig-observable")
    if scores.locator("table[data-theory-rows]").count():
        column = entry.evaluate("th => th.cellIndex + 1")
        cells = scores.locator(f"table[data-theory-rows] > tbody > tr > td:nth-child({column})")
    else:
        cells = entry.locator("td[data-score]")
    assert cells.locator(".fig-error").all_text_contents() == [
        f"{s['mae']:.4g}" for s in group["scores"].values() if s["count"]
    ]
    assert cells.evaluate_all(
        "cells => cells.map(c => c.dataset.within).filter(Boolean)"
    ) == [f"{s['within']}/{s['count']}" for s in group["scores"].values() if s["count"]]

    collapsed = scores.locator('.fig-observable[aria-expanded="false"]')
    assert collapsed.count() == len(task["scores"])
    assert not scores.locator(".fig-points:visible").count()
    points = "https://guide.test/benchmarks/" + task["point_file"]
    with page.expect_response(points) as response:
        observable.click()
    measurements = response.value.json()["groups"][group["observable"]]
    numbers = scores.locator(".fig-values")
    numbers.wait_for()
    assert observable.get_attribute("aria-expanded") == "true"
    # The offline test server blocks the chart CDN. Preserve the active
    # numerical view and the interval counts across a viewport change.
    assert scores.get_by_role("button", name="Numbers", pressed=True).is_visible()
    assert scores.get_by_text("Plot unavailable.", exact=False).is_visible()
    assert numbers.locator("thead small").first.is_visible()
    assert numbers.locator("thead small").first.bounding_box()["width"] > 30
    page.set_viewport_size({"width": 1280, "height": 800})
    assert scores.get_by_role("button", name="Numbers", pressed=True).is_visible()
    assert numbers.locator("tbody td[title]").evaluate_all(
        "cells => cells.map(c => c.title)"
    ) == [p["id"] for p in measurements]
    # The chosen prediction follows the measurement, including after a switch.
    def check_first(key):
        heading = numbers.locator("thead th.is-selected")
        assert heading.count() == 1
        assert numbers.locator("tbody tr").first.locator("td[title] + td.is-selected").count() == 1
        assert heading.text_content().startswith(picker.locator("option:checked").inner_text())
        assert picker.input_value() == key

    check_first(selected)
    picker.select_option(index=0)
    check_first(next(iter(task["theories"])))
    picker.select_option(selected)
    check_first(selected)
    # The numerical view prints prediction minus experiment to five significant digits.
    actual = [
        float(s[2:].replace("−", "-"))
        for s in numbers.locator("small").all_text_contents()
        if s.startswith("Δ ")
    ]
    expected = [
        value - p["value"]
        for p in measurements
        for k in dict.fromkeys([selected, *task["theories"]])
        if (value := p["predictions"][k]["prediction"]) is not None
    ]
    assert actual and all(
        isclose(a, b, rel_tol=5e-5) for a, b in zip(actual, expected, strict=True)
    )
    observable.click()
    assert numbers.is_hidden() and collapsed.count() == len(task["scores"])


def check_destinations(page, site):
    # Let the browser process the fragment during initial document load.
    page.route(
        "**/javascripts/gallery.js",
        lambda route: route.fulfill(path=site / "javascripts/gallery.js"),
    )
    page.goto(
        "https://guide.test/benchmarks/electron_phonon/mendonca_2026_dicke_ising/#note-double-the-photon-density-from-eq-a2-to-recover-fig-2b"
    )
    note = page.locator("details.reproduction:has(#note-photon-density)")
    assert note.evaluate(
        "el => el.open && el.querySelector('summary') === document.activeElement"
    )
    page.goto("https://guide.test/benchmarks/lgt/sala_2018_lgt/#comparison-1805-tablei")
    page.add_style_tag(path=site / "stylesheets/benchmarks.css")
    page.add_script_tag(path=site / "javascripts/benchmarks.js")
    table = page.locator("#values-vacuum-energy")
    assert table.locator("summary").evaluate("el => el === document.activeElement")
    picker = table.locator("select")
    picker.select_option(index=1)
    actual = table.locator("dd").all_text_contents()
    expected = table.locator("tbody tr").nth(1).locator("td").all_text_contents()
    assert actual and actual == expected
    assert table.locator("table").is_hidden()
    table.locator("button").click()
    assert table.locator("table").is_visible()
    assert picker.is_hidden()


def check(site: Path) -> None:
    def serve(route):
        url = urlsplit(route.request.url)
        path = site / url.path.lstrip("/") / "index.html"
        if url.hostname == "guide.test" and path.is_file():
            route.fulfill(path=path)
        else:
            route.abort()

    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 375, "height": 800})
        page.set_default_timeout(5000)
        page.route("**/*", serve)
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        check_queue(page, site)
        check_explorer(page, site)
        check_experiments(page, site)
        check_destinations(page, site)
        check_theories(page, site)
        assert not errors, errors
        browser.close()


if __name__ == "__main__":
    check(Path(argv[1]))
