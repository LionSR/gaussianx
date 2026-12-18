"""Check that the built task editor produces a shareable draft, entirely offline."""

from pathlib import Path
from sys import argv
from urllib.parse import parse_qs, urlsplit

import yaml
from playwright.sync_api import sync_playwright


def check(site: Path) -> None:
    with sync_playwright() as pw:
        browser = pw.chromium.launch(channel="chrome")
        page = browser.new_page(viewport={"width": 375, "height": 800})
        page.set_default_timeout(5000)
        page.route("**/*", lambda route: route.abort())
        page.set_content((site / "benchmarks/queue/index.html").read_text())
        page.add_script_tag(path=site / "javascripts/queue.js")
        row = page.locator('.queue-task[data-status="open"]').first
        if not row.count():
            # A fully reviewed queue has no submission controls.
            assert not page.locator("[data-submit]").count()
            return
        row.locator("summary").click()
        row.locator("[data-preview]").click()
        key = row.locator(".queue-contribute").get_attribute("data-key")
        prompt = row.locator(".queue-prompt").input_value()
        assert "#task-" + key in prompt
        # Keep repeated instructions out of guide search.
        index = (site / "search/search_index.json").read_text()
        assert key in index and prompt.splitlines()[0] not in index

        row.locator("[data-submit]").click()
        form = row.locator("form")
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
        assert yaml.safe_load(draft.input_value()) == dict(record, task=key)

        form.locator("[data-add]").click()
        assert draft.is_hidden()
        form.locator('[name="name"]').fill("A & B")
        orcid = form.locator('[name="orcid"]')
        orcid.fill("0000-0002-1825-0098")
        review.click()
        assert draft.is_hidden()
        for identifier in ("0000-0002-1825-0097", "0000-0002-1694-233X"):
            orcid.fill("https://orcid.org/" + identifier)
            review.click()
            assert yaml.safe_load(draft.input_value()) == dict(
                record, task=key, contributors=[{"name": "A & B", "orcid": identifier}]
            )
        path = form.locator("[data-download]").get_attribute("download")
        link = urlsplit(form.locator("[data-new-file]").get_attribute("href"))
        assert link.hostname == "github.com"
        assert parse_qs(link.query) == {
            "filename": ["benchmarks/contributions/" + path]
        }
        browser.close()


if __name__ == "__main__":
    check(Path(argv[1]))
