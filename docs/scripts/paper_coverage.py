"""Read the explicit paper classifications in the benchmark index.

The Markdown table is the source of truth. When updating a paper, check its
numerical results and its scope, then edit the label and the evidence together.
A list of panels or the absence of a scope warning cannot establish a match.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass

_PAPER = re.compile(r"arxiv\.org/abs/(\d{4}\.\d{4,5})(?:v\d+)?\)")
_LABELS = ("Full match", "Partial", "Unconfirmed", "Theory")


@dataclass(frozen=True)
class CoverageCounts:
    """Counts of distinct papers. 'other' means agreement remains unconfirmed."""

    full: int
    partial: int
    other: int
    theory: int

    @property
    def numerical(self) -> int:
        return self.full + self.partial + self.other

    @property
    def total(self) -> int:
        return self.numerical + self.theory

    @property
    def summary(self) -> str:
        matches = "match" if self.full == 1 else "matches"
        return (
            f"**{self.total} papers** · {self.full} full {matches} · "
            f"{self.partial} partial · {self.other} unconfirmed · {self.theory} theory"
        )


def paper_statuses(index: str) -> dict[str, str]:
    """Return one reviewed label per arXiv identifier, ignoring version suffixes."""
    papers = {}
    for number, line in enumerate(index.splitlines(), 1):
        if not line.lstrip().startswith("| ["):
            continue
        _, first, scope = line.split("|", 2)
        ids = _PAPER.findall(first)
        labels = re.findall(r"\*\*([^*]+)\*\*", first)
        if len(ids) != 1 or len(labels) != 1 or labels[0] not in _LABELS:
            raise ValueError(
                f"Expected one paper and one of {_LABELS} at index line {number}"
            )
        paper, label = ids[0], labels[0]
        if paper in papers:
            raise ValueError(f"Duplicate paper {paper} at index line {number}")
        if not scope.strip(" |") or ".md" not in first:
            raise ValueError(f"Missing comparison link or scope for {paper}")
        if label == "Full match" and 'class="scope"' in scope:
            raise ValueError(f"Full match conflicts with scope warning for {paper}")
        papers[paper] = label
    missing = set(_PAPER.findall(index)) - papers.keys()
    if not papers or missing:
        raise ValueError(
            f"Check the paper coverage rows in the benchmark index. Missing {sorted(missing)}"
        )
    return papers


def coverage_counts(index: str) -> CoverageCounts:
    """Count the reviewed labels and check the visible summary before rendering badges."""
    labels = Counter(paper_statuses(index).values())
    counts = CoverageCounts(*(labels[key] for key in _LABELS))
    if counts.summary not in index.splitlines():
        raise ValueError(f"Update the benchmark index summary to {counts.summary!r}")
    return counts


def paper_sections(html: str) -> str:
    """Keep the original section links when folding the paper tables by topic."""

    def section(match: re.Match[str]) -> str:
        heading, note, table = match.groups()
        # The heading keeps its anchor. An extra link inside the summary
        # would give a keyboard user two actions on the same control.
        heading = re.sub(r'<a class="headerlink"[^>]*>.*?</a>', "", heading)
        return (
            '<details class="guide paper-topic">'
            f"<summary>{heading}</summary>{note}{table}</details>"
        )

    return re.sub(
        r'(<h3 id="[^"]+">.*?</h3>)\s*((?:<p>.*?</p>\s*)?)(<table>.*?</table>)',
        section,
        html,
        flags=re.DOTALL,
    )
