"""Count distinct, explicitly reviewed papers from the benchmark catalogue."""

from collections import Counter
from dataclasses import dataclass

from benchmark_data import (
    calculation_tags,
    catalog,
    tag_config,
    visible_tags,
    vocabulary,
)


@dataclass(frozen=True)
class CoverageCounts:
    by_tag: dict[str, int]

    @property
    def total(self) -> int:
        return sum(self.by_tag.values())

    @property
    def choices(self):
        for key in tag_config()["views"]["papers"]:
            yield key, vocabulary()[key]["label"], self.by_tag[key]

    @property
    def summary(self) -> str:
        items = [f"**{self.total} papers**"]
        for key, label, amount in self.choices:
            plural = vocabulary()[key].get("plural", label)
            items.append(f"{amount} {(label if amount == 1 else plural).lower()}")
        return " · ".join(items)


def coverage_counts(pages=None) -> CoverageCounts:
    labels = {}
    for page in (catalog() if pages is None else pages).values():
        for paper in page["papers"]:
            key = paper["arxiv"].split("v")[0]
            if key in labels:
                raise ValueError(f"Duplicate paper {key}")
            [label] = visible_tags(paper, "papers")
            computations = calculation_tags(page, paper)
            if label in {"full", "calculated"}:
                if not computations or "partial" in computations:
                    raise ValueError(
                        f"{vocabulary()[label]['label']} conflicts with missing or partial coverage for {key}"
                    )
                if label == "full" and computations != {"matched"}:
                    raise ValueError(
                        f"Full match requires every calculation to be matched for {key}"
                    )
            labels[key] = label
    counts = Counter(labels.values())
    return CoverageCounts({key: counts[key] for key in tag_config()["views"]["papers"]})
