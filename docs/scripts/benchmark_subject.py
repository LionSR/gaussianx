"""Shape of an authored benchmark subject, before links or measurements resolve.

The queue validates questions with the same types as standalone tasks. Ledgers
define their own columns. Their row keys are checked against those columns.
"""

from typing import Annotated, Any, Literal

import msgspec
from benchmark_audit import Audit
from msgspec import UNSET, UnsetType

Text = Annotated[str, msgspec.Meta(pattern=r"\S")]
Names = list[Text]
Scalar = Text | int | float


class Record(msgspec.Struct, forbid_unknown_fields=True, omit_defaults=True):
    pass


class SavedField(Record):
    file: Text
    field: Text
    axis: int | UnsetType = UNSET
    where: dict[Text, Scalar] | UnsetType = UNSET


class MetricValue(Record):
    metric: Text
    local: Scalar | SavedField | UnsetType = UNSET
    paper: Scalar | UnsetType = UNSET

    def __post_init__(self):
        if self.local is self.paper is UNSET:
            raise ValueError("give at least one measured or published value")


class Source(Record):
    """Cite a file with optional commit, a saved measurement or a submission."""

    file: Text | UnsetType = UNSET
    commit: Text | UnsetType = UNSET
    measurement: Text | UnsetType = UNSET
    submission: Text | UnsetType = UNSET


Sources = Annotated[list[Source], msgspec.Meta(min_length=1)]


class Paper(Record):
    arxiv: Text
    authors: Text
    comparison: Text
    coverage: Text
    tags: Names
    anchor: Text | UnsetType = UNSET
    references: dict[Text, Text] | UnsetType = UNSET
    panels: dict[Text, Names] | UnsetType = UNSET


class Part(Record):
    body: Text
    key: Text | UnsetType = UNSET
    title: Text | UnsetType = UNSET
    role: Text | UnsetType = UNSET
    tags: Names | UnsetType = UNSET
    refs: Names | UnsetType = UNSET
    limits: Names | UnsetType = UNSET
    sources: Sources | UnsetType = UNSET


class Finding(Record):
    id: Text
    note: Text
    aliases: Names | UnsetType = UNSET
    refs: Names | UnsetType = UNSET
    tags: Names | UnsetType = UNSET
    limits: Names | UnsetType = UNSET
    sources: Sources | UnsetType = UNSET
    body: Text | UnsetType = UNSET
    parts: list[Part] | UnsetType = UNSET
    collapsed: bool | UnsetType = UNSET
    question: dict[str, Any] | UnsetType = UNSET
    next_check: Text | UnsetType = UNSET
    followup: Text | UnsetType = UNSET


class Ledger(Record):
    rows: list[dict[Text, Text | Names]]
    columns: dict[Text, Text] | UnsetType = UNSET
    guide: Text | UnsetType = UNSET


class Table(Record):
    id: Text
    guide: Text
    columns: Names
    rows: list[list[str | int | float]]
    refs: Names | UnsetType = UNSET
    row_headers: int | UnsetType = UNSET
    align: list[Literal["left", "center", "right"]] | UnsetType = UNSET

    def __post_init__(self):
        if self.align is not UNSET and len(self.align) != len(self.columns):
            raise ValueError(f"{self.id}: expected an alignment for each column")


class Published(Record):
    image: Text
    alt: Text
    ref: Text
    source: Text
    caption: Text
    panels: Names | UnsetType = UNSET


class Calculation(Record):
    image: Text
    alt: Text
    label: Text | UnsetType = UNSET


class Detail(Record):
    title: Text
    body: Text


class Figure(Record):
    paper: Published | UnsetType = UNSET
    calculation: Calculation | UnsetType = UNSET
    result: Text | UnsetType = UNSET
    details: list[Detail] | UnsetType = UNSET


class Caption(Record):
    source: Text
    ref: Text
    text: Text


class Card(Record):
    path: Text
    alt: Text
    description: Text
    link: Text | UnsetType = UNSET
    coverage: Text | UnsetType = UNSET


class Block(Record):
    section: Text | UnsetType = UNSET
    figure: Figure | UnsetType = UNSET
    table: Table | UnsetType = UNSET
    ledger: Ledger | UnsetType = UNSET
    caption: Caption | UnsetType = UNSET
    gallery: list[Card] | UnsetType = UNSET
    divider: bool | UnsetType = UNSET
    text: Text | UnsetType = UNSET

    id: Text | UnsetType = UNSET
    aliases: Names | UnsetType = UNSET
    level: Literal[2, 3, 4] | UnsetType = UNSET
    coverage: Text | UnsetType = UNSET

    def __post_init__(self):
        kinds = (
            self.section,
            self.figure,
            self.table,
            self.ledger,
            self.caption,
            self.gallery,
            self.divider,
            self.text,
        )
        if sum(item is not UNSET for item in kinds) != 1:
            raise ValueError("use one content type per block")
        if self.section is UNSET and any(
            item is not UNSET for item in (self.id, self.aliases, self.level)
        ):
            raise ValueError(
                "only a section accepts id, aliases and level at block level"
            )
        if self.coverage is not UNSET and self.text is UNSET:
            raise ValueError("block coverage belongs with text")


class SummaryRow(Record):
    target: Text
    calculation: Text
    limits: Text
    coverage: Text | UnsetType = UNSET


class Comparison(Record):
    rows: list[SummaryRow]
    order: float | UnsetType = UNSET
    heading: Text | UnsetType = UNSET
    anchor: Text | UnsetType = UNSET
    section: Text | UnsetType = UNSET
    target_label: Text | UnsetType = UNSET
    footer: Text | UnsetType = UNSET


class Subject(Record):
    title: Text
    illustration: Text
    label: Text
    citation: Text
    method_label: Text
    modules: Text
    papers: list[Paper]
    content: list[Block]
    id: Text | UnsetType = UNSET
    nav_title: Text | UnsetType = UNSET
    nav_order: float | UnsetType = UNSET
    order: float | UnsetType = UNSET
    intro: Text | UnsetType = UNSET
    subtitle: Text | UnsetType = UNSET
    method: Text | UnsetType = UNSET
    compute: Text | UnsetType = UNSET
    scope_note: Text | UnsetType = UNSET
    audit: Audit | UnsetType = UNSET
    measurements: dict[Text, MetricValue] | UnsetType = UNSET
    notes: list[Finding] | UnsetType = UNSET
    comparison: Comparison | UnsetType = UNSET


def validate_subject(data: dict, path: str) -> None:
    """Preserve authored strings, column order and absent fields for Markdown."""
    try:
        msgspec.convert(data, type=Subject)
    except msgspec.ValidationError as exc:
        raise ValueError(f"{path}: {exc}") from exc
