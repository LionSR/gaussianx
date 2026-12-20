"""Tell whether a record or its saved data changed since its independent audit."""

import datetime
import hashlib
import json
import re
from pathlib import Path
from typing import Annotated, Literal

import msgspec

DATA_FILE = re.compile(r"[\w./+-]+\.(?:csv(?:\.gz)?|json|nc|npy|npz)\b")


class Audit(msgspec.Struct, forbid_unknown_fields=True):
    date: datetime.date
    by: Annotated[str, msgspec.Meta(pattern=r"\S")]
    verdict: Literal["passed", "findings"]
    report: Annotated[str, msgspec.Meta(pattern=r"^https://[^\s)]+$")]
    digest: Annotated[str, msgspec.Meta(pattern=r"^sha256:[0-9a-f]{16}$")]


def _strings(value):
    if isinstance(value, dict):
        value = value.values()
    elif not isinstance(value, list):
        yield str(value)
        return
    for item in value:
        yield from _strings(item)


def cited_data(record: dict, root: Path) -> list[str]:
    """List the saved data the record names, relative to `root` (benchmarks/).

    Scripts and library code are left out, so a refactor keeps an audit current.
    """
    names = {
        name.rpartition("benchmarks/")[2]
        for key, value in record.items()
        if key != "audit"
        for text in _strings(value)
        for name in DATA_FILE.findall(text)
    }
    return sorted(
        name
        for name in names
        if (root / name).resolve().is_relative_to(root.resolve())
        and (root / name).is_file()
    )


def audit_digest(record: dict, root: Path) -> str:
    """Hash the record as read from YAML, without its audit, and the cited data."""
    text = {key: value for key, value in record.items() if key != "audit"}
    data = {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in cited_data(record, root)
    }
    content = json.dumps([text, data], sort_keys=True, default=str)
    return "sha256:" + hashlib.sha256(content.encode()).hexdigest()[:16]


def resolve_audit(record: dict, root: Path) -> None:
    """Replace the digest by the state shown on the site. An old audit is valid."""
    if "audit" not in record:
        return
    audit = msgspec.to_builtins(msgspec.convert(record["audit"], type=Audit))
    current = audit.pop("digest") == audit_digest(record, root)
    record["audit"] = dict(audit, state=audit["verdict"] if current else "changed")


def audit_block(record: dict, root: Path) -> str:
    """The block an auditor returns with the report, ready to paste in the record."""
    files = [f"#   benchmarks/{name}" for name in cited_data(record, root)]
    return "\n".join(
        [
            "audit:",
            f"  date: {datetime.date.today()}",
            "  by:       # person or model",
            "  verdict:  # passed or findings",
            "  report:   # link to the report or pull request",
            f"  digest: {audit_digest(record, root)}",
            "# The digest covers the record and "
            + (
                "these data files:" if files else "no data file, because it cites none."
            ),
            *files,
        ]
    )
