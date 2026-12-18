"""Read evidence submitted for a reproduction task, independently of review."""

import re
from pathlib import Path
from typing import Annotated
from urllib.parse import urlsplit

import msgspec
import yaml
from benchmark_data import ROOT, read

Text = Annotated[str, msgspec.Meta(pattern=r"\S")]
Handle = Annotated[
    str, msgspec.Meta(pattern=r"^[A-Za-z0-9]+(?:-[A-Za-z0-9]+)*$", max_length=39)
]
ORCID = Annotated[
    str, msgspec.Meta(pattern=r"^[0-9]{4}-[0-9]{4}-[0-9]{4}-[0-9]{3}[0-9X]$")
]


def _plain(text: str) -> None:
    if "{tag:" in text or re.search(
        r"[\x00-\x08\x0b-\x1f\x7f]|</?[a-zA-Z][\w-]*(?:\s+[^<>]*)?/?>|\][\[(]", text
    ):
        raise ValueError("use plain text without markup")


class Credit(
    msgspec.Struct, forbid_unknown_fields=True, omit_defaults=True, frozen=True
):
    """Public attribution, with optional links to disambiguate names."""

    name: Text
    github: Handle | None = None
    orcid: ORCID | None = None
    affiliation: Text | None = None

    def __post_init__(self):
        for field in (self.name, self.github, self.orcid, self.affiliation):
            if field:
                _plain(field)
                if "\n" in field or "\t" in field:
                    raise ValueError("use one line per credit field")
        if self.orcid:
            # ISO 7064 MOD 11-2 represents a check digit of 10 as X.
            total = 0
            for digit in self.orcid.replace("-", "")[:-1]:
                total = 2 * (total + int(digit))
            if self.orcid[-1] != "0123456789X"[(12 - total) % 11]:
                raise ValueError("invalid ORCID check digit")


Credits = Annotated[list[Credit], msgspec.Meta(min_length=1)]


def check_credits(people: list[Credit] | None) -> None:
    if not people:
        return
    handles = [c.github.lower() for c in people if c.github]
    orcids = [c.orcid for c in people if c.orcid]
    if any(len(set(ids)) != len(ids) for ids in (people, handles, orcids)):
        raise ValueError("duplicate contributor")


class Contribution(msgspec.Struct, forbid_unknown_fields=True, omit_defaults=True):
    task: Text
    evidence: Text
    comparison: Text
    limits: Text
    contributors: Credits | None = None

    def __post_init__(self):
        _check_evidence(self.evidence)
        _plain(self.comparison)
        _plain(self.limits)
        check_credits(self.contributors)


def _check_evidence(value: str) -> None:
    if value.startswith("https://"):
        url = urlsplit(value)
        # A hostname or bracketed IPv6 address, optionally followed by a port.
        host = r"(?:[\w-]+(?:\.[\w-]+)*|\[[a-fA-F0-9:.]+\])(?::[0-9]+)?"
        if (
            not re.fullmatch(host, url.netloc)
            or url.port == 0
            or re.search(r'[\s\\<>"\x00-\x1f\x7f]|\]\(', value)
        ):
            raise ValueError("expected one HTTPS URL without credentials")
        return

    filename, _, fragment = value.partition("#")
    lines = re.fullmatch(r"L([1-9][0-9]*)(?:-L([1-9][0-9]*))?", fragment)
    if "#" in value and (not lines or lines[2] and int(lines[2]) < int(lines[1])):
        raise ValueError("expected a line reference such as #L3 or #L3-L5")
    if not all(re.fullmatch(r"[\w-][\w.+-]*", part) for part in filename.split("/")):
        raise ValueError("expected an HTTPS URL or a repository-relative path")
    path = ROOT / filename
    if not path.resolve().is_relative_to(ROOT.resolve()) or not path.is_file():
        raise ValueError(f"expected an existing file in the repository: {filename}")
    if lines:
        end = int(lines[2] or lines[1])
        with path.open("rb") as stream:
            for number, _ in enumerate(stream, 1):
                if number == end:
                    break
            else:
                raise ValueError(f"{filename} has no line {end}")


def load_contributions(
    tasks: dict, directory: Path = ROOT / "benchmarks/contributions"
) -> dict[str, list[dict]]:
    """Group submissions by task in filename order without changing review status."""
    grouped = {}
    seen = set()
    if not directory.exists():
        return grouped
    if directory.is_symlink() or not directory.is_dir():
        raise ValueError(f"{directory}: expected a regular contribution directory")
    source = directory.resolve().relative_to(ROOT.resolve())
    for path in sorted(directory.iterdir()):
        if path.suffix.lower() not in {".yaml", ".yml"}:
            continue
        try:
            if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*\.ya?ml", path.name):
                raise ValueError(
                    "use a lowercase hyphenated filename ending in .yml or .yaml"
                )
            if path.is_symlink() or not path.is_file():
                raise ValueError("expected a regular contribution file")
            entry = msgspec.convert(read(path), type=Contribution)
            if entry.task not in tasks:
                raise ValueError(f"unknown task {entry.task}")
            key = (entry.task, entry.evidence, entry.comparison, entry.limits)
            if key in seen:
                raise ValueError("duplicate contribution")
            seen.add(key)
            item = msgspec.to_builtins(entry)
            item["file"] = (source / path.name).as_posix()
            grouped.setdefault(entry.task, []).append(item)
        except (ValueError, yaml.YAMLError, OSError) as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
    return grouped
