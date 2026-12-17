r"""Command-line inspection tool: ``python -m vargaussx.experiment {list,show,table}``."""

from __future__ import annotations

import csv
import io
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import msgspec

from .cli import subcommand_cli
from .store import ROOT, Run, records, runs


def _format_plain_table(rows: list[dict]) -> str:
    """Format flat record dictionaries into an aligned plain-text table."""
    if not rows:
        return ""
    columns: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row:
            if key not in seen:
                seen.add(key)
                columns.append(key)

    def _cell(value: object) -> str:
        return "" if value is None else str(value)

    widths = {
        col: max(len(col), *(len(_cell(row.get(col))) for row in rows))
        for col in columns
    }
    header = "  ".join(col.ljust(widths[col]) for col in columns)
    rule = "  ".join("-" * widths[col] for col in columns)
    body = [
        "  ".join(_cell(row.get(col)).ljust(widths[col]) for col in columns)
        for row in rows
    ]
    return "\n".join([header, rule, *body])


def main(argv: Sequence[str] | None = None) -> None:
    r"""Run the ``vargaussx.experiment`` terminal inspector."""

    def list_(root: Path = ROOT) -> None:
        """List recorded runs with hash id, completion status, and directory name."""
        found = list(runs(root))
        if not found:
            print(f"No runs found in {Path(root)}.")
            return
        for run in found:
            status = "complete" if run.complete else "pending "
            print(f"{run.id}  {status}  {run.path.name}")

    def show_(ref: str, /, root: Path = ROOT) -> None:
        """Display the config, metrics, and artifacts of a single run."""
        run = Run.find(ref, root=root)
        print(f"Run: {run.path}")
        print(f"Complete: {run.complete}")
        print("\n[config.json]")
        print(
            msgspec.json.format(
                msgspec.json.encode(run.raw_config, order="deterministic"), indent=2
            ).decode("utf-8")
        )
        if run.metrics_path.is_file():
            print("\n[metrics.json]")
            print(
                msgspec.json.format(
                    msgspec.json.encode(run.metrics, order="deterministic"), indent=2
                ).decode("utf-8")
            )
        eqx_files = sorted(p.name for p in run.path.glob("*.eqx"))
        if eqx_files:
            print("\n[checkpoints]")
            for name in eqx_files:
                print(f"  {name}")
        if run.arrays_path.is_file():
            arrays = run.load_arrays()
            print("\n[arrays.npz]")
            for key, arr in arrays.items():
                print(f"  {key}: shape={arr.shape}, dtype={arr.dtype}")

    def table_(
        root: Path = ROOT,
        format: Literal["text", "csv", "json"] = "text",
    ) -> None:
        """Print a flat summary table of all runs under ``root``."""
        rows = records(root=root)
        if not rows:
            print(f"No runs found in {Path(root)}.")
            return
        if format == "json":
            print(
                msgspec.json.format(
                    msgspec.json.encode(rows, order="deterministic"), indent=2
                ).decode("utf-8")
            )
            return
        if format == "csv":
            columns: list[str] = []
            seen: set[str] = set()
            for row in rows:
                for key in row:
                    if key not in seen:
                        seen.add(key)
                        columns.append(key)
            buf = io.StringIO()
            writer = csv.DictWriter(buf, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
            print(buf.getvalue(), end="")
            return
        print(_format_plain_table(rows))

    subcommand_cli(
        {"list": list_, "show": show_, "table": table_},
        argv=argv,
        prog="python -m vargaussx.experiment",
    )


if __name__ == "__main__":
    main()
