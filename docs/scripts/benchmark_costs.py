"""Compute costs from one row per allocation, including unsuccessful attempts."""

import csv
from collections import defaultdict
from datetime import datetime
from functools import lru_cache
import math
from pathlib import Path

from benchmark_data import ROOT, catalog, read


def account(stages, rows):
    """Sum resource seconds first. A shared stage has a single accounting entry."""
    seen = set()
    totals = defaultdict(lambda: dict(count=0, core=0, gpu=0, failed=0, active=0))
    devices = set()
    for row in rows:
        key = row["allocation"]
        if not key or key in seen:
            raise ValueError(f"Missing or repeated allocation {key!r}")
        seen.add(key)
        stage = row["stage"]
        if stage not in stages:
            raise ValueError(f"Unknown computation {stage!r}")
        t, c, g = (int(row[k]) for k in ("elapsed_s", "cores", "accelerators"))
        if min(t, c, g) < 0 or not c + g or bool(row["device"]) != bool(g):
            raise ValueError(f"Inconsistent allocation {key}")
        if g:
            devices.add(row["device"])
        state = row["state"]
        if state not in {
            "completed",
            "running",
            "cancelled",
            "failed",
            "out_of_memory",
            "timeout",
        }:
            raise ValueError(f"Unknown state {state!r}")
        if row["cpu_s"]:
            seconds = float(row["cpu_s"])
            if not math.isfinite(seconds) or seconds < 0:
                raise ValueError(f"Invalid CPU time {key}")
        if row["max_rss_kib"] and int(row["max_rss_kib"]) < 0:
            raise ValueError(f"Invalid memory measurement {key}")
        datetime.fromisoformat(row["start_utc"])
        item = totals[stage]
        item["count"] += 1
        item["core"] += c * t
        item["gpu"] += g * t
        if state == "running":
            item["active"] += 1
        elif state != "completed":
            item["failed"] += c * t
    if missing := stages.keys() - totals.keys():
        raise ValueError(f"Missing allocations for {sorted(missing)}")
    if len(devices) > 1:
        raise ValueError("Report different accelerator models separately.")
    return dict(totals), next(iter(devices), "Accelerator")


@lru_cache(maxsize=1)
def reports():
    """Load each measurement once, independent of the number of papers using it."""
    known = {
        p["arxiv"]
        for page in catalog().values()
        for p in page["papers"]
        if "arxiv" in p
    }
    records = []
    for path in sorted((ROOT / "benchmarks/resources").glob("*/record.yml")):
        data = read(path)
        stages = data["stages"]
        for key, a in stages.items():
            if not a["method"] or not a["target"] or not a["role"]:
                raise ValueError(f"{path}: missing purpose for {key}")
            if unknown := set(a["papers"]) - known:
                raise ValueError(f"{path}: unknown paper revisions {sorted(unknown)}")
        with path.with_name("allocations.csv").open(newline="", encoding="utf-8") as f:
            totals, device = account(stages, csv.DictReader(f))
        groups = {}
        for key, bill in totals.items():
            tag = stages[key]["group"]
            if tag not in groups:
                groups[tag] = dict.fromkeys(bill, 0)
            for k, v in bill.items():
                groups[tag][k] += v
        records.append(
            dict(
                **data,
                folder=path.parent.relative_to(ROOT).as_posix(),
                device=device,
                totals=totals,
                groups=groups,
                total={
                    k: sum(a[k] for a in groups.values())
                    for k in next(iter(groups.values()))
                },
            )
        )
    return records


def costs_for(page):
    """Give references to the original accounting rows without charging a second time."""
    ids = {p["arxiv"] for p in page["papers"] if "arxiv" in p}
    for record in reports():
        keys = [
            key for key, a in record["stages"].items() if ids.intersection(a["papers"])
        ]
        if keys:
            yield record, keys
