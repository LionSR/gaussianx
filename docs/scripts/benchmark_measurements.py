"""Read saved benchmark outputs, and the scalar settings records declare from them."""

import csv
import gzip
import json
import math
from collections.abc import Mapping
from pathlib import Path


def _equal(cell: str, wanted: str | int | float) -> bool:
    if isinstance(wanted, str):
        return cell == wanted
    try:
        return float(cell) == wanted
    except ValueError:
        return False


def saved(path: Path, where: Mapping[str, str | int | float] | None = None):
    """Read one saved benchmark output without running the driver that wrote it.

    A CSV table, gzipped or not, gives one dictionary of strings per row,
    keeping the rows whose columns equal every value in ``where``; a number is
    compared as a number. A repeated column, a row of another length than the
    header, or a ``where`` column that is not in the header is an error. A
    NetCDF or NPZ file gives a dictionary of NumPy arrays, and a JSON file its
    document. Only NetCDF imports JAX, through ``gaussianx.experiment``.
    """
    path = Path(path)
    is_csv = path.name.endswith((".csv", ".csv.gz"))
    if where and not is_csv:
        raise ValueError(f"{path.name}: only a CSV table selects rows")
    if path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8"))
    if path.suffix == ".nc":
        from gaussianx.experiment import read_arrays

        return read_arrays(path, as_dict=True)
    if path.suffix == ".npz":
        import numpy as np

        with np.load(path, allow_pickle=False) as stored:
            return dict(stored)
    if not is_csv:
        raise ValueError(f"Unsupported benchmark file {path.name}")
    where = where or {}
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        if len(set(header)) != len(header):
            raise ValueError(f"{path.name}: duplicate column")
        if missing := where.keys() - set(header):
            raise ValueError(f"{path.name}: missing columns {sorted(missing)}")
        rows = []
        for line, cells in enumerate(reader, 2):
            if not cells:  # a blank line, as csv.DictReader skips it
                continue
            if len(cells) != len(header):
                raise ValueError(f"{path.name}:{line}: row length differs from the header")
            row = dict(zip(header, cells, strict=True))
            if all(_equal(row[k], v) for k, v in where.items()):
                rows.append(row)
    return rows


def scalar(source: dict, root: Path) -> int | float | str:
    """Read a JSON field, CSV column or row, or a scalar or dimension of an NPZ or NetCDF array."""
    if not all(
        isinstance(source.get(k), str) and source[k].strip() for k in ("file", "field")
    ):
        raise ValueError(f"Expected a benchmark file and field, got {source}")
    path = (root / source["file"]).resolve()
    if not path.is_relative_to(root.resolve()) or not path.is_file():
        raise ValueError(f"Missing file under benchmarks/: {source['file']}")
    field = source["field"]
    keys = {"file", "field"}
    if path.suffix in (".npz", ".nc") and "axis" in source:
        keys.add("axis")
    if path.suffix == ".csv" and "where" in source:
        keys.add("where")
    if set(source) != keys:
        raise ValueError(f"{path.name}: expected {sorted(keys)}")
    where = source.get("where")
    if "where" in source and (
        not isinstance(where, dict)
        or not where
        or any(
            type(v) not in (str, int, float)
            or (type(v) is float and not math.isfinite(v))
            or not str(v).strip()
            for v in where.values()
        )
    ):
        raise ValueError(f"{path.name}: invalid CSV selector")
    data = saved(path, where)
    if path.suffix == ".json":
        value = data
        for key in field.split("/"):
            if not isinstance(value, dict) or key not in value:
                raise ValueError(f"{path.name}: missing field {field}")
            value = value[key]
    elif path.suffix == ".csv":
        if "where" in source and len(data) != 1:
            raise ValueError(f"{path.name}: selector must match exactly one row")
        if not data or field not in data[0]:
            raise ValueError(f"{path.name}: expected one column named {field}")
        values = {row[field] for row in data}
        if len(values) != 1 or not values.isdisjoint({""}):
            raise ValueError(f"{path.name}: {field} must have one consistent value")
        value = json.loads(values.pop())
    else:
        axis = source.get("axis")
        if field not in data:
            raise ValueError(f"{path.name}: missing array {field}")
        array = data[field]
        if axis is None:
            # A zero-dimensional array stores a setting such as a lead length
            if array.ndim:
                raise ValueError(f"{path.name}: {field} is not a scalar; give an axis")
            value = array.item()
        elif type(axis) is not int or not 0 <= axis < array.ndim:
            raise ValueError(f"{path.name}: invalid dimension {field}[{axis}]")
        else:
            value = array.shape[axis]
    if (
        type(value) not in (int, float, str)
        or (isinstance(value, str) and not value.strip())
        or (type(value) is float and not math.isfinite(value))
    ):
        raise ValueError(f"{path.name}: expected a scalar at {field}")
    return value


def resolve_measurements(page: dict, root: Path) -> None:
    """Resolve reusable measurements once, keeping the artifact pointer for export."""
    values = {}
    for name, spec in page.get("measurements", {}).items():
        if not isinstance(spec, dict) or set(spec) - {"local", "paper", "metric"}:
            raise ValueError(f"{page['path']}: invalid measurement {name}")
        value = dict(spec, id=name)
        if isinstance(spec.get("local"), dict):
            value["source"] = spec["local"]
            value["local"] = scalar(value["source"], root)
        values[name] = value

    def resolve(item):
        for source in item.get("sources", []):
            if isinstance(source, dict) and "measurement" in source:
                key = source["measurement"]
                if not isinstance(key, str) or "source" not in values.get(key, {}):
                    raise ValueError(
                        f"{page['path']}: expected a saved measurement, got {key}"
                    )
                used.add(key)
        if "limits" not in item:
            return
        names = item["limits"]
        if (
            not isinstance(names, list)
            or not all(isinstance(k, str) and k in values for k in names)
            or len(set(names)) != len(names)
        ):
            raise ValueError(f"{page['path']}: invalid measurement references {names}")
        item["limits"] = [values[k] for k in names]
        used.update(names)

    used = set()
    for block in page["content"]:
        for row in block.get("ledger", {}).get("rows", []):
            resolve(row)
    for note in page.get("notes", []):
        resolve(note)
        for part in note.get("parts", []):
            resolve(part)
    if unused := values.keys() - used:
        raise ValueError(f"{page['path']}: unused measurements {sorted(unused)}")
    page["measurements"] = values
