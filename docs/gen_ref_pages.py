"""Build the API reference and its navigation from public Python modules."""

import json
from collections import defaultdict
from pathlib import Path

import mkdocs_gen_files

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
nav = mkdocs_gen_files.Nav()

# Derive both the sidebar and the in-page package directories from the same
# public paths. Imported aliases do not necessarily have their own pages.
modules: dict[tuple[str, ...], Path] = {}
submodules: dict[tuple[str, ...], list[str]] = defaultdict(list)
for path in sorted((SRC / "gaussianx").rglob("*.py")):
    module_path = path.relative_to(SRC).with_suffix("")
    parts = tuple(module_path.parts)
    # Skip private implementation modules (except package __init__.py).
    if any(part.startswith("_") and part != "__init__" for part in parts):
        continue

    if parts[-1] == "__init__":
        parts = parts[:-1]
    modules[parts] = path
    submodules[parts[:-1]].append(parts[-1])

for parts, path in modules.items():
    doc_path = path.relative_to(SRC).with_suffix(".md")
    if path.stem == "__init__":
        doc_path = doc_path.with_name("index.md")
    nav[parts] = doc_path.as_posix()

    # The package landing page is hand-written and still renders its exports.
    if parts == ("gaussianx",):
        continue

    full_doc_path = Path("reference", doc_path)
    with mkdocs_gen_files.open(full_doc_path, "w") as fd:
        ident = ".".join(parts)
        # Allow long paths to wrap at package boundaries on small screens.
        title = ".<wbr>".join(parts)
        fd.write(f"# {title}\n\n::: {ident}\n")
        children = sorted(submodules.get(parts, ()))
        if children:
            fd.write(
                f"    options:\n      extra:\n        submodules: {json.dumps(children)}\n"
            )

    mkdocs_gen_files.set_edit_path(full_doc_path, path.relative_to(ROOT))

with mkdocs_gen_files.open("reference/SUMMARY.md", "w") as nav_file:
    nav_file.writelines(nav.build_literate_nav())
