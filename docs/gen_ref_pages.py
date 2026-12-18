"""Automatic API reference & root-doc generator for MkDocs (`mkdocs-gen-files`).

Discovers every public module under ``src/gaussianx/`` and writes a corresponding
``mkdocstrings`` page under ``reference/``, plus mirrors root ``NOTATION.md`` and
``benchmarks/README.md`` into the built site with repo-relative links rewritten
to GitHub URLs so every benchmark PDF/CSV/script link resolves cleanly.
"""

from pathlib import Path
import re

import mkdocs_gen_files

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
REPO_BLOB = "https://github.com/LionSR/gaussianx/blob/main"
_MD_LINK_RE = re.compile(r"(!?\[(?:[^\[\]]|\[[^\[\]]*\])*\]\()([^)]+)(\))")


def _rewrite_links(text: str, base_dir: str) -> str:
    """Rewrite repo-relative Markdown links to GitHub blob URLs for mirrored pages."""

    def repl(match: re.Match[str]) -> str:
        prefix, target, suffix = match.groups()
        if target.startswith(("http://", "https://", "#", "mailto:")):
            return match.group(0)
        rel = (Path(base_dir) / target).as_posix()
        # Normalize '..' segments against repository root.
        parts: list[str] = []
        for seg in rel.split("/"):
            if seg in ("", "."):
                continue
            if seg == ".." and parts:
                parts.pop()
            elif seg != "..":
                parts.append(seg)
        return f"{prefix}{REPO_BLOB}/{'/'.join(parts)}{suffix}"

    return _MD_LINK_RE.sub(repl, text)


nav = mkdocs_gen_files.Nav()

# Mirror repository-level canonical markdown docs into the built site.
for src_rel, dst_rel, base_dir in (
    ("NOTATION.md", "notation.md", ""),
    ("benchmarks/README.md", "benchmarks/table.md", "benchmarks"),
):
    src_path = ROOT / src_rel
    if src_path.exists():
        with mkdocs_gen_files.open(dst_rel, "w") as fd:
            fd.write(_rewrite_links(src_path.read_text(encoding="utf-8"), base_dir))
        mkdocs_gen_files.set_edit_path(dst_rel, src_path.relative_to(ROOT))

# Auto-generate API reference pages for every public Python module in src/gaussianx/.
for path in sorted((SRC / "gaussianx").rglob("*.py")):
    module_path = path.relative_to(SRC).with_suffix("")
    doc_path = path.relative_to(SRC).with_suffix(".md")
    full_doc_path = Path("reference", doc_path)

    parts = tuple(module_path.parts)
    # Skip private implementation modules (except package __init__.py).
    if any(part.startswith("_") and part != "__init__" for part in parts):
        continue

    if parts[-1] == "__init__":
        parts = parts[:-1]
        doc_path = doc_path.with_name("index.md")
        full_doc_path = full_doc_path.with_name("index.md")

    nav[parts] = doc_path.as_posix()

    with mkdocs_gen_files.open(full_doc_path, "w") as fd:
        ident = ".".join(parts)
        fd.write(f"# `{ident}`\n\n::: {ident}\n")

    mkdocs_gen_files.set_edit_path(full_doc_path, path.relative_to(ROOT))

with mkdocs_gen_files.open("reference/SUMMARY.md", "w") as nav_file:
    nav_file.writelines(nav.build_literate_nav())
