"""File discovery utilities."""

import os
from pathlib import Path
from typing import Generator

SUPPORTED_EXTENSIONS = {
    ".jsonl", ".jsonl.zst", ".jsonl.gz", ".parquet", ".arrow",
    ".txt", ".gz", ".zst",
}


def discover_files(
    root: str | Path,
    extensions: set[str] | None = None,
) -> Generator[Path, None, None]:
    """Recursively discover files by extension under root."""
    root = Path(root)
    exts = extensions or SUPPORTED_EXTENSIONS
    for dirpath, _, filenames in os.walk(root):
        for fname in filenames:
            fpath = Path(dirpath) / fname
            # Check both full suffix and compound extensions
            if any(fpath.name.endswith(ext) for ext in exts):
                yield fpath


def count_files_by_extension(root: str | Path) -> dict[str, int]:
    """Count files by extension under root."""
    counts: dict[str, int] = {}
    for fpath in discover_files(root):
        ext = _get_extension(fpath)
        counts[ext] = counts.get(ext, 0) + 1
    return counts


def estimate_size_by_extension(root: str | Path) -> dict[str, int]:
    """Estimate total size in bytes by extension."""
    sizes: dict[str, int] = {}
    for fpath in discover_files(root):
        ext = _get_extension(fpath)
        try:
            sizes[ext] = sizes.get(ext, 0) + fpath.stat().st_size
        except OSError:
            pass
    return sizes


def _get_extension(fpath: Path) -> str:
    """Get compound extension like .jsonl.zst or single like .parquet."""
    name = fpath.name
    if name.endswith(".jsonl.zst"):
        return ".jsonl.zst"
    if name.endswith(".jsonl.gz"):
        return ".jsonl.gz"
    return fpath.suffix
