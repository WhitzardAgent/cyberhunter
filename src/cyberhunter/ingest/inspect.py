"""Data inspection: discover and profile local data sources."""

import json
import logging
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from cyberhunter.config import RootConfig
from cyberhunter.utils.files import count_files_by_extension, discover_files, estimate_size_by_extension

logger = logging.getLogger("cyberhunter")


def inspect_data(cfg: RootConfig) -> dict[str, Any]:
    """Inspect both data roots and return a report dict."""
    report: dict[str, Any] = {}

    # Inspect cyber seed corpus
    cyber_root = cfg.paths.cyber_cpt_data_root
    report["cyber_seed"] = _inspect_root(
        cyber_root, "Cyber Seed Corpus",
        sample_fn=_sample_cyber_file,
    )

    # Inspect Nemotron
    nemotron_root = cfg.paths.nemotron_v1_root
    report["nemotron"] = _inspect_root(
        nemotron_root, "Nemotron-CC-v2",
        sample_fn=_sample_nemotron_file,
    )

    return report


def _inspect_root(
    root: Path,
    label: str,
    sample_fn=None,
) -> dict[str, Any]:
    """Inspect a single data root."""
    root = Path(root)
    info: dict[str, Any] = {"label": label, "root": str(root)}

    if not root.exists():
        info["error"] = "Path does not exist"
        return info

    info["file_counts"] = count_files_by_extension(root)
    info["size_by_ext"] = {
        ext: _fmt_size(sz) for ext, sz in estimate_size_by_extension(root).items()
    }
    info["total_files"] = sum(info["file_counts"].values())
    info["total_size_bytes"] = sum(estimate_size_by_extension(root).values())

    # Sample a few files
    samples = []
    sample_files = list(discover_files(root))[:3]
    for fpath in sample_files:
        try:
            if sample_fn:
                sample = sample_fn(fpath)
            else:
                sample = _sample_generic_file(fpath)
            samples.append(sample)
        except Exception as e:
            samples.append({"file": str(fpath), "error": str(e)})
    info["samples"] = samples

    return info


def _sample_cyber_file(fpath: Path) -> dict[str, Any]:
    """Sample a cyber seed JSONL file."""
    result: dict[str, Any] = {"file": fpath.name}
    if fpath.suffix == ".jsonl":
        with open(fpath, "r", encoding="utf-8", errors="replace") as f:
            line = f.readline()
            if line.strip():
                doc = json.loads(line)
                result["fields"] = list(doc.keys())
                result["has_text"] = bool(doc.get("markdown") or doc.get("description"))
                result["has_url"] = "url" in doc
                result["has_category"] = "category" in doc
                if "category" in doc:
                    result["sample_category"] = doc["category"]
    return result


def _sample_nemotron_file(fpath: Path) -> dict[str, Any]:
    """Sample a Nemotron parquet file."""
    result: dict[str, Any] = {"file": fpath.name}
    if fpath.suffix == ".parquet":
        t = pq.read_table(str(fpath))
        result["columns"] = list(t.column_names)
        result["row_count"] = len(t)
        if "metadata" in t.column_names:
            meta = t.column("metadata")[0].as_py()
            result["metadata_keys"] = list(meta.keys()) if isinstance(meta, dict) else str(type(meta))
    return result


def _sample_generic_file(fpath: Path) -> dict[str, Any]:
    """Sample a generic file."""
    return {"file": fpath.name, "extension": fpath.suffix}


def _fmt_size(n: int) -> str:
    """Format bytes as human-readable string."""
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


def write_inspection_report(report: dict[str, Any], out_path: Path) -> None:
    """Write inspection report as Markdown."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Data Inspection Report\n"]

    for key in ("cyber_seed", "nemotron"):
        section = report.get(key, {})
        lines.append(f"## {section.get('label', key)}\n")
        lines.append(f"- Root: `{section.get('root', 'N/A')}`")
        if "error" in section:
            lines.append(f"- **Error**: {section['error']}")
            continue
        lines.append(f"- Total files: {section.get('total_files', 0)}")
        lines.append(f"- Total size: {_fmt_size(section.get('total_size_bytes', 0))}")
        fc = section.get("file_counts", {})
        if fc:
            lines.append("\n### Files by extension\n")
            for ext, count in sorted(fc.items()):
                lines.append(f"- `{ext}`: {count}")
        for sample in section.get("samples", []):
            lines.append(f"\n### Sample: {sample.get('file', 'unknown')}\n")
            for k, v in sample.items():
                if k != "file":
                    lines.append(f"- {k}: {v}")
        lines.append("")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info(f"Inspection report written to {out_path}")
