"""Inspection report generation."""

import logging
from pathlib import Path
from typing import Any

from cyberhunter.ingest.inspect import _fmt_size

logger = logging.getLogger("cyberhunter")


def write_inspection_report(report: dict[str, Any], out_path: Path) -> None:
    """Write inspection report as Markdown."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Data Inspection Report\n"]
    lines.append(f"Generated: {__import__('datetime').datetime.now().isoformat()}\n")

    for key in ("cyber_seed", "nemotron"):
        section = report.get(key, {})
        label = section.get("label", key)
        lines.append(f"## {label}\n")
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
