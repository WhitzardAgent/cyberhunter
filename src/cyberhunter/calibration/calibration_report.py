"""Calibration report generation."""

import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger("cyberhunter")


def write_calibration_report(
    samples: list[dict[str, Any]],
    metrics_path: Path | None = None,
    out_path: Path | None = None,
) -> None:
    """Generate a calibration report in Markdown."""
    if not out_path:
        return

    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Calibration Report\n"]

    # Bin distribution
    bin_counts: dict[str, int] = {}
    for s in samples:
        b = s.get("bin", "unknown")
        bin_counts[b] = bin_counts.get(b, 0) + 1

    lines.append("## Score Bin Distribution\n")
    lines.append("| Bin | Count |")
    lines.append("|-----|-------|")
    for bin_name in sorted(bin_counts):
        lines.append(f"| {bin_name} | {bin_counts[bin_name]} |")

    lines.append(f"\nTotal samples: {len(samples)}")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info(f"Calibration report written to {out_path}")
