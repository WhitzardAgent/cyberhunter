"""Classifier report generation."""

import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger("cyberhunter")


def write_classifier_report(
    metrics: dict[str, Any],
    out_path: Path,
    model_dir: Path | None = None,
) -> None:
    """Write classifier training report as Markdown."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# Relevance Classifier MVP Report\n"]
    lines.append(f"Generated: {__import__('datetime').datetime.now().isoformat()}\n")

    lines.append("## Metrics\n")
    lines.append(f"- Precision: {metrics.get('precision', 'N/A'):.4f}" if isinstance(metrics.get('precision'), (int, float)) else "- Precision: N/A")
    lines.append(f"- Recall: {metrics.get('recall', 'N/A'):.4f}" if isinstance(metrics.get('recall'), (int, float)) else "- Recall: N/A")
    lines.append(f"- F1: {metrics.get('f1', 'N/A'):.4f}" if isinstance(metrics.get('f1'), (int, float)) else "- F1: N/A")
    lines.append(f"- ROC-AUC: {metrics.get('roc_auc', 'N/A'):.4f}" if isinstance(metrics.get('roc_auc'), (int, float)) else "- ROC-AUC: N/A")
    lines.append(f"- PR-AUC: {metrics.get('pr_auc', 'N/A'):.4f}" if isinstance(metrics.get('pr_auc'), (int, float)) else "- PR-AUC: N/A")
    lines.append(f"- Training time: {metrics.get('training_time_seconds', 'N/A'):.1f}s" if isinstance(metrics.get('training_time_seconds'), (int, float)) else "- Training time: N/A")
    lines.append(f"- Train size: {metrics.get('train_size', 'N/A')}")
    lines.append(f"- Val size: {metrics.get('val_size', 'N/A')}")

    # Score distribution
    pos_hist = metrics.get("score_histogram_positive")
    neg_hist = metrics.get("score_histogram_negative")
    if pos_hist and neg_hist:
        lines.append("\n## Score Distribution (Validation)\n")
        lines.append("| Score Range | Positive | Negative |")
        lines.append("|-------------|----------|----------|")
        for i in range(len(pos_hist)):
            lo = f"{i * 0.1:.1f}"
            hi = f"{(i + 1) * 0.1:.1f}"
            lines.append(f"| [{lo}, {hi}) | {pos_hist[i]} | {neg_hist[i]} |")

    # Confusion matrix
    cm = metrics.get("confusion_matrix")
    if cm:
        lines.append("\n## Confusion Matrix\n")
        lines.append("```")
        lines.append(f"              Predicted Non-Cyber  Predicted Cyber")
        lines.append(f"Actual Non-Cyber  {cm[0][0]:>10}  {cm[0][1]:>15}")
        lines.append(f"Actual Cyber      {cm[1][0]:>10}  {cm[1][1]:>15}")
        lines.append("```")

    # Top features
    top_pos = metrics.get("top_positive_features", [])
    if top_pos:
        lines.append("\n## Top Positive Features (Cyber Indicators)\n")
        for feat, weight in top_pos[:15]:
            lines.append(f"- `{feat}`: {weight:.4f}")

    top_neg = metrics.get("top_negative_features", [])
    if top_neg:
        lines.append("\n## Top Negative Features (Non-Cyber Indicators)\n")
        for feat, weight in top_neg[:15]:
            lines.append(f"- `{feat}`: {weight:.4f}")

    # Error examples
    fp = metrics.get("false_positive_examples", [])
    if fp:
        lines.append("\n## False Positive Examples\n")
        for i, ex in enumerate(fp[:3]):
            lines.append(f"{i+1}. {ex[:150]}...")

    fn = metrics.get("false_negative_examples", [])
    if fn:
        lines.append("\n## False Negative Examples\n")
        for i, ex in enumerate(fn[:3]):
            lines.append(f"{i+1}. {ex[:150]}...")

    if model_dir:
        lines.append(f"\n## Model Location\n")
        lines.append(f"- `{model_dir}`")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    logger.info(f"Classifier report written to {out_path}")
