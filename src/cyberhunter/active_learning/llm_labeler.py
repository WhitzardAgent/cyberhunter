"""LLM-based labeling for active learning review set."""

import csv
import json
import logging
from pathlib import Path
from typing import Any

logger = logging.getLogger("cyberhunter")

SYSTEM_PROMPT = """You are a cybersecurity data quality annotator. For each document, determine:

1. label_is_cyber: Is this document technically useful for cybersecurity model training?
   - "yes": Contains vulnerability analysis, malware analysis, threat intelligence, incident response,
     detection engineering, digital forensics, secure coding, application security, cloud security,
     network security, identity/security operations, security tools, or CTF/training content.
   - "no": Mainly about social security, public safety, financial security, physical safety,
     generic policy, privacy policy, generic product marketing, generic software docs without
     security relevance, navigation pages, SEO spam, or news that only casually mentions security.
   - "uncertain": Not clearly yes or no.

2. label_cpt_worthy: Is this document high-quality enough for continued pre-training?
   - "yes": Substantial technical depth, accurate, informative.
   - "no": Too short, inaccurate, boilerplate, spam, or not useful.
   - "uncertain": Borderline quality.

3. label_topic: Best topic category from: vulnerability, malware_analysis, exploit_writeup,
   threat_intelligence, detection_engineering, incident_response, digital_forensics,
   secure_coding, security_tools, network_security, cloud_security, general_cybersecurity,
   not_cyber

4. label_quality: Quality rating 1-5 (1=useless, 5=excellent technical content)

5. label_false_positive_type: If not cyber, what type? Options:
   social_security, food_security, financial_security, physical_safety, generic_policy,
   privacy_policy, marketing, generic_software_docs, navigation, seo_spam,
   casual_mention, not_fp, unknown

6. label_reason: One-sentence explanation of the labeling decision.

Respond ONLY with valid JSON matching this schema:
{"label_is_cyber": "yes|no|uncertain", "label_cpt_worthy": "yes|no|uncertain", "label_topic": "...", "label_quality": 1-5, "label_false_positive_type": "...", "label_reason": "..."}


Do NOT include any text before or after the JSON object."""


def label_with_openai_compatible(
    csv_path: Path,
    output_path: Path,
    api_base: str,
    api_key: str,
    model: str = "gpt-4o-mini",
    batch_size: int = 10,
    max_rows: int | None = None,
) -> dict[str, Any]:
    """Label review set using an OpenAI-compatible API."""
    try:
        import httpx
    except ImportError:
        raise ImportError("httpx is required for LLM labeling: pip install httpx")

    # Read CSV
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    if max_rows:
        rows = rows[:max_rows]

    logger.info(f"Labeling {len(rows)} documents with {model}")

    labeled = 0
    errors = 0

    for i in range(0, len(rows), batch_size):
        batch = rows[i:i + batch_size]
        for row in batch:
            text_preview = row.get("text_preview", "")
            if not text_preview or len(text_preview.strip()) < 20:
                continue

            try:
                resp = httpx.post(
                    f"{api_base.rstrip('/')}/chat/completions",
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": model,
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": f"Classify this document:\n\n{text_preview[:2000]}"},
                        ],
                        "temperature": 0.1,
                        "max_tokens": 300,
                    },
                    timeout=30.0,
                )
                resp.raise_for_status()
                content = resp.json()["choices"][0]["message"]["content"].strip()

                # Parse JSON from response
                # Handle markdown code blocks
                if content.startswith("```"):
                    content = content.split("\n", 1)[-1].rsplit("```", 1)[0].strip()

                labels = json.loads(content)

                row["label_is_cyber"] = labels.get("label_is_cyber", "")
                row["label_cpt_worthy"] = labels.get("label_cpt_worthy", "")
                row["label_topic"] = labels.get("label_topic", "")
                row["label_quality"] = str(labels.get("label_quality", ""))
                row["label_false_positive_type"] = labels.get("label_false_positive_type", "")
                row["label_reason"] = labels.get("label_reason", "")
                labeled += 1

            except Exception as e:
                logger.warning(f"Labeling error for doc {row.get('doc_id', '?')}: {e}")
                errors += 1

    # Write output CSV
    fieldnames = list(rows[0].keys()) if rows else []
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return {"labeled": labeled, "errors": errors, "total": len(rows)}


def validate_csv_format(csv_path: Path) -> dict[str, Any]:
    """Validate that a CSV has the required columns and format."""
    required = {"doc_id", "cyber_score", "text_preview"}
    label_cols = {"label_is_cyber", "label_cpt_worthy", "label_topic",
                  "label_quality", "label_false_positive_type", "label_reason"}

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        columns = set(reader.fieldnames or [])
        rows = list(reader)

    missing_required = required - columns
    missing_labels = label_cols - columns
    has_labels = len(missing_labels) == 0

    labeled_count = 0
    if has_labels:
        for row in rows:
            if row.get("label_is_cyber", "").strip():
                labeled_count += 1

    return {
        "total_rows": len(rows),
        "has_required_columns": len(missing_required) == 0,
        "missing_required": list(missing_required),
        "has_label_columns": has_labels,
        "missing_labels": list(missing_labels),
        "labeled_count": labeled_count,
    }
