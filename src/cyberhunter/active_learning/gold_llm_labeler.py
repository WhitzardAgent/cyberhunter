"""LLM-based gold labeling with OpenAI-compatible APIs."""

import csv
import json
import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

logger = logging.getLogger("cyberhunter")

GOLD_SYSTEM_PROMPT = """You are a cybersecurity data quality annotator. You MUST respond with ONLY a JSON object and nothing else. No markdown, no explanation, no code fences.

For each document, determine these 6 fields and output them as a JSON object:

1. label_is_cyber: "yes" or "no" or "uncertain"
   - "yes": vulnerability analysis, malware analysis, threat intelligence, incident response, detection engineering, digital forensics, secure coding, application security, cloud security, network security, security operations, security tools, CTF content.
   - "no": social security, public safety, financial security, physical safety, generic policy, privacy policy, marketing, generic software docs, navigation, SEO spam, casual mention of security.
   - "uncertain": borderline.

2. label_cpt_worthy: "yes" or "no" or "uncertain"
   - "yes": substantial technical depth for cybersecurity LLM pre-training.
   - "no": too short, generic, spam, boilerplate.
   - "uncertain": borderline quality.

3. label_topic: one of: vulnerability, malware_analysis, exploit_writeup, threat_intelligence, detection_engineering, incident_response, digital_forensics, secure_coding, security_tools, network_security, cloud_security, general_cybersecurity, not_cyber

4. label_quality: integer 1-5 (1=useless, 5=excellent technical content)

5. label_noise_type: one of: social_security, food_security, financial_security, physical_safety, generic_policy, privacy_policy, marketing, generic_software_docs, navigation, seo_spam, casual_mention, generic_security_news, boilerplate, duplicate, low_technical_depth, not_noise, unknown

6. label_reason: one-sentence explanation.

OUTPUT FORMAT - you must output EXACTLY this JSON structure with no other text:
{"label_is_cyber": "yes", "label_cpt_worthy": "yes", "label_topic": "vulnerability", "label_quality": 4, "label_noise_type": "not_noise", "label_reason": "Describes a CVE with technical details."}"""


def _extract_json(content: str) -> dict | None:
    """Extract JSON object from LLM response, handling various formats."""
    # Remove thinking blocks (model-specific tags)
    content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()

    # Remove markdown code fences
    if "```" in content:
        content = re.sub(r"```(?:json)?\s*", "", content)
        content = content.rsplit("```", 1)[0].strip()

    # Try direct parse
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        pass

    # Try to find a JSON object with regex
    match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', content, re.DOTALL)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            pass

    return None


def _label_single(
    row: dict,
    api_base: str,
    api_key: str,
    model: str,
    temperature: float = 0.0,
    max_retries: int = 3,
    retry_delay: float = 2.0,
) -> dict:
    """Label a single document via OpenAI-compatible API."""
    import httpx

    text_preview = row.get("text_preview", "")
    if not text_preview or len(text_preview.strip()) < 20:
        return row

    for attempt in range(max_retries):
        try:
            req_body: dict[str, Any] = {
                "model": model,
                "messages": [
                    {"role": "system", "content": GOLD_SYSTEM_PROMPT},
                    {"role": "user", "content": f"Classify this document:\n\n{text_preview[:2000]}"},
                ],
                "temperature": temperature,
                "max_tokens": 300,
            }
            # GLM models need these extra params
            if "glm" in model.lower():
                req_body["do_sample"] = temperature > 0
                req_body["chat_template_kwargs"] = {"enable_thinking": False}

            resp = httpx.post(
                f"{api_base.rstrip('/')}/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json=req_body,
                timeout=60.0,
            )
            resp.raise_for_status()
            content = resp.json()["choices"][0]["message"]["content"].strip()

            labels = _extract_json(content)
            if labels is None:
                raise json.JSONDecodeError("No JSON found", content, 0)

            row["label_is_cyber"] = labels.get("label_is_cyber", "")
            row["label_cpt_worthy"] = labels.get("label_cpt_worthy", "")
            row["label_topic"] = labels.get("label_topic", "")
            row["label_quality"] = str(labels.get("label_quality", ""))
            row["label_noise_type"] = labels.get("label_noise_type", "")
            row["label_reason"] = labels.get("label_reason", "")
            return row

        except json.JSONDecodeError as e:
            logger.warning(f"JSON parse error for doc {row.get('doc_id', '?')}: {e}")
            if attempt < max_retries - 1:
                time.sleep(retry_delay)
        except Exception as e:
            logger.warning(f"API error for doc {row.get('doc_id', '?')} (attempt {attempt+1}): {e}")
            if attempt < max_retries - 1:
                time.sleep(retry_delay * (attempt + 1))

    logger.error(f"Failed to label doc {row.get('doc_id', '?')} after {max_retries} attempts")
    return row


def label_gold_review_set(
    csv_path: Path,
    output_path: Path,
    api_base: str,
    api_key: str,
    model: str = "glm5.1-w4a8-4maas",
    max_concurrency: int = 10,
    max_rows: int | None = None,
    temperature: float = 0.0,
) -> dict[str, Any]:
    """Label gold review set using OpenAI-compatible API with concurrency."""
    # Read CSV
    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rows.append(row)

    if max_rows:
        rows = rows[:max_rows]

    logger.info(f"Labeling {len(rows)} documents with {model} (concurrency={max_concurrency})")

    labeled = 0
    errors = 0

    with ThreadPoolExecutor(max_workers=max_concurrency) as executor:
        futures = {
            executor.submit(
                _label_single, row, api_base, api_key, model, temperature,
            ): i
            for i, row in enumerate(rows)
        }

        for future in as_completed(futures):
            idx = futures[future]
            try:
                rows[idx] = future.result()
                if rows[idx].get("label_is_cyber", "").strip():
                    labeled += 1
                else:
                    errors += 1
            except Exception as e:
                logger.error(f"Labeling failed for row {idx}: {e}")
                errors += 1

            # Progress
            done = labeled + errors
            if done % 100 == 0:
                logger.info(f"Progress: {done}/{len(rows)} labeled={labeled}, errors={errors}")

    # Write output CSV
    fieldnames = list(rows[0].keys()) if rows else []
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return {"labeled": labeled, "errors": errors, "total": len(rows)}


def import_gold_labels(
    csv_path: Path,
    output_parquet: Path,
) -> dict[str, Any]:
    """Import labeled gold review CSV, validate, dedup, write parquet."""
    from cyberhunter.active_learning.gold_labels import GOLD_LABEL_COLUMNS, NOISE_TYPES
    from cyberhunter.ingest.shard_writer import write_parquet_shard

    ALLOWED_IS_CYBER = {"yes", "no", "uncertain", ""}
    ALLOWED_CPT_WORTHY = {"yes", "no", "uncertain", ""}
    ALLOWED_QUALITY = {"1", "2", "3", "4", "5", ""}

    rows = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        columns = reader.fieldnames or []
        for row in reader:
            rows.append(row)

    if not rows:
        return {"imported": 0, "errors": 0}

    # Validate required columns
    required = {"doc_id", "cyber_score", "text_preview"}
    label_cols = set(GOLD_LABEL_COLUMNS)
    missing = (required | label_cols) - set(columns)
    if missing:
        raise ValueError(f"Missing columns: {missing}")

    # Validate and dedup
    seen_ids: set[str] = set()
    valid_rows = []
    errors = 0

    for row in rows:
        doc_id = row.get("doc_id", "")
        if doc_id in seen_ids:
            continue
        seen_ids.add(doc_id)

        # Validate label values
        is_cyber = row.get("label_is_cyber", "").strip().lower()
        if is_cyber not in ALLOWED_IS_CYBER:
            errors += 1
            continue

        cpt_worthy = row.get("label_cpt_worthy", "").strip().lower()
        if cpt_worthy not in ALLOWED_CPT_WORTHY:
            errors += 1
            continue

        noise_type = row.get("label_noise_type", "").strip().lower()
        if noise_type and noise_type not in set(NOISE_TYPES):
            errors += 1
            continue

        quality = row.get("label_quality", "").strip()
        if quality not in ALLOWED_QUALITY:
            errors += 1
            continue

        valid_rows.append(row)

    # Write parquet
    output_parquet.parent.mkdir(parents=True, exist_ok=True)
    write_parquet_shard(valid_rows, output_parquet)

    # Stats
    labeled = sum(1 for r in valid_rows if r.get("label_is_cyber", "").strip())
    is_cyber_yes = sum(1 for r in valid_rows if r.get("label_is_cyber", "").strip().lower() == "yes")
    is_cyber_no = sum(1 for r in valid_rows if r.get("label_is_cyber", "").strip().lower() == "no")
    cpt_worthy_yes = sum(1 for r in valid_rows if r.get("label_cpt_worthy", "").strip().lower() == "yes")

    # Source subset distribution
    subset_dist: dict[str, int] = {}
    for r in valid_rows:
        if r.get("label_is_cyber", "").strip():
            s = r.get("source_subset", "unknown")
            subset_dist[s] = subset_dist.get(s, 0) + 1

    # Topic distribution
    topic_dist: dict[str, int] = {}
    for r in valid_rows:
        if r.get("label_is_cyber", "").strip():
            t = r.get("label_topic", "")
            topic_dist[t] = topic_dist.get(t, 0) + 1

    return {
        "imported": len(valid_rows),
        "labeled": labeled,
        "is_cyber_yes": is_cyber_yes,
        "is_cyber_no": is_cyber_no,
        "cpt_worthy_yes": cpt_worthy_yes,
        "errors": errors,
        "by_subset": subset_dist,
        "by_topic": topic_dist,
        "output": str(output_parquet),
    }
