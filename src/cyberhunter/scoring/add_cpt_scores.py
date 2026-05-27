"""Backfill CPT-worthy scores into existing production shards.

Processes v1 scored parquet shards, adds cpt_worthy_score, cpt_worthy_label,
and cpt_worthy_reasons columns using the CPT-worthy classifier + rule-based scorer.
Uses batched sklearn predictions for throughput.
"""

import logging
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

logger = logging.getLogger("cyberhunter")


def _process_shard(args: tuple) -> dict[str, Any]:
    """Worker: process a single shard, adding CPT-worthy scores."""
    shard_path, cpt_model_path, max_chars = args

    import joblib
    from cyberhunter.classifiers.cpt_worthiness import score_cpt_worthiness_rules

    # Load model (cached per process)
    if not hasattr(_process_shard, "_model") or _process_shard._model_path != str(cpt_model_path):
        _process_shard._model = joblib.load(cpt_model_path)
        _process_shard._model_path = str(cpt_model_path)
    model = _process_shard._model

    t0 = time.time()

    # Read shard
    table = pq.read_table(str(shard_path))
    n = len(table)
    texts = table.column("text").to_pylist()
    topics = table.column("topic").to_pylist() if "topic" in table.column_names else [""] * n

    # Phase 1: Batch sklearn predict_proba
    truncated_texts = [(t or "")[:max_chars] for t in texts]
    valid_indices = [i for i, t in enumerate(truncated_texts) if t.strip()]
    valid_texts = [truncated_texts[i] for i in valid_indices]

    sklearn_scores = [0.0] * n
    if valid_texts and model is not None:
        # Batch predict in chunks of 10000
        chunk_size = 10000
        for start in range(0, len(valid_texts), chunk_size):
            chunk = valid_texts[start:start + chunk_size]
            chunk_indices = valid_indices[start:start + chunk_size]
            try:
                probas = model.predict_proba(chunk)
                for j, idx in enumerate(chunk_indices):
                    sklearn_scores[idx] = float(probas[j][1])
            except Exception as e:
                logger.warning(f"Batch predict failed: {e}, falling back to individual")
                for j, idx in enumerate(chunk_indices):
                    try:
                        sklearn_scores[idx] = float(model.predict_proba([chunk[j]])[0][1])
                    except Exception:
                        sklearn_scores[idx] = 0.0

    t_skl = time.time() - t0

    # Phase 2: Rule-based scoring + ensemble
    t1 = time.time()
    cpt_scores = []
    cpt_labels = []
    cpt_reasons = []

    for i in range(n):
        text_str = texts[i] or ""
        topic_str = topics[i] or ""
        rule_result = score_cpt_worthiness_rules(text_str, topic_str)
        sk_score = sklearn_scores[i]

        if sk_score > 0 or (not text_str.strip()):
            if not text_str.strip():
                cpt_scores.append(0.0)
                cpt_labels.append("reject")
                cpt_reasons.append(["empty_text"])
            else:
                # Ensemble
                if sk_score > 0.9 or sk_score < 0.1:
                    ensemble = 0.85 * sk_score + 0.15 * rule_result.cpt_worthy_score
                else:
                    ensemble = 0.70 * sk_score + 0.30 * rule_result.cpt_worthy_score
                ensemble = max(0.0, min(1.0, ensemble))

                if ensemble >= 0.75:
                    label = "high"
                elif ensemble >= 0.50:
                    label = "medium"
                elif ensemble >= 0.25:
                    label = "low"
                else:
                    label = "reject"

                reasons = rule_result.cpt_worthy_reasons[:8]
                reasons.append(f"sklearn={sk_score:.3f}")
                cpt_scores.append(round(ensemble, 4))
                cpt_labels.append(label)
                cpt_reasons.append(reasons)
        else:
            cpt_scores.append(rule_result.cpt_worthy_score)
            cpt_labels.append(rule_result.cpt_worthy_label)
            cpt_reasons.append(rule_result.cpt_worthy_reasons)

    t_rules = time.time() - t1

    # Add new columns
    new_table = table.append_column("cpt_worthy_score", pa.array(cpt_scores, type=pa.float32()))
    new_table = new_table.append_column("cpt_worthy_label", pa.array(cpt_labels, type=pa.string()))
    new_table = new_table.append_column("cpt_worthy_reasons", pa.array(cpt_reasons, type=pa.list_(pa.string())))

    if "pipeline_version" in new_table.column_names:
        pv_idx = new_table.column_names.index("pipeline_version")
        pv_col = pa.array(["cyberhunter_v2"] * n, type=pa.string())
        new_table = new_table.set_column(pv_idx, "pipeline_version", pv_col)

    # Write to same path
    pq.write_table(new_table, str(shard_path), compression="zstd")

    elapsed = time.time() - t0
    label_counts = {}
    for label in cpt_labels:
        label_counts[label] = label_counts.get(label, 0) + 1

    return {
        "file": shard_path.name,
        "count": n,
        "label_counts": label_counts,
        "elapsed": elapsed,
        "timing": {"sklearn": t_skl, "rules_ensemble": t_rules},
    }


def backfill_cpt_scores(
    scored_dir: Path,
    shard_prefix: str,
    cpt_model_path: Path,
    max_chars: int = 3000,
    num_workers: int = 4,
) -> dict[str, Any]:
    """Add CPT-worthy scores to existing scored parquet shards.

    Uses multiprocessing for parallel shard processing. Each worker loads the
    model once and processes shards independently.
    """
    shards = sorted(scored_dir.glob(f"{shard_prefix}_shard_*.parquet"))
    if not shards:
        return {"error": f"no shards matching {shard_prefix}_shard_*.parquet"}

    # Filter out shards that already have CPT-worthy scores
    to_process = []
    for shard_path in shards:
        try:
            pf = pq.ParquetFile(str(shard_path))
            if "cpt_worthy_score" in pf.schema.names:
                logger.info(f"Skipping {shard_path.name} — already has CPT-worthy scores")
                continue
        except Exception:
            pass
        to_process.append(shard_path)

    if not to_process:
        return {"total_scored": 0, "skipped": True, "message": "all shards already have CPT-worthy scores"}

    logger.info(f"Processing {len(to_process)} shards with {num_workers} workers")

    tasks = [(s, cpt_model_path, max_chars) for s in to_process]

    start_time = time.time()
    total_scored = 0
    label_counts: dict[str, int] = {}

    with Pool(processes=min(num_workers, len(tasks))) as pool:
        for result in pool.imap_unordered(_process_shard, tasks):
            total_scored += result["count"]
            for label, count in result.get("label_counts", {}).items():
                label_counts[label] = label_counts.get(label, 0) + count
            rate = result["count"] / result["elapsed"] if result["elapsed"] > 0 else 0
            logger.info(f"  {result['file']}: {result['count']} docs in {result['elapsed']:.1f}s ({rate:.0f} docs/s)")

    total_elapsed = time.time() - start_time

    return {
        "total_scored": total_scored,
        "label_counts": label_counts,
        "elapsed": total_elapsed,
        "docs_per_sec": total_scored / total_elapsed if total_elapsed > 0 else 0,
    }
