"""File-parallel scoring backend: workers read parquet directly and score independently."""

import logging
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any

logger = logging.getLogger("cyberhunter")


def _score_file_chunk(args: tuple) -> dict[str, Any]:
    """Worker: score a single parquet file independently.

    Each worker:
    1. Loads model once (cached per process)
    2. Reads parquet file with column projection
    3. Applies recall + lexical pre-rank + sklearn scoring + topic
    4. Optionally applies CPT-worthiness scoring
    5. Returns scored records + stats dict (main process writes shards)
    """
    (
        fpath, model_path, cfg_dict, max_docs, max_chars, model_name,
        enable_cpt_worthy, enable_profiling,
    ) = args

    import pyarrow.parquet as pq
    import joblib

    from cyberhunter.config import RecallConfig
    from cyberhunter.schemas import NormalizedDocument, estimate_tokens
    from cyberhunter.filters.recall_filter import recall_check, lexical_cyber_score
    from cyberhunter.classifiers.topic_rules import classify_topic
    from cyberhunter.filters.pii_secret_filter import detect_secrets
    from cyberhunter.utils.hashing import sha256_str, make_doc_id
    from cyberhunter.utils.domains import extract_domain

    # Load model (cached per process)
    if not hasattr(_score_file_chunk, "_model_cache") or _score_file_chunk._model_path_cache != model_path:
        _score_file_chunk._model = joblib.load(model_path)
        _score_file_chunk._model_path_cache = model_path
    model = _score_file_chunk._model

    cfg_recall = RecallConfig(**cfg_dict.get("recall", {})) if cfg_dict.get("recall") else None
    min_lexical = cfg_recall.min_lexical_score_for_classifier if cfg_recall else 3

    # Profiling timers
    t_read = 0.0
    t_text_extract = 0.0
    t_recall = 0.0
    t_lexical = 0.0
    t_score = 0.0
    t_topic = 0.0
    t_cpt = 0.0
    t_secret = 0.0
    t_quality = 0.0

    scanned = 0
    recalled_by_keyword = 0
    recalled_by_high_value = 0
    skipped_by_lexical = 0
    sent_to_classifier = 0
    scored = 0
    docs_scored_ge_050 = 0
    docs_scored_ge_070 = 0
    docs_scored_ge_085 = 0
    docs_scored_ge_093 = 0

    # Subset-level counters for profiling
    subset_counts: dict[str, dict[str, int]] = {}

    worker_start = time.perf_counter()

    # Read parquet
    t0 = time.perf_counter()
    try:
        pf = pq.ParquetFile(str(fpath))
        batch_iter = pf.iter_batches(batch_size=4096, columns=["id", "text", "metadata"])
    except Exception as e:
        logger.warning(f"Failed to open {fpath}: {e}")
        return {"error": str(e), "file": str(fpath)}
    t_read = time.perf_counter() - t0

    scored_records: list[dict] = []

    for batch in batch_iter:
        for i in range(batch.num_rows):
            if max_docs and scanned >= max_docs:
                break

            # Text extraction
            t0 = time.perf_counter()
            doc_id_val = batch.column("id")[i].as_py()
            text = batch.column("text")[i].as_py()
            meta = batch.column("metadata")[i].as_py()
            t_text_extract += time.perf_counter() - t0

            if not text or not isinstance(text, str) or len(text.strip()) < 50:
                continue

            scanned += 1
            subset = _infer_subset_from_path(fpath)

            # Phase 1: Recall (includes NormalizedDocument construction)
            t0 = time.perf_counter()
            doc = NormalizedDocument(
                doc_id=str(doc_id_val),
                text=text,
                source_path=str(fpath),
                source_dataset="nvidia/Nemotron-CC-v2",
                source_subset=subset,
                language="en",
                char_count=len(text),
                metadata=meta if isinstance(meta, dict) else {},
            )
            matched, reason = recall_check(doc, cfg_recall)
            t_recall += time.perf_counter() - t0

            if not matched:
                continue

            # Track recall type
            if "high_value" in reason:
                recalled_by_high_value += 1
            else:
                recalled_by_keyword += 1

            # Phase 2: Lexical pre-rank
            t0 = time.perf_counter()
            lex_score = lexical_cyber_score(text[:3000])
            t_lexical += time.perf_counter() - t0

            if lex_score < min_lexical:
                skipped_by_lexical += 1
                continue

            sent_to_classifier += 1

            # Phase 3: Sklearn scoring
            t0 = time.perf_counter()
            truncated = text[:max_chars]
            proba = model.predict_proba([truncated])
            cyber_score = float(proba[0][1])
            t_score += time.perf_counter() - t0

            # Score bin tracking
            if cyber_score >= 0.50:
                docs_scored_ge_050 += 1
            if cyber_score >= 0.70:
                docs_scored_ge_070 += 1
            if cyber_score >= 0.85:
                docs_scored_ge_085 += 1
            if cyber_score >= 0.93:
                docs_scored_ge_093 += 1

            # Phase 4: Topic classification
            t0 = time.perf_counter()
            text_sha = sha256_str(text)
            url = doc.url
            domain = extract_domain(url)
            topic, topic_conf = classify_topic(text, url)
            t_topic += time.perf_counter() - t0

            # Phase 4b: Secret scanning
            t0 = time.perf_counter()
            secret_flags = detect_secrets(text[:5000])
            t_secret += time.perf_counter() - t0

            # Phase 5: CPT-worthiness scoring (optional)
            cpt_score = 0.0
            cpt_label = ""
            cpt_reasons: list[str] = []
            if enable_cpt_worthy:
                t0 = time.perf_counter()
                from cyberhunter.classifiers.cpt_worthiness import score_cpt_worthiness_rules
                cpt_result = score_cpt_worthiness_rules(text, topic, cyber_score, lex_score)
                cpt_score = cpt_result.cpt_worthy_score
                cpt_label = cpt_result.cpt_worthy_label
                cpt_reasons = cpt_result.cpt_worthy_reasons
                t_cpt += time.perf_counter() - t0

            rec = {
                "doc_id": make_doc_id(url, doc.source_path, text_sha),
                "source_dataset": "nvidia/Nemotron-CC-v2",
                "source_path": doc.source_path,
                "source_subset": doc.source_subset,
                "url": url,
                "domain": domain,
                "text": text,
                "text_sha256": text_sha,
                "language": "en",
                "char_count": len(text),
                "token_count_est": estimate_tokens(len(text)),
                "recall_matched": matched,
                "recall_reason": reason,
                "lexical_score": lex_score,
                "cyber_score": cyber_score,
                "cyber_classifier_version": f"{model_name}_v1",
                "topic": topic,
                "topic_confidence": topic_conf,
                "cpt_worthy_score": cpt_score,
                "cpt_worthy_label": cpt_label,
                "cpt_worthy_reasons": cpt_reasons,
                "quality_flags": [],
                "secret_flags": secret_flags,
                "pipeline_version": "cyberhunter_v2",
            }
            scored_records.append(rec)
            scored += 1

            # Subset tracking
            if enable_profiling:
                if subset not in subset_counts:
                    subset_counts[subset] = {"scanned": 0, "recalled": 0, "sent_to_classifier": 0, "scored_ge_085": 0, "scored_ge_093": 0}
                subset_counts[subset]["scanned"] += 1
                if matched:
                    subset_counts[subset]["recalled"] += 1
                if cyber_score >= 0.85:
                    subset_counts[subset]["scored_ge_085"] += 1
                if cyber_score >= 0.93:
                    subset_counts[subset]["scored_ge_093"] += 1

        if max_docs and scanned >= max_docs:
            break

    worker_elapsed = time.perf_counter() - worker_start

    result = {
        "file": str(fpath),
        "scanned": scanned,
        "recalled_by_keyword": recalled_by_keyword,
        "recalled_by_high_value": recalled_by_high_value,
        "skipped_by_lexical": skipped_by_lexical,
        "sent_to_classifier": sent_to_classifier,
        "scored": scored,
        "scored_ge_050": docs_scored_ge_050,
        "scored_ge_070": docs_scored_ge_070,
        "scored_ge_085": docs_scored_ge_085,
        "scored_ge_093": docs_scored_ge_093,
        "scored_records": scored_records,
        "timing": {
            "read": t_read,
            "text_extract": t_text_extract,
            "recall": t_recall,
            "lexical": t_lexical,
            "score": t_score,
            "topic": t_topic,
            "cpt_worthiness": t_cpt,
            "secret_scan": t_secret,
            "quality_filter": t_quality,
            "write": 0.0,
        },
        "total_worker_time": worker_elapsed,
        "source_subset": _infer_subset_from_path(fpath),
    }

    if enable_profiling:
        result["profiling"] = {
            "file_profiles": [{
                "source_path": str(fpath),
                "source_subset": subset,
                "docs_read": scanned,
                "docs_per_sec": scanned / worker_elapsed if worker_elapsed > 0 else 0,
                "recalled_count": recalled_by_keyword + recalled_by_high_value,
                "sent_to_classifier_count": sent_to_classifier,
                "total_time": worker_elapsed,
                "file_read_time": t_read,
                "text_extract_time": t_text_extract,
                "recall_filter_time": t_recall,
                "lexical_score_time": t_lexical,
                "classifier_score_time": t_score,
                "topic_classification_time": t_topic,
                "cpt_worthiness_time": t_cpt,
                "secret_scan_time": t_secret,
            }],
            "subset_counts": subset_counts,
        }

    return result


def _infer_subset_from_path(fpath: Path) -> str:
    """Infer the Nemotron subset from the file path."""
    subset_map = {
        "High-Quality": "organic_cc",
        "Medium-High-Quality": "organic_cc",
        "Medium-Quality": "organic_cc",
        "High-Quality-Synthetic": "synthetic_rephrased",
        "Diverse-QA": "diverse_qa",
        "Translated-Diverse-QA": "diverse_qa",
    }
    for part_name, subset in subset_map.items():
        if part_name in str(fpath):
            return subset
    return "unknown"


def _stratified_file_sample(files: list[Path], n: int) -> list[Path]:
    """Sample files proportionally across Nemotron subsets and interleave them.

    Takes the same fraction from each subset directory so we don't
    only scan Diverse-QA (which sorts first alphabetically).
    Returns files interleaved across directories so workers process
    a mix of subsets from the start, producing mixed-source shards.
    """
    by_dir: dict[str, list[Path]] = {}
    for f in files:
        key = str(f.parent)
        by_dir.setdefault(key, []).append(f)

    if n >= len(files):
        return _interleave_by_dir(by_dir)

    fraction = n / len(files)
    selected_by_dir: dict[str, list[Path]] = {}
    for dir_path, dir_files in by_dir.items():
        k = max(1, round(len(dir_files) * fraction))
        selected_by_dir[dir_path] = dir_files[:k]

    total = sum(len(v) for v in selected_by_dir.values())
    if total > n:
        excess = total - n
        for d in sorted(selected_by_dir, key=lambda d: len(selected_by_dir[d]), reverse=True):
            if excess <= 0:
                break
            trim = min(excess, len(selected_by_dir[d]) - 1)
            selected_by_dir[d] = selected_by_dir[d][:-trim]
            excess -= trim

    return _interleave_by_dir(selected_by_dir)


def _interleave_by_dir(by_dir: dict[str, list[Path]]) -> list[Path]:
    """Round-robin across directories so shards get mixed subsets."""
    iters = {d: iter(fs) for d, fs in by_dir.items()}
    dir_order = list(iters.keys())
    result: list[Path] = []
    exhausted: set[str] = set()
    while len(exhausted) < len(dir_order):
        for d in dir_order:
            if d in exhausted:
                continue
            try:
                result.append(next(iters[d]))
            except StopIteration:
                exhausted.add(d)
    return result


def run_file_parallel_scoring(
    cfg: Any,
    model_path: str,
    parquet_files: list[Path],
    max_docs: int | None,
    num_workers: int,
    shard_prefix: str,
    output_dir: Path,
    max_chars: int = 3000,
    model_name: str = "cyber_relevance_mvp",
    enable_cpt_worthy: bool = False,
    enable_profiling: bool = False,
) -> dict[str, Any]:
    """Run file-parallel scoring across multiple parquet files.

    Workers return scored records; main process batches into properly-sized shards.
    Returns aggregated stats dict with timing breakdowns.

    If enable_profiling is True, returns detailed per-worker and per-file profiling data
    in the "profiling" key of the result dict.
    """
    from cyberhunter.ingest.shard_writer import write_parquet_shard

    output_dir.mkdir(parents=True, exist_ok=True)

    cfg_dict = cfg.model_dump()
    shard_size = cfg_dict.get("runtime", {}).get("shard_size_docs", 100000)

    # Divide max_docs across workers so total scanned respects the limit
    per_worker_max = None
    if max_docs and num_workers > 0:
        per_worker_max = max(1, max_docs // num_workers)

    # Limit number of files when max_docs is set
    files_to_process = parquet_files
    if max_docs and len(parquet_files) > num_workers:
        avg_docs_per_file = 3000
        estimated_files_needed = min(
            len(parquet_files),
            max(num_workers * 2, (max_docs // avg_docs_per_file) * 3)
        )
        files_to_process = _stratified_file_sample(parquet_files, estimated_files_needed)
        logger.info(f"Limiting to {len(files_to_process)} of {len(parquet_files)} files for max_docs={max_docs}")

    # Distribute files across workers
    tasks = []
    for i, fpath in enumerate(files_to_process):
        tasks.append((
            fpath, model_path, cfg_dict, per_worker_max, max_chars, model_name,
            enable_cpt_worthy, enable_profiling,
        ))

    start_time = time.time()

    aggregated = {
        "scanned": 0,
        "recalled_by_keyword": 0,
        "recalled_by_high_value": 0,
        "skipped_by_lexical": 0,
        "sent_to_classifier": 0,
        "scored": 0,
        "files_processed": 0,
        "shards_written": 0,
        "timing": {
            "read": 0.0,
            "text_extract": 0.0,
            "recall": 0.0,
            "lexical": 0.0,
            "score": 0.0,
            "topic": 0.0,
            "cpt_worthiness": 0.0,
            "secret_scan": 0.0,
            "quality_filter": 0.0,
            "write": 0.0,
        },
    }

    # Profiling data collection
    worker_profiles = []
    file_profiles = []
    subset_agg: dict[str, dict[str, int]] = {}

    # Accumulate scored records in main process, write properly-sized shards
    all_scored: list[dict] = []
    shard_idx = 0

    with Pool(processes=min(num_workers, len(tasks))) as pool:
        for result in pool.imap_unordered(_score_file_chunk, tasks):
            if "error" in result:
                logger.warning(f"Worker error on {result.get('file')}: {result['error']}")
                continue

            for key in ["scanned", "recalled_by_keyword", "recalled_by_high_value",
                        "skipped_by_lexical", "sent_to_classifier", "scored",
                        "scored_ge_050", "scored_ge_070", "scored_ge_085", "scored_ge_093"]:
                if key in result:
                    aggregated.setdefault(key, 0)
                    aggregated[key] += result[key]

            aggregated["files_processed"] += 1

            for key, val in result.get("timing", {}).items():
                aggregated["timing"][key] += val

            # Accumulate records
            records = result.get("scored_records", [])
            all_scored.extend(records)

            # Flush full shards
            while len(all_scored) >= shard_size:
                shard = all_scored[:shard_size]
                shard_path = output_dir / f"{shard_prefix}_shard_{shard_idx:04d}.parquet"
                write_parquet_shard(shard, shard_path)
                shard_idx += 1
                all_scored = all_scored[shard_size:]

            # Collect profiling data
            if enable_profiling and "profiling" in result:
                prof = result["profiling"]
                file_profiles.extend(prof.get("file_profiles", []))

                # Aggregate subset counts
                for subset, counts in prof.get("subset_counts", {}).items():
                    if subset not in subset_agg:
                        subset_agg[subset] = {"scanned": 0, "recalled": 0, "sent_to_classifier": 0, "scored_ge_085": 0, "scored_ge_093": 0}
                    for k, v in counts.items():
                        subset_agg[subset][k] = subset_agg[subset].get(k, 0) + v

                # Create a minimal worker profile from the file result
                wp = {
                    "worker_file": result["file"],
                    "docs_read": result["scanned"],
                    "docs_recalled": result.get("recalled_by_keyword", 0) + result.get("recalled_by_high_value", 0),
                    "docs_sent_to_classifier": result.get("sent_to_classifier", 0),
                    "docs_scored": result.get("scored", 0),
                    "docs_scored_ge_050": result.get("scored_ge_050", 0),
                    "docs_scored_ge_070": result.get("scored_ge_070", 0),
                    "docs_scored_ge_085": result.get("scored_ge_085", 0),
                    "docs_scored_ge_093": result.get("scored_ge_093", 0),
                    "total_worker_time": result.get("total_worker_time", 0),
                    "docs_per_sec": result["scanned"] / result.get("total_worker_time", 1) if result.get("total_worker_time", 0) > 0 else 0,
                    "timing": result.get("timing", {}),
                }
                worker_profiles.append(wp)

    # Write remaining partial shard
    t0 = time.time()
    if all_scored:
        shard_path = output_dir / f"{shard_prefix}_shard_{shard_idx:04d}.parquet"
        write_parquet_shard(all_scored, shard_path)
        shard_idx += 1
    aggregated["timing"]["write"] = time.time() - t0
    aggregated["shards_written"] = shard_idx

    elapsed = time.time() - start_time
    aggregated["elapsed"] = elapsed

    # Compute rates
    if elapsed > 0:
        aggregated["docs_per_sec_scanned"] = aggregated["scanned"] / elapsed
        aggregated["docs_per_sec_classifier"] = aggregated.get("sent_to_classifier", 0) / elapsed
        aggregated["docs_per_sec_scored"] = aggregated["scored"] / elapsed
    else:
        aggregated["docs_per_sec_scanned"] = 0
        aggregated["docs_per_sec_classifier"] = 0
        aggregated["docs_per_sec_scored"] = 0

    if aggregated["scanned"] > 0:
        aggregated["recall_rate"] = (aggregated["recalled_by_keyword"] + aggregated["recalled_by_high_value"]) / aggregated["scanned"]
    else:
        aggregated["recall_rate"] = 0.0

    if aggregated["scanned"] > 0:
        total_recalled = aggregated["recalled_by_keyword"] + aggregated["recalled_by_high_value"]
        aggregated["lexical_skip_rate"] = aggregated["skipped_by_lexical"] / max(total_recalled, 1)
    else:
        aggregated["lexical_skip_rate"] = 0.0

    # Add profiling data to result
    if enable_profiling:
        aggregated["profiling"] = {
            "worker_profiles": worker_profiles,
            "file_profiles": file_profiles,
            "source_subset_stats": subset_agg,
            "wall_clock_time": elapsed,
        }

    return aggregated
