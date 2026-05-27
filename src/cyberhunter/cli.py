"""CLI for cyberhunter: industrial cybersecurity data hunting pipeline."""

import json
import logging
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console

from cyberhunter.config import RootConfig, load_root_config
from cyberhunter.utils.logging import setup_logging

app = typer.Typer(help="cyberhunter - Industrial cybersecurity data hunting pipeline")
console = Console()


def _load_cfg(config: Path) -> RootConfig:
    cfg = load_root_config(config)
    setup_logging(level=cfg.runtime.log_level)
    return cfg


def _output_root(cfg: RootConfig) -> Path:
    return Path(cfg.paths.output_root)


@app.command()
def inspect_data(config: Path = typer.Option("configs/pipeline_mvp.yaml", "--config")):
    """Inspect local cyber and Nemotron data roots."""
    cfg = _load_cfg(config)
    from cyberhunter.ingest.inspect import inspect_data as _inspect
    from cyberhunter.reports.inspection_report import write_inspection_report

    console.print("[bold]Inspecting data sources...[/bold]")
    report = _inspect(cfg)
    out_path = _output_root(cfg) / "reports" / "inspection.md"
    write_inspection_report(report, out_path)
    console.print(f"[green]Inspection report:[/green] {out_path}")


@app.command()
def build_seed(
    config: Path = typer.Option("configs/pipeline_mvp.yaml", "--config"),
    max_docs: Optional[int] = typer.Option(None, "--max-docs"),
    source_tiers: Optional[str] = typer.Option("high", "--source-tiers"),
):
    """Build positive cyber seed from local cybersecurity corpus."""
    cfg = _load_cfg(config)
    from cyberhunter.ingest.cyber_seed_loader import load_cyber_seed
    from cyberhunter.ingest.shard_writer import write_parquet_shard
    from cyberhunter.schemas import estimate_tokens

    max_d = max_docs or 50000
    tiers = [t.strip() for t in source_tiers.split(",")]
    console.print(f"[bold]Building positive seed (max {max_d}, tiers: {tiers})...[/bold]")

    q = cfg.quality
    docs = list(load_cyber_seed(
        cfg.paths.cyber_cpt_data_root,
        max_docs=max_d,
        source_tiers=tiers,
        min_chars=q.min_chars,
        min_alpha=q.min_alpha_ratio,
        max_repeated_lines=q.max_repeated_line_ratio,
    ))
    if not docs:
        console.print("[red]No seed documents found![/red]")
        raise typer.Exit(1)

    # Balance categories
    cat_counts = Counter(d.category for d in docs)
    console.print(f"Loaded {len(docs)} docs across {len(cat_counts)} categories")

    # Balance: sample up to target per category
    from collections import defaultdict
    by_cat: dict[str, list] = defaultdict(list)
    for d in docs:
        by_cat[d.category].append(d)

    max_per_cat = max_d // max(len(by_cat), 1)
    balanced = []
    for cat, cat_docs in by_cat.items():
        balanced.extend(cat_docs[:max_per_cat])

    records = [d.model_dump() for d in balanced]
    out_path = _output_root(cfg) / "data" / "seeds" / "positive_seed.parquet"
    write_parquet_shard(records, out_path)

    console.print(f"[green]Positive seed:[/green] {len(balanced)} docs -> {out_path}")
    for cat, count in sorted(cat_counts.items(), key=lambda x: -x[1])[:10]:
        console.print(f"  {cat}: {count}")


@app.command()
def sample_negatives(
    config: Path = typer.Option("configs/pipeline_mvp.yaml", "--config"),
    n_random: int = typer.Option(200_000, "--n-random"),
    n_hard: int = typer.Option(100_000, "--n-hard"),
    num_workers: int = typer.Option(32, "--num-workers"),
):
    """Sample random and hard negatives from local Nemotron."""
    cfg = _load_cfg(config)
    import polars as pl
    from cyberhunter.ingest.shard_writer import write_parquet_shard
    from cyberhunter.utils.hashing import sha256_str
    from cyberhunter.utils.files import discover_files

    console.print(f"[bold]Sampling negatives: {n_random} random, {n_hard} hard...[/bold]")

    all_parquet = sorted(discover_files(cfg.paths.nemotron_v1_root, extensions={".parquet"}))
    console.print(f"Found {len(all_parquet)} Nemotron parquet files")

    import random as rng
    rng.seed(cfg.runtime.seed)
    rng.shuffle(all_parquet)

    # Build pattern expressions for polars
    HARD_NEG_PHRASES = [
        "social security", "food security", "financial security", "job security",
        "national security", "physical safety", "public safety", "ai safety",
        "safety policy", "security deposit", "security guard", "homeland security",
        "kubernetes", "docker container", "devops pipeline",
    ]
    CYBER_INDICATORS = [
        "cve-", "cwe-", "malware", "exploit", "vulnerability",
        "ransomware", "siem", "edr", "yara", "sigma rule",
        "incident response", "threat actor", "phishing attack",
        "shellcode", "reverse engineering", "backdoor",
    ]

    # Read files in batches using polars scan_parquet + slice
    random_negs: list[dict] = []
    hard_negs: list[dict] = []
    total_scanned = 0
    seen_sha: set[str] = set()
    files_per_round = 10  # Process a few files at a time

    for file_idx in range(0, len(all_parquet), files_per_round):
        if len(random_negs) >= n_random and len(hard_negs) >= n_hard:
            break

        batch_files = all_parquet[file_idx:file_idx + files_per_round]
        for fpath in batch_files:
            if len(random_negs) >= n_random and len(hard_negs) >= n_hard:
                break

            try:
                # Only read first 5000 rows for speed — each file has ~1M rows
                df = pl.read_parquet(str(fpath), n_rows=5000, columns=["text"])

                for row in df.iter_rows(named=True):
                    text = row.get("text", "")
                    if not text or not isinstance(text, str) or len(text) < 100:
                        continue

                    total_scanned += 1
                    text_trunc = text[:6000]
                    text_sha = sha256_str(text_trunc)
                    if text_sha in seen_sha:
                        continue

                    # Quick English check
                    ascii_ratio = sum(1 for c in text_trunc[:500] if ord(c) < 128) / max(len(text_trunc[:500]), 1)
                    if ascii_ratio < 0.7:
                        continue

                    lower = text_trunc.lower()

                    is_hard = False
                    hard_reason = ""
                    for phrase in HARD_NEG_PHRASES:
                        if phrase in lower:
                            if not any(ci in lower for ci in CYBER_INDICATORS):
                                is_hard = True
                                hard_reason = phrase
                                break

                    if is_hard and len(hard_negs) < n_hard:
                        seen_sha.add(text_sha)
                        hard_negs.append({
                            "doc_id": sha256_str(f"hard|{text_sha}"),
                            "text": text_trunc,
                            "text_sha256": text_sha,
                            "source_path": str(fpath),
                            "url": None,
                            "domain": None,
                            "category": "hard_negative",
                            "negative_type": "keyword_hard_negative",
                            "reason": hard_reason,
                            "char_count": len(text_trunc),
                        })
                    elif not is_hard and len(random_negs) < n_random:
                        if not any(kw in lower for kw in CYBER_INDICATORS):
                            seen_sha.add(text_sha)
                            random_negs.append({
                                "doc_id": sha256_str(f"random|{text_sha}"),
                                "text": text_trunc,
                                "text_sha256": text_sha,
                                "source_path": str(fpath),
                                "url": None,
                                "domain": None,
                                "category": "random_negative",
                                "negative_type": "random_web_negative",
                                "reason": "random_sample",
                                "char_count": len(text_trunc),
                            })

            except Exception as e:
                console.print(f"[yellow]Warning: Failed to read {fpath}: {e}[/yellow]")
                continue

    all_negs = random_negs + hard_negs
    out_path = _output_root(cfg) / "data" / "seeds" / "negative_seed.parquet"
    write_parquet_shard(all_negs, out_path)

    console.print(f"[green]Negative seed:[/green] {len(all_negs)} docs ({len(random_negs)} random, {len(hard_negs)} hard) -> {out_path}")
    console.print(f"Scanned {total_scanned} Nemotron doc candidates")


@app.command()
def sample_negatives_fast(
    config: Path = typer.Option("configs/pipeline_mvp.yaml", "--config"),
    n_random: int = typer.Option(200_000, "--n-random"),
    n_hard: int = typer.Option(100_000, "--n-hard"),
    num_workers: int = typer.Option(32, "--num-workers"),
    rows_per_file: int = typer.Option(2000, "--rows-per-file"),
):
    """Sample negatives from Nemotron using lazy polars scan (3x faster)."""
    cfg = _load_cfg(config)
    import polars as pl
    from cyberhunter.ingest.shard_writer import write_parquet_shard
    from cyberhunter.utils.hashing import sha256_str
    from cyberhunter.utils.files import discover_files

    console.print(f"[bold]Fast sampling negatives: {n_random} random, {n_hard} hard...[/bold]")

    all_parquet = sorted(discover_files(cfg.paths.nemotron_v1_root, extensions={".parquet"}))
    console.print(f"Found {len(all_parquet)} Nemotron parquet files")

    import random as rng
    rng.seed(cfg.runtime.seed)
    rng.shuffle(all_parquet)

    HARD_NEG_PHRASES = [
        "social security", "food security", "financial security", "job security",
        "national security", "physical safety", "public safety", "ai safety",
        "safety policy", "security deposit", "security guard", "homeland security",
        "kubernetes", "docker container", "devops pipeline",
    ]
    CYBER_INDICATORS = [
        "cve-", "cwe-", "malware", "exploit", "vulnerability",
        "ransomware", "siem", "edr", "yara", "sigma rule",
        "incident response", "threat actor", "phishing attack",
        "shellcode", "reverse engineering", "backdoor",
    ]

    random_negs: list[dict] = []
    hard_negs: list[dict] = []
    seen_sha: set[str] = set()
    start_time = time.time()
    files_scanned = 0

    for fpath in all_parquet:
        if len(random_negs) >= n_random and len(hard_negs) >= n_hard:
            break

        try:
            # Use polars lazy scan with slice for true row-level sampling
            df = pl.scan_parquet(str(fpath)).slice(0, rows_per_file).collect()
            if df.is_empty():
                continue
            files_scanned += 1

            for row in df.iter_rows(named=True):
                text = row.get("text", "")
                if not text or not isinstance(text, str) or len(text) < 100:
                    continue

                text_trunc = text[:6000]
                text_sha = sha256_str(text_trunc)
                if text_sha in seen_sha:
                    continue

                ascii_ratio = sum(1 for c in text_trunc[:500] if ord(c) < 128) / max(len(text_trunc[:500]), 1)
                if ascii_ratio < 0.7:
                    continue

                lower = text_trunc.lower()

                is_hard = False
                hard_reason = ""
                for phrase in HARD_NEG_PHRASES:
                    if phrase in lower:
                        if not any(ci in lower for ci in CYBER_INDICATORS):
                            is_hard = True
                            hard_reason = phrase
                            break

                if is_hard and len(hard_negs) < n_hard:
                    seen_sha.add(text_sha)
                    hard_negs.append({
                        "doc_id": sha256_str(f"hard|{text_sha}"),
                        "text": text_trunc,
                        "text_sha256": text_sha,
                        "source_path": str(fpath),
                        "url": None,
                        "domain": None,
                        "category": "hard_negative",
                        "negative_type": "keyword_hard_negative",
                        "reason": hard_reason,
                        "char_count": len(text_trunc),
                    })
                elif not is_hard and len(random_negs) < n_random:
                    if not any(kw in lower for kw in CYBER_INDICATORS):
                        seen_sha.add(text_sha)
                        random_negs.append({
                            "doc_id": sha256_str(f"random|{text_sha}"),
                            "text": text_trunc,
                            "text_sha256": text_sha,
                            "source_path": str(fpath),
                            "url": None,
                            "domain": None,
                            "category": "random_negative",
                            "negative_type": "random_web_negative",
                            "reason": "random_sample",
                            "char_count": len(text_trunc),
                        })

        except Exception as e:
            console.print(f"[yellow]Warning: Failed to read {fpath}: {e}[/yellow]")
            continue

        # Progress
        if files_scanned % 100 == 0:
            elapsed = time.time() - start_time
            console.print(f"  Files: {files_scanned}, Random: {len(random_negs)}, Hard: {len(hard_negs)}, Elapsed: {elapsed:.0f}s")

    all_negs = random_negs + hard_negs
    out_path = _output_root(cfg) / "data" / "seeds" / "negative_seed.parquet"
    write_parquet_shard(all_negs, out_path)

    elapsed = time.time() - start_time
    console.print(f"[green]Negative seed (fast):[/green] {len(all_negs)} docs ({len(random_negs)} random, {len(hard_negs)} hard) -> {out_path}")
    console.print(f"  Scanned {files_scanned} files in {elapsed:.0f}s ({files_scanned / max(elapsed, 1):.1f} files/s)")


@app.command()
def train_relevance_mvp(config: Path = typer.Option("configs/pipeline_mvp.yaml", "--config")):
    """Train MVP cyber relevance classifier."""
    cfg = _load_cfg(config)
    from cyberhunter.classifiers.train_relevance_mvp import train_mvp_classifier
    from cyberhunter.reports.classifier_report import write_classifier_report

    console.print("[bold]Training MVP relevance classifier...[/bold]")

    # Load seed data
    import pyarrow.parquet as pq

    pos_path = _output_root(cfg) / "data" / "seeds" / "positive_seed.parquet"
    neg_path = _output_root(cfg) / "data" / "seeds" / "negative_seed.parquet"

    if not pos_path.exists():
        console.print(f"[red]Positive seed not found: {pos_path}[/red]")
        raise typer.Exit(1)
    if not neg_path.exists():
        console.print(f"[red]Negative seed not found: {neg_path}[/red]")
        raise typer.Exit(1)

    pos_table = pq.read_table(str(pos_path))
    neg_table = pq.read_table(str(neg_path))

    texts = []
    labels = []

    for i in range(len(pos_table)):
        text = pos_table.column("text")[i].as_py()
        if text:
            texts.append(text)
            labels.append(1)

    for i in range(len(neg_table)):
        text = neg_table.column("text")[i].as_py()
        if text:
            texts.append(text)
            labels.append(0)

    console.print(f"Training data: {sum(labels)} positive, {len(labels) - sum(labels)} negative")

    model_dir = _output_root(cfg) / "models" / "cyber_relevance_mvp"
    metrics = train_mvp_classifier(
        texts, labels,
        cfg=None,  # Use default MvpClassifierConfig
        output_dir=model_dir,
    )

    # Write classifier report
    report_path = _output_root(cfg) / "reports" / "relevance_classifier_mvp.md"
    write_classifier_report(metrics, report_path, model_dir=model_dir)

    console.print(f"[green]Model saved:[/green] {model_dir}")
    console.print(f"[green]Report:[/green] {report_path}")
    console.print(f"  Precision: {metrics['precision']:.3f}, Recall: {metrics['recall']:.3f}, F1: {metrics['f1']:.3f}")


@app.command()
def score_nemotron(
    config: Path = typer.Option("configs/pipeline_mvp.yaml", "--config"),
    max_docs: Optional[int] = typer.Option(None, "--max-docs"),
    batch_size: int = typer.Option(4096, "--batch-size"),
    num_workers: int = typer.Option(40, "--num-workers"),
    out_shard_prefix: str = typer.Option("mvp", "--out-shard-prefix"),
    score_all: bool = typer.Option(False, "--score-all"),
    scoring_backend: Optional[str] = typer.Option(None, "--scoring-backend"),
    model_version: str = typer.Option("mvp", "--model-version", help="Model version: 'mvp' or 'v2'"),
    enable_cpt_worthy_filter: bool = typer.Option(False, "--enable-cpt-worthy-filter"),
    profile: bool = typer.Option(False, "--profile"),
    profile_output: Optional[Path] = typer.Option(None, "--profile-output"),
    profile_top_k_files: int = typer.Option(20, "--profile-top-k-files"),
    profile_run_label: Optional[str] = typer.Option(None, "--profile-run-label"),
):
    """Score Nemotron docs with the trained classifier."""
    cfg = _load_cfg(config)
    backend = scoring_backend or cfg.runtime.scoring_backend
    max_chars = cfg.runtime.max_chars_per_doc

    model_name = "cyber_relevance_mvp" if model_version == "mvp" else f"cyber_relevance_{model_version}"

    # File-parallel backend
    if backend == "file_parallel_sklearn":
        _score_file_parallel(
            cfg, max_docs, num_workers, out_shard_prefix, max_chars,
            model_name=model_name, enable_cpt_worthy=enable_cpt_worthy_filter,
            profile=profile, profile_output=profile_output,
            profile_top_k_files=profile_top_k_files,
            profile_run_label=profile_run_label,
        )
        return

    # Default backend (streaming with optional multiprocessing)
    from cyberhunter.ingest.nemotron_reader import stream_nemotron_docs
    from cyberhunter.classifiers.predict_relevance import load_model, predict_scores, predict_scores_mp
    from cyberhunter.classifiers.topic_rules import classify_topic
    from cyberhunter.filters.recall_filter import recall_check, lexical_cyber_score
    from cyberhunter.filters.pii_secret_filter import detect_secrets
    from cyberhunter.ingest.shard_writer import write_parquet_shard
    from cyberhunter.utils.hashing import sha256_str, make_doc_id
    from cyberhunter.utils.domains import extract_domain
    from cyberhunter.utils.text import normalize_whitespace, estimate_token_count
    from cyberhunter.schemas import estimate_tokens

    console.print(f"[bold]Scoring Nemotron documents (model={model_name})...[/bold]")

    model_dir = _output_root(cfg) / "models" / model_name
    if not model_dir.exists():
        console.print(f"[red]Model not found: {model_dir}[/red]")
        raise typer.Exit(1)

    model = load_model(model_dir)
    model_path = str(model_dir / "model.joblib")
    model._cyberhunter_model_path = model_path

    use_mp = num_workers > 1
    if use_mp:
        console.print(f"  Multiprocessing scoring enabled: {num_workers} workers")

    effective_max = max_docs or cfg.pipeline.max_docs
    scored_dir = _output_root(cfg) / "data" / "scored"
    scored_dir.mkdir(parents=True, exist_ok=True)

    # Profiling counters
    total_scanned = 0
    total_recalled = 0
    total_recalled_by_keyword = 0
    total_recalled_by_hvp = 0
    total_skipped_lexical = 0
    total_sent_classifier = 0
    total_scored = 0
    t_recall = 0.0
    t_lexical = 0.0
    t_score = 0.0
    t_topic = 0.0

    shard_idx = 0
    scored_batch: list[dict] = []
    start_time = time.time()

    for batch in stream_nemotron_docs(
        cfg.paths.nemotron_v1_root,
        batch_size=batch_size,
        max_docs=effective_max,
    ):
        # Phase 1: Recall filter
        candidates = []
        for doc in batch:
            total_scanned += 1
            t0 = time.time()
            matched, reason = recall_check(doc, cfg.recall)
            t_recall += time.time() - t0

            if matched or score_all:
                if "high_value" in reason:
                    total_recalled_by_hvp += 1
                else:
                    total_recalled_by_keyword += 1
                total_recalled += 1

                # Phase 1.5: Lexical pre-rank
                t0 = time.time()
                lex_score = lexical_cyber_score(doc.text[:3000])
                t_lexical += time.time() - t0
                min_lex = cfg.recall.min_lexical_score_for_classifier

                if lex_score < min_lex:
                    total_skipped_lexical += 1
                    continue

                total_sent_classifier += 1
                candidates.append((doc, matched, reason, lex_score))

        if not candidates:
            continue

        # Phase 2: Score candidates
        texts = [c[0].text[:max_chars] for c in candidates]
        t0 = time.time()
        if use_mp:
            scores = predict_scores_mp(model_path, texts, max_chars=max_chars, batch_size=512, num_workers=num_workers)
        else:
            scores = predict_scores(model, texts, batch_size=batch_size)
        t_score += time.time() - t0

        # Phase 3: Enrich with topic, secrets, metadata
        for (doc, matched, reason, lex_score), score in zip(candidates, scores):
            t0 = time.time()
            text = doc.text
            text_sha = sha256_str(text)
            url = doc.url
            domain = extract_domain(url)
            topic, topic_conf = classify_topic(text, url)
            secret_flags = detect_secrets(text[:5000])
            t_topic += time.time() - t0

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
                "token_count_est": estimate_token_count(len(text)),
                "recall_matched": matched,
                "recall_reason": reason,
                "lexical_score": lex_score,
                "cyber_score": float(score),
                "cyber_classifier_version": f"{model_name}_v1",
                "topic": topic,
                "topic_confidence": topic_conf,
                "quality_flags": [],
                "secret_flags": secret_flags,
                "pipeline_version": "cyberhunter_v1",
            }
            scored_batch.append(rec)
            total_scored += 1

        # Write shard when full
        shard_size = cfg.runtime.shard_size_docs
        while len(scored_batch) >= shard_size:
            shard = scored_batch[:shard_size]
            shard_path = scored_dir / f"{out_shard_prefix}_shard_{shard_idx:04d}.parquet"
            write_parquet_shard(shard, shard_path)
            shard_idx += 1
            scored_batch = scored_batch[shard_size:]

        if effective_max and total_scanned >= effective_max:
            break

        # Progress
        elapsed = time.time() - start_time
        if elapsed > 0 and total_scanned % 50000 < batch_size:
            rate = total_scanned / elapsed
            console.print(f"  Scanned: {total_scanned:,}, Recalled: {total_recalled:,}, Sent to clf: {total_sent_classifier:,}, Scored: {total_scored:,}, Rate: {rate:.0f} docs/s")

    # Write remaining
    if scored_batch:
        shard_path = scored_dir / f"{out_shard_prefix}_shard_{shard_idx:04d}.parquet"
        write_parquet_shard(scored_batch, shard_path)

    elapsed = time.time() - start_time
    console.print(f"[green]Scoring complete:[/green] {total_scored:,} docs scored from {total_scanned:,} scanned")
    console.print(f"  Throughput: {total_scanned / max(elapsed, 1):.0f} docs/s scan, {total_scored / max(elapsed, 1):.0f} docs/s score")
    console.print(f"  Recall: keyword={total_recalled_by_keyword:,}, high_value={total_recalled_by_hvp:,}, skipped_lexical={total_skipped_lexical:,}")
    console.print(f"  Timing: recall={t_recall:.1f}s, lexical={t_lexical:.1f}s, score={t_score:.1f}s, topic={t_topic:.1f}s")


def _score_file_parallel(
    cfg, max_docs, num_workers, shard_prefix, max_chars, *, model_name="cyber_relevance_mvp",
    enable_cpt_worthy=False, profile=False, profile_output=None,
    profile_top_k_files=20, profile_run_label=None,
):
    """Run file-parallel scoring backend."""
    from cyberhunter.scoring.file_parallel import run_file_parallel_scoring
    from cyberhunter.utils.files import discover_files

    cpt_str = " + CPT-worthy filter" if enable_cpt_worthy else ""
    console.print(f"[bold]Scoring Nemotron documents (file_parallel_sklearn, model={model_name}{cpt_str})...[/bold]")

    model_dir = _output_root(cfg) / "models" / model_name
    model_path = str(model_dir / "model.joblib")
    if not model_dir.exists():
        console.print(f"[red]Model not found: {model_dir}[/red]")
        raise typer.Exit(1)

    parquet_files = sorted(discover_files(cfg.paths.nemotron_v1_root, extensions={".parquet"}))
    effective_max = max_docs or cfg.pipeline.max_docs
    scored_dir = _output_root(cfg) / "data" / "scored"

    console.print(f"  Files: {len(parquet_files)}, Workers: {num_workers}, Max docs: {effective_max}")
    if profile:
        console.print(f"  Profiling: enabled (top_k_files={profile_top_k_files})")

    stats = run_file_parallel_scoring(
        cfg=cfg,
        model_path=model_path,
        parquet_files=parquet_files,
        max_docs=effective_max,
        num_workers=num_workers,
        shard_prefix=shard_prefix,
        output_dir=scored_dir,
        max_chars=max_chars,
        model_name=model_name,
        enable_cpt_worthy=enable_cpt_worthy,
        enable_profiling=profile,
    )

    console.print(f"[green]Scoring complete:[/green]")
    console.print(f"  Scanned: {stats['scanned']:,}")
    console.print(f"  Recalled: keyword={stats['recalled_by_keyword']:,}, high_value={stats['recalled_by_high_value']:,}")
    console.print(f"  Skipped by lexical: {stats['skipped_by_lexical']:,}")
    console.print(f"  Sent to classifier: {stats['sent_to_classifier']:,}")
    console.print(f"  Scored: {stats['scored']:,}")
    console.print(f"  Recall rate: {stats.get('recall_rate', 0):.1%}")
    console.print(f"  Lexical skip rate: {stats.get('lexical_skip_rate', 0):.1%}")
    console.print(f"  Elapsed: {stats.get('elapsed', 0):.1f}s")
    console.print(f"  Scan rate: {stats.get('docs_per_sec_scanned', 0):.0f} docs/s")
    console.print(f"  Classifier rate: {stats.get('docs_per_sec_classifier', 0):.0f} docs/s")
    console.print(f"  Scored rate: {stats.get('docs_per_sec_scored', 0):.0f} docs/s")

    # Phase timing
    t = stats.get("timing", {})
    console.print(f"  Phase timing: read={t.get('read',0):.1f}s, recall={t.get('recall',0):.1f}s, lexical={t.get('lexical',0):.1f}s, score={t.get('score',0):.1f}s, topic={t.get('topic',0):.1f}s, write={t.get('write',0):.1f}s")

    # Write profile report if profiling enabled
    if profile and "profiling" in stats:
        from cyberhunter.profiling.worker_profile import WorkerProfile, PipelineProfile
        from cyberhunter.profiling.report import write_profile_json, write_profile_markdown

        prof_data = stats["profiling"]
        run_label = profile_run_label or shard_prefix

        # Build PipelineProfile from profiling data
        pipe_profile = PipelineProfile(
            run_name=run_label,
            model_version=model_name,
            total_wall_clock_time=stats.get("elapsed", 0),
            total_docs_scanned=stats["scanned"],
            total_docs_recalled=stats["recalled_by_keyword"] + stats["recalled_by_high_value"],
            total_docs_sent_to_classifier=stats.get("sent_to_classifier", 0),
            total_docs_scored=stats["scored"],
        )

        # Build WorkerProfile from each file's result
        for wp_data in prof_data.get("worker_profiles", []):
            timing = wp_data.get("timing", {})
            wp = WorkerProfile(
                assigned_files=[wp_data.get("worker_file", "")],
                docs_read=wp_data.get("docs_read", 0),
                docs_recalled=wp_data.get("docs_recalled", 0),
                docs_sent_to_classifier=wp_data.get("docs_sent_to_classifier", 0),
                docs_scored=wp_data.get("docs_scored", 0),
                docs_scored_ge_050=wp_data.get("docs_scored_ge_050", 0),
                docs_scored_ge_070=wp_data.get("docs_scored_ge_070", 0),
                docs_scored_ge_085=wp_data.get("docs_scored_ge_085", 0),
                docs_scored_ge_093=wp_data.get("docs_scored_ge_093", 0),
                file_read_time=timing.get("read", 0),
                text_extract_time=timing.get("text_extract", 0),
                recall_filter_time=timing.get("recall", 0),
                lexical_score_time=timing.get("lexical", 0),
                classifier_score_time=timing.get("score", 0),
                topic_classification_time=timing.get("topic", 0),
                cpt_worthiness_time=timing.get("cpt_worthiness", 0),
                secret_scan_time=timing.get("secret_scan", 0),
                total_worker_time=wp_data.get("total_worker_time", 0),
                file_profiles=prof_data.get("file_profiles", []),
            )
            pipe_profile.worker_profiles.append(wp)

        # Source subset stats
        pipe_profile.source_subset_stats = prof_data.get("source_subset_stats", {})

        # Write profile reports
        reports_dir = _output_root(cfg) / "reports" / "profiles"
        reports_dir.mkdir(parents=True, exist_ok=True)

        json_path = profile_output or reports_dir / f"profile_{run_label}.json"
        md_path = json_path.with_suffix(".md")

        write_profile_json(pipe_profile, json_path)
        write_profile_markdown(pipe_profile, md_path, top_k_files=profile_top_k_files)

        console.print(f"[green]Profile reports:[/green]")
        console.print(f"  JSON: {json_path}")
        console.print(f"  Markdown: {md_path}")


@app.command()
def sample_bins(
    config: Path = typer.Option("configs/pipeline_mvp.yaml", "--config"),
    per_bin: int = typer.Option(300, "--per-bin"),
):
    """Sample score bins for calibration review."""
    cfg = _load_cfg(config)
    from cyberhunter.calibration.bin_sampler import sample_bins, write_calibration_csv
    from cyberhunter.calibration.calibration_report import write_calibration_report
    import pyarrow.parquet as pq

    console.print("[bold]Sampling calibration bins...[/bold]")

    # Load all scored data
    scored_dir = _output_root(cfg) / "data" / "scored"
    all_records = []
    for fpath in sorted(scored_dir.glob("*.parquet")):
        t = pq.read_table(str(fpath))
        for i in range(len(t)):
            rec = {col: t.column(col)[i].as_py() for col in t.column_names}
            all_records.append(rec)

    if not all_records:
        console.print("[red]No scored data found![/red]")
        raise typer.Exit(1)

    samples = sample_bins(all_records, cfg=cfg.calibration, seed=cfg.runtime.seed)

    # Write parquet
    out_parquet = _output_root(cfg) / "data" / "calibration" / "bin_samples.parquet"
    from cyberhunter.ingest.shard_writer import write_parquet_shard
    write_parquet_shard(samples, out_parquet)

    # Write CSV
    out_csv = _output_root(cfg) / "data" / "calibration" / "bin_samples_review.csv"
    write_calibration_csv(samples, out_csv)

    # Write report
    out_report = _output_root(cfg) / "reports" / "calibration_report.md"
    write_calibration_report(samples, out_path=out_report)

    console.print(f"[green]Calibration:[/green] {len(samples)} samples -> {out_parquet}")


@app.command()
def label_bins(
    config: Path = typer.Option("configs/pipeline_mvp.yaml", "--config"),
    n_per_bin: int = typer.Option(50, "--n-per-bin"),
    output: Optional[Path] = typer.Option(None, "--output"),
):
    """Export bin samples as a CSV ready for human labeling."""
    cfg = _load_cfg(config)
    import csv
    import pyarrow.parquet as pq
    from cyberhunter.calibration.bin_sampler import sample_bins

    console.print("[bold]Exporting bin samples for labeling...[/bold]")

    # Load scored data
    scored_dir = _output_root(cfg) / "data" / "scored"
    all_records = []
    for fpath in sorted(scored_dir.glob("*.parquet")):
        t = pq.read_table(str(fpath))
        for i in range(len(t)):
            rec = {col: t.column(col)[i].as_py() for col in t.column_names}
            all_records.append(rec)

    if not all_records:
        console.print("[red]No scored data found![/red]")
        raise typer.Exit(1)

    # Override per_bin for labeling
    label_cfg = cfg.calibration.model_copy(update={"per_bin": n_per_bin})
    samples = sample_bins(all_records, cfg=label_cfg, seed=cfg.runtime.seed)

    out_path = output or _output_root(cfg) / "data" / "calibration" / "label_bins_review.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    columns = [
        "bin", "doc_id", "cyber_score", "topic", "url", "domain",
        "text_preview", "label_is_cyber", "label_cpt_worthy",
        "label_topic", "reviewer_notes",
    ]
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        for sample in samples:
            row = {col: sample.get(col, "") for col in columns}
            writer.writerow(row)

    console.print(f"[green]Label file:[/green] {out_path} ({len(samples)} samples)")


@app.command()
def import_bin_labels(
    config: Path = typer.Option("configs/pipeline_mvp.yaml", "--config"),
    csv_path: Path = typer.Option(..., "--csv-path", help="Path to labeled CSV file"),
):
    """Import labeled bin CSV back into calibration parquet."""
    cfg = _load_cfg(config)
    import csv as csv_mod
    from cyberhunter.ingest.shard_writer import write_parquet_shard
    import pyarrow.parquet as pq

    console.print(f"[bold]Importing labels from {csv_path}...[/bold]")

    # Read existing bin samples
    bin_path = _output_root(cfg) / "data" / "calibration" / "bin_samples.parquet"
    existing = {}
    if bin_path.exists():
        t = pq.read_table(str(bin_path))
        for i in range(len(t)):
            rec = {col: t.column(col)[i].as_py() for col in t.column_names}
            existing[rec.get("doc_id", "")] = rec

    # Read labeled CSV
    labeled_count = 0
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv_mod.DictReader(f)
        for row in reader:
            doc_id = row.get("doc_id", "")
            if doc_id in existing:
                existing[doc_id]["label_is_cyber"] = row.get("label_is_cyber", "")
                existing[doc_id]["label_cpt_worthy"] = row.get("label_cpt_worthy", "")
                existing[doc_id]["label_topic"] = row.get("label_topic", "")
                existing[doc_id]["reviewer_notes"] = row.get("reviewer_notes", "")
                labeled_count += 1

    # Write back
    out_path = _output_root(cfg) / "data" / "calibration" / "bin_samples_labeled.parquet"
    write_parquet_shard(list(existing.values()), out_path)
    console.print(f"[green]Imported:[/green] {labeled_count} labeled samples -> {out_path}")


@app.command()
def calibration_report(
    config: Path = typer.Option("configs/pipeline_mvp.yaml", "--config"),
):
    """Generate calibration report from labeled bin samples."""
    cfg = _load_cfg(config)
    from cyberhunter.calibration.calibration_report import write_calibration_report
    import pyarrow.parquet as pq

    console.print("[bold]Generating calibration report...[/bold]")

    # Try labeled first, fall back to unlabeled
    labeled_path = _output_root(cfg) / "data" / "calibration" / "bin_samples_labeled.parquet"
    unlabeled_path = _output_root(cfg) / "data" / "calibration" / "bin_samples.parquet"

    source_path = labeled_path if labeled_path.exists() else unlabeled_path
    if not source_path.exists():
        console.print("[red]No calibration samples found! Run sample-bins first.[/red]")
        raise typer.Exit(1)

    t = pq.read_table(str(source_path))
    samples = []
    for i in range(len(t)):
        rec = {col: t.column(col)[i].as_py() for col in t.column_names}
        samples.append(rec)

    metrics_path = _output_root(cfg) / "models" / "cyber_relevance_mvp" / "metrics.json"
    out_report = _output_root(cfg) / "reports" / "calibration_report.md"
    write_calibration_report(samples, metrics_path=metrics_path if metrics_path.exists() else None, out_path=out_report)

    console.print(f"[green]Calibration report:[/green] {out_report}")


@app.command()
def apply_thresholds(
    config: Path = typer.Option("configs/pipeline_mvp.yaml", "--config"),
    high_precision: float = typer.Option(0.90, "--high-precision"),
    balanced: float = typer.Option(0.75, "--balanced"),
    full_coverage: float = typer.Option(0.50, "--full-coverage"),
):
    """Apply threshold profiles to scored data and show split counts (dry-run)."""
    cfg = _load_cfg(config)
    import pyarrow.parquet as pq
    from collections import Counter

    console.print("[bold]Applying thresholds (dry-run)...[/bold]")

    scored_dir = _output_root(cfg) / "data" / "scored"
    all_scores = []
    for fpath in sorted(scored_dir.glob("*.parquet")):
        t = pq.read_table(str(fpath))
        if "cyber_score" in t.column_names:
            for i in range(len(t)):
                all_scores.append(t.column("cyber_score")[i].as_py())

    if not all_scores:
        console.print("[red]No scored data found![/red]")
        raise typer.Exit(1)

    counts = Counter()
    for score in all_scores:
        if score >= high_precision:
            counts["high_precision"] += 1
        elif score >= balanced:
            counts["balanced"] += 1
        elif score >= full_coverage:
            counts["full_coverage"] += 1
        else:
            counts["rejected"] += 1

    console.print(f"Total scored: {len(all_scores):,}")
    console.print(f"\nSplit counts:")
    console.print(f"  high_precision (>= {high_precision:.2f}): {counts['high_precision']:,}")
    console.print(f"  balanced (>= {balanced:.2f}): {counts['balanced']:,}")
    console.print(f"  full_coverage (>= {full_coverage:.2f}): {counts['full_coverage']:,}")
    console.print(f"  rejected (< {full_coverage:.2f}): {counts['rejected']:,}")


@app.command()
def build_corpus(
    config: Path = typer.Option("configs/pipeline_mvp.yaml", "--config"),
    profile: str = typer.Option("high_precision", "--threshold-profile"),
):
    """Build final corpus split from scored candidates."""
    cfg = _load_cfg(config)
    from cyberhunter.corpus.build_corpus import build_corpus
    from cyberhunter.filters.quality_filter import quality_check
    from cyberhunter.dedup.exact import multi_key_dedup
    from cyberhunter.dedup.url_dedup import url_dedup
    from cyberhunter.filters.pii_secret_filter import tag_secrets
    import pyarrow.parquet as pq

    console.print("[bold]Building corpus...[/bold]")

    # Load all scored data
    scored_dir = _output_root(cfg) / "data" / "scored"
    all_records = []
    for fpath in sorted(scored_dir.glob("*.parquet")):
        t = pq.read_table(str(fpath))
        for i in range(len(t)):
            rec = {}
            for col in t.column_names:
                val = t.column(col)[i].as_py()
                rec[col] = val
            all_records.append(rec)

    if not all_records:
        console.print("[red]No scored data found![/red]")
        raise typer.Exit(1)

    console.print(f"Loaded {len(all_records)} scored records")

    # Quality filter
    quality_passed = []
    quality_removed = 0
    for rec in all_records:
        text = rec.get("text", "")
        topic = rec.get("topic")
        passed, flags = quality_check(text, cfg.quality, topic)
        rec["quality_flags"] = flags
        if passed:
            quality_passed.append(rec)
        else:
            quality_removed += 1

    console.print(f"Quality filter: {len(quality_passed)} passed, {quality_removed} removed")

    # Tag secrets (does NOT exclude)
    tag_secrets(quality_passed)

    # Dedup
    deduped, dedup_stats = multi_key_dedup(quality_passed, keys=["text_sha256", "doc_id"])
    console.print(f"Dedup: {len(deduped)} remaining, {dedup_stats}")

    # URL dedup
    url_deduped, url_dup_count = url_dedup(deduped)
    dedup_stats["url_dedup"] = url_dup_count
    console.print(f"URL dedup: {len(url_deduped)} remaining, {url_dup_count} removed")

    # Build corpus
    final_dir = _output_root(cfg) / "data" / "final"
    counts = build_corpus(url_deduped, cfg.threshold_profiles, final_dir)

    console.print("[green]Corpus built:[/green]")
    for name, count in counts.items():
        console.print(f"  {name}: {count}")

    return counts


@app.command()
def train_relevance_fast(
    config: Path = typer.Option("configs/pipeline_mvp.yaml", "--config"),
    max_features: int = typer.Option(2**20, "--max-features"),
):
    """Train fast HashingVectorizer + SGD classifier."""
    cfg = _load_cfg(config)
    from cyberhunter.classifiers.train_fast import train_fast_classifier
    from cyberhunter.classifiers.train_relevance_mvp import train_mvp_classifier
    from cyberhunter.reports.classifier_report import write_classifier_report
    import pyarrow.parquet as pq

    console.print("[bold]Training fast relevance classifier...[/bold]")

    pos_path = _output_root(cfg) / "data" / "seeds" / "positive_seed.parquet"
    neg_path = _output_root(cfg) / "data" / "seeds" / "negative_seed.parquet"
    if not pos_path.exists() or not neg_path.exists():
        console.print("[red]Seed data not found![/red]")
        raise typer.Exit(1)

    pos_table = pq.read_table(str(pos_path))
    neg_table = pq.read_table(str(neg_path))
    texts, labels = [], []
    for i in range(len(pos_table)):
        text = pos_table.column("text")[i].as_py()
        if text:
            texts.append(text)
            labels.append(1)
    for i in range(len(neg_table)):
        text = neg_table.column("text")[i].as_py()
        if text:
            texts.append(text)
            labels.append(0)

    console.print(f"Training data: {sum(labels)} positive, {len(labels) - sum(labels)} negative")

    # Train fast classifier
    fast_dir = _output_root(cfg) / "models" / "cyber_relevance_fast"
    fast_metrics = train_fast_classifier(
        texts, labels, max_features=max_features, max_chars=3000, output_dir=fast_dir,
    )

    # Train MVP for comparison (skip if already exists)
    mvp_metrics_path = _output_root(cfg) / "models" / "cyber_relevance_mvp" / "metrics.json"
    if mvp_metrics_path.exists():
        with open(mvp_metrics_path) as f:
            mvp_metrics = json.load(f)
    else:
        mvp_dir = _output_root(cfg) / "models" / "cyber_relevance_mvp"
        mvp_metrics = train_mvp_classifier(texts, labels, output_dir=mvp_dir)

    # Comparison report
    console.print("\n[bold]Classifier Comparison:[/bold]")
    console.print(f"  {'Metric':<25} {'MVP (TF-IDF+LogReg)':<25} {'Fast (Hash+SGD)':<25}")
    console.print(f"  {'-'*75}")
    for metric in ["f1", "roc_auc", "pr_auc", "training_time_seconds"]:
        mvp_val = mvp_metrics.get(metric, "N/A")
        fast_val = fast_metrics.get(metric, "N/A")
        if isinstance(mvp_val, float):
            mvp_val = f"{mvp_val:.4f}"
        if isinstance(fast_val, float):
            fast_val = f"{fast_val:.4f}"
        console.print(f"  {metric:<25} {str(mvp_val):<25} {str(fast_val):<25}")

    fast_throughput = fast_metrics.get("prediction_throughput_docs_per_sec", "N/A")
    console.print(f"\n  Fast classifier throughput: {fast_throughput} docs/s")
    console.print(f"[green]Fast model saved:[/green] {fast_dir}")


@app.command()
def report(
    config: Path = typer.Option("configs/pipeline_mvp.yaml", "--config"),
    run_name: Optional[str] = typer.Option(None, "--run-name"),
):
    """Generate final batch extraction report."""
    cfg = _load_cfg(config)
    from cyberhunter.reports.batch_report import write_batch_report
    import pyarrow.parquet as pq
    from collections import Counter

    console.print("[bold]Generating batch report...[/bold]")

    stats: dict = {
        "run_name": run_name or f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
        "pipeline_version": cfg.pipeline.version,
    }

    # Load seed counts
    pos_path = _output_root(cfg) / "data" / "seeds" / "positive_seed.parquet"
    neg_path = _output_root(cfg) / "data" / "seeds" / "negative_seed.parquet"
    if pos_path.exists():
        t = pq.read_table(str(pos_path))
        stats["positive_seed_retained"] = len(t)
    if neg_path.exists():
        t = pq.read_table(str(neg_path))
        stats["negative_seed_retained"] = len(t)

    # Load classifier metrics
    metrics_path = _output_root(cfg) / "models" / "cyber_relevance_mvp" / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path) as f:
            stats["classifier_metrics"] = json.load(f)

    # Load scored data stats
    scored_dir = _output_root(cfg) / "data" / "scored"
    total_scored = 0
    topic_dist: Counter = Counter()
    domain_dist: Counter = Counter()
    secret_count = 0

    for fpath in sorted(scored_dir.glob("*.parquet")):
        t = pq.read_table(str(fpath))
        total_scored += len(t)
        if "topic" in t.column_names:
            for i in range(min(len(t), 100000)):
                topic_dist[t.column("topic")[i].as_py() or "unknown"] += 1
        if "domain" in t.column_names:
            for i in range(min(len(t), 100000)):
                d = t.column("domain")[i].as_py()
                if d:
                    domain_dist[d] += 1
        if "secret_flags" in t.column_names:
            for i in range(min(len(t), 100000)):
                sf = t.column("secret_flags")[i].as_py()
                if sf:
                    secret_count += 1

    stats["scored_docs"] = total_scored
    stats["topic_distribution"] = dict(topic_dist)
    stats["top_domains"] = dict(domain_dist.most_common(100))
    stats["docs_with_secrets"] = secret_count

    # Corpus counts
    final_dir = _output_root(cfg) / "data" / "final"
    for profile in ("high_precision", "balanced", "full_coverage", "rejected"):
        pdir = final_dir / profile
        count = 0
        if pdir.exists():
            for shard in pdir.glob("*.parquet"):
                t = pq.read_table(str(shard))
                count += len(t)
        stats[f"accepted_{profile}"] = count

    # Write report
    report_path = _output_root(cfg) / "reports" / "batch_extraction_report.md"
    write_batch_report(stats, report_path)
    console.print(f"[green]Report:[/green] {report_path}")


@app.command()
def run_mvp(
    config: Path = typer.Option("configs/pipeline_mvp.yaml", "--config"),
    max_docs: int = typer.Option(100000, "--max-docs"),
    num_workers: int = typer.Option(16, "--num-workers"),
    batch_size: int = typer.Option(2048, "--batch-size"),
    run_name: Optional[str] = typer.Option(None, "--run-name"),
):
    """Run full MVP pipeline: inspect → build-seed → sample-negatives → train → score → sample-bins → build-corpus → report."""
    name = run_name or f"mvp_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    console.print(f"[bold green]Running full MVP pipeline: {name}[/bold green]")

    console.print("\n[bold]Step 1/8: Inspect data[/bold]")
    inspect_data(config=config)

    console.print("\n[bold]Step 2/8: Build seed[/bold]")
    build_seed(config=config, max_docs=50000)

    console.print("\n[bold]Step 3/8: Sample negatives[/bold]")
    sample_negatives(config=config, n_random=200000, n_hard=100000, num_workers=num_workers)

    console.print("\n[bold]Step 4/8: Train relevance MVP[/bold]")
    train_relevance_mvp(config=config)

    console.print("\n[bold]Step 5/8: Score Nemotron[/bold]")
    score_nemotron(config=config, max_docs=max_docs, batch_size=batch_size, num_workers=num_workers, out_shard_prefix=name)

    console.print("\n[bold]Step 6/8: Sample bins[/bold]")
    sample_bins(config=config)

    console.print("\n[bold]Step 7/8: Build corpus[/bold]")
    build_corpus(config=config, profile="high_precision")

    console.print("\n[bold]Step 8/8: Generate report[/bold]")
    report(config=config, run_name=name)

    console.print(f"\n[bold green]MVP pipeline complete: {name}[/bold green]")


@app.command()
def run_batch(
    config: Path = typer.Option("configs/pipeline_mvp.yaml", "--config"),
    max_docs: int = typer.Option(1000000, "--max-docs"),
    num_workers: int = typer.Option(32, "--num-workers"),
    batch_size: int = typer.Option(4096, "--batch-size"),
    run_name: Optional[str] = typer.Option(None, "--run-name"),
    scoring_backend: Optional[str] = typer.Option(None, "--scoring-backend"),
    profile: bool = typer.Option(False, "--profile"),
    profile_output: Optional[Path] = typer.Option(None, "--profile-output"),
    profile_top_k_files: int = typer.Option(20, "--profile-top-k-files"),
    profile_run_label: Optional[str] = typer.Option(None, "--profile-run-label"),
):
    """Run batch scoring and corpus building using existing trained classifier."""
    name = run_name or f"batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    console.print(f"[bold green]Running batch pipeline: {name}[/bold green]")

    console.print("\n[bold]Step 1/4: Score Nemotron[/bold]")
    score_nemotron(config=config, max_docs=max_docs, batch_size=batch_size, num_workers=num_workers, out_shard_prefix=name, scoring_backend=scoring_backend, profile=profile, profile_output=profile_output, profile_top_k_files=profile_top_k_files, profile_run_label=profile_run_label or name)

    console.print("\n[bold]Step 2/4: Sample bins[/bold]")
    sample_bins(config=config)

    console.print("\n[bold]Step 3/4: Build corpus[/bold]")
    build_corpus(config=config, profile="high_precision")

    console.print("\n[bold]Step 4/4: Generate report[/bold]")
    report(config=config, run_name=name)

    console.print(f"\n[bold green]Batch pipeline complete: {name}[/bold green]")


# ── Milestone 3B: Active Learning & Classifier Generalization ──────────────

@app.command()
def build_nemotron_review_set(
    config: Path = typer.Option("configs/pipeline_industrial.yaml", "--config"),
    per_bin: int = typer.Option(2000, "--per-bin"),
    topic_per: int = typer.Option(500, "--topic-per"),
):
    """Build stratified active learning review set from scored Nemotron candidates."""
    cfg = _load_cfg(config)
    from cyberhunter.active_learning.review_set import build_review_set

    scored_dir = _output_root(cfg) / "data" / "scored"
    output_dir = _output_root(cfg) / "data" / "active_learning"

    console.print("[bold]Building Nemotron review set...[/bold]")
    stats = build_review_set(
        scored_dir=scored_dir,
        output_dir=output_dir,
        per_bin=per_bin,
        topic_per=topic_per,
        seed=cfg.runtime.seed,
    )

    console.print(f"[green]Review set built:[/green] {stats['total']} samples")
    console.print(f"  Parquet: {stats.get('parquet_path', '')}")
    console.print(f"  CSV: {stats.get('csv_path', '')}")
    for key in ["bin_high", "bin_mid", "bin_low", "bin_lexical", "bin_fp"]:
        console.print(f"  {key}: {stats.get(key, 0)}")

    if stats["total"] > 0:
        console.print("\n[bold yellow]Next step: Label the CSV file, then run:[/bold yellow]")
        console.print("  cyberhunter import-nemotron-labels")


@app.command()
def label_nemotron_review_set(
    config: Path = typer.Option("configs/pipeline_industrial.yaml", "--config"),
    backend: str = typer.Option("manual_csv", "--backend"),
    api_base: Optional[str] = typer.Option(None, "--api-base"),
    api_key: Optional[str] = typer.Option(None, "--api-key"),
    model: str = typer.Option("gpt-4o-mini", "--model"),
    max_rows: Optional[int] = typer.Option(None, "--max-rows"),
):
    """Label review set (manual or LLM-assisted)."""
    cfg = _load_cfg(config)
    from cyberhunter.active_learning.llm_labeler import label_with_openai_compatible, validate_csv_format

    output_root = _output_root(cfg)
    csv_path = output_root / "data" / "active_learning" / "nemotron_review_round1.csv"
    output_path = output_root / "data" / "active_learning" / "nemotron_review_round1_labeled.csv"

    if not csv_path.exists():
        console.print(f"[red]Review CSV not found: {csv_path}[/red]")
        console.print("Run 'cyberhunter build-nemotron-review-set' first.")
        raise typer.Exit(1)

    if backend == "manual_csv":
        # Just validate and report
        info = validate_csv_format(csv_path)
        console.print(f"Review CSV: {info['total_rows']} rows")
        if info.get("labeled_count", 0) > 0:
            console.print(f"  Already labeled: {info['labeled_count']}")
        else:
            console.print("[yellow]No labels yet. Edit the CSV file manually or use --backend openai_compatible[/yellow]")
        return

    if backend == "openai_compatible":
        if not api_base or not api_key:
            console.print("[red]--api-base and --api-key required for openai_compatible backend[/red]")
            raise typer.Exit(1)
        stats = label_with_openai_compatible(
            csv_path=csv_path,
            output_path=output_path,
            api_base=api_base,
            api_key=api_key,
            model=model,
            max_rows=max_rows,
        )
        console.print(f"[green]Labeled:[/green] {stats['labeled']}/{stats['total']} ({stats['errors']} errors)")
    else:
        console.print(f"[red]Unknown backend: {backend}[/red]")
        raise typer.Exit(1)


@app.command()
def import_nemotron_labels(
    config: Path = typer.Option("configs/pipeline_industrial.yaml", "--config"),
    csv_path: Optional[Path] = typer.Option(None, "--csv"),
):
    """Import labeled review CSV, validate, and write parquet."""
    cfg = _load_cfg(config)
    from cyberhunter.active_learning.import_labels import import_labels

    output_root = _output_root(cfg)
    if csv_path is None:
        csv_path = output_root / "data" / "active_learning" / "nemotron_review_round1_labeled.csv"

    if not csv_path.exists():
        # Also check unlabeled file
        unlabeled = output_root / "data" / "active_learning" / "nemotron_review_round1.csv"
        if unlabeled.exists():
            console.print(f"[yellow]Labeled CSV not found. Using unlabeled: {unlabeled}[/yellow]")
            csv_path = unlabeled
        else:
            console.print("[red]No CSV found. Run build-nemotron-review-set first.[/red]")
            raise typer.Exit(1)

    output_parquet = output_root / "data" / "active_learning" / "nemotron_review_round1_labeled.parquet"

    console.print("[bold]Importing labels...[/bold]")
    stats = import_labels(csv_path=csv_path, output_parquet=output_parquet)

    console.print(f"[green]Imported:[/green] {stats['imported']} records ({stats['errors']} errors)")
    console.print(f"  Labeled: {stats['labeled']}, Yes: {stats['is_cyber_yes']}, No: {stats['is_cyber_no']}")
    console.print(f"  Output: {stats['output']}")

    if stats['labeled'] > 0:
        console.print("\n[bold yellow]Next step: Build validation set[/bold yellow]")
        console.print("  cyberhunter build-nemotron-validation")


@app.command()
def build_nemotron_validation(
    config: Path = typer.Option("configs/pipeline_industrial.yaml", "--config"),
):
    """Build locked Nemotron-native validation set from labeled data."""
    cfg = _load_cfg(config)
    from cyberhunter.active_learning.validation import build_validation

    output_root = _output_root(cfg)
    labeled_parquet = output_root / "data" / "active_learning" / "nemotron_review_round1_labeled.parquet"
    output_dir = output_root / "data" / "eval"

    if not labeled_parquet.exists():
        console.print(f"[red]Labeled parquet not found: {labeled_parquet}[/red]")
        console.print("Run import-nemotron-labels first.")
        raise typer.Exit(1)

    console.print("[bold]Building Nemotron-native validation set...[/bold]")
    stats = build_validation(labeled_parquet=labeled_parquet, output_dir=output_dir)

    console.print(f"[green]Validation set:[/green] {stats['validation']} samples")
    console.print(f"  Training set: {stats['train']} samples")
    console.print(f"  Confirmed: {stats['confirmed']} (pos={stats['positives']}, neg={stats['negatives']}, uncertain={stats['uncertain']})")

    if stats['validation'] > 0:
        console.print("\n[bold yellow]Next step: Train v2 classifier[/bold yellow]")
        console.print("  cyberhunter train-relevance-v2")


@app.command()
def train_relevance_v2(
    config: Path = typer.Option("configs/pipeline_industrial.yaml", "--config"),
):
    """Train classifier v2 with Nemotron-native labeled data."""
    cfg = _load_cfg(config)
    from cyberhunter.active_learning.train_v2 import train_v2_classifier

    output_root = _output_root(cfg)
    positive_seed = output_root / "data" / "seeds" / "positive_seed.parquet"
    negative_seed = output_root / "data" / "seeds" / "negative_seed.parquet"
    nemotron_train = output_root / "data" / "eval" / "nemotron_train_round1.parquet"
    model_dir = output_root / "models" / "cyber_relevance_v2"

    if not positive_seed.exists() or not negative_seed.exists():
        console.print("[red]Seed files not found. Run build-seed and sample-negatives-fast first.[/red]")
        raise typer.Exit(1)

    nemotron_path = nemotron_train if nemotron_train.exists() else None
    if nemotron_path is None:
        console.print("[yellow]No Nemotron-native training data. Training with seed data only.[/yellow]")

    console.print("[bold]Training classifier v2...[/bold]")
    metrics = train_v2_classifier(
        positive_seed_path=positive_seed,
        negative_seed_path=negative_seed,
        nemotron_train_path=nemotron_path,
        output_dir=model_dir,
        max_chars=cfg.runtime.max_chars_per_doc,
        seed=cfg.runtime.seed,
    )

    console.print(f"[green]V2 trained:[/green] F1={metrics['f1']:.3f}, AP={metrics['pr_auc']:.3f}")
    comp = metrics.get("composition", {})
    console.print(f"  Composition: seed_pos={comp.get('seed_pos',0)}, nem_pos={comp.get('nemotron_pos',0)}, "
                  f"borderline={comp.get('borderline_pos',0)}")
    console.print(f"  Model: {model_dir}")

    # Show threshold metrics
    tm = metrics.get("threshold_metrics", {})
    console.print("\n  Precision at thresholds:")
    for t in [0.70, 0.80, 0.85, 0.90, 0.93, 0.95]:
        p_key = f"precision@{t}"
        y_key = f"yield@{t}"
        if p_key in tm:
            console.print(f"    >={t}: precision={tm[p_key]:.3f}, yield={tm.get(y_key, 0)}")


@app.command()
def calibrate_thresholds_v2(
    config: Path = typer.Option("configs/pipeline_industrial.yaml", "--config"),
):
    """Calibrate thresholds from Nemotron-native validation set."""
    cfg = _load_cfg(config)
    from cyberhunter.active_learning.train_v2 import calibrate_thresholds

    output_root = _output_root(cfg)
    model_path = output_root / "models" / "cyber_relevance_v2" / "model.joblib"
    validation_path = output_root / "data" / "eval" / "nemotron_native_validation.parquet"
    output_yaml = Path("configs") / "calibrated_thresholds_v2.yaml"

    if not model_path.exists():
        console.print("[red]V2 model not found. Run train-relevance-v2 first.[/red]")
        raise typer.Exit(1)

    if not validation_path.exists():
        console.print("[red]Nemotron validation set not found. Run build-nemotron-validation first.[/red]")
        raise typer.Exit(1)

    console.print("[bold]Calibrating thresholds...[/bold]")
    result = calibrate_thresholds(
        model_path=model_path,
        validation_path=validation_path,
        output_yaml=output_yaml,
    )

    if "error" in result:
        console.print(f"[red]Error: {result['error']}[/red]")
        raise typer.Exit(1)

    thresholds = result["thresholds"]
    console.print(f"[green]Thresholds calibrated[/green] (validation: {result['validation_size']} docs)")
    for profile, info in thresholds.items():
        if isinstance(info, dict) and "cyber_score_min" in info:
            console.print(f"  {profile}: threshold={info['cyber_score_min']}, target_precision={info['target_precision']}")
    console.print(f"  Written to: {output_yaml}")


@app.command()
def build_gold_review_set(
    config: Path = typer.Option("configs/pipeline_industrial.yaml", "--config"),
):
    """Build gold-label review set from v2 scored Nemotron outputs."""
    cfg = _load_cfg(config)
    from cyberhunter.active_learning.gold_labels import build_gold_review_set

    output_root = _output_root(cfg)
    scored_dir = output_root / "data" / "scored"
    gold_dir = output_root / "data" / "gold_labels"

    if not scored_dir.exists():
        console.print("[red]No scored data found. Run score-nemotron first.[/red]")
        raise typer.Exit(1)

    console.print("[bold]Building gold-label review set...[/bold]")
    result = build_gold_review_set(scored_dir=scored_dir, output_dir=gold_dir)

    console.print(f"[green]Gold review set built:[/green] {result['total']} samples")
    for bin_name, count in result.get("by_bin", {}).items():
        console.print(f"  {bin_name}: {count}")
    for subset, count in result.get("by_subset", {}).items():
        console.print(f"  subset {subset}: {count}")
    console.print(f"  Parquet: {result.get('parquet_path', '')}")
    console.print(f"  CSV: {result.get('csv_path', '')}")


@app.command()
def label_gold_review_set(
    config: Path = typer.Option("configs/pipeline_industrial.yaml", "--config"),
    backend: str = typer.Option("openai_compatible", "--backend"),
    api_base: Optional[str] = typer.Option(None, "--api-base"),
    api_key: Optional[str] = typer.Option(None, "--api-key"),
    model: str = typer.Option("glm5.1-w4a8-4maas", "--model"),
    max_concurrency: int = typer.Option(10, "--max-concurrency"),
    max_rows: Optional[int] = typer.Option(None, "--max-rows"),
):
    """Label gold review set using LLM or manual CSV."""
    cfg = _load_cfg(config)
    output_root = _output_root(cfg)
    gold_dir = output_root / "data" / "gold_labels"

    csv_path = gold_dir / "gold_review_round1.csv"
    if not csv_path.exists():
        console.print("[red]Gold review CSV not found. Run build-gold-review-set first.[/red]")
        raise typer.Exit(1)

    if backend == "manual_csv":
        console.print("[yellow]Manual CSV mode. Fill in label columns in:[/yellow]")
        console.print(f"  {csv_path}")
        return

    if backend == "openai_compatible":
        from cyberhunter.active_learning.gold_llm_labeler import label_gold_review_set

        if not api_base:
            api_base = "https://cbpecq8oomh5cpbbk9gm5ck85cbpoaoe.openapi-sj.sii.edu.cn/v1"
        if not api_key:
            api_key = "stpmj/4hRawPjQCf0fk70W6HnObgXtkonX3qHCCNsPc="

        output_path = gold_dir / "gold_review_round1_labeled.csv"

        console.print(f"[bold]Labeling with {model} (concurrency={max_concurrency})...[/bold]")
        result = label_gold_review_set(
            csv_path=csv_path,
            output_path=output_path,
            api_base=api_base,
            api_key=api_key,
            model=model,
            max_concurrency=max_concurrency,
            max_rows=max_rows,
        )

        console.print(f"[green]Labeling complete:[/green] {result['labeled']} labeled, {result['errors']} errors")
    else:
        console.print(f"[red]Unknown backend: {backend}[/red]")
        raise typer.Exit(1)


@app.command()
def import_gold_labels(
    config: Path = typer.Option("configs/pipeline_industrial.yaml", "--config"),
    csv: Optional[Path] = typer.Option(None, "--csv"),
):
    """Import gold labels from CSV with validation."""
    cfg = _load_cfg(config)
    output_root = _output_root(cfg)
    gold_dir = output_root / "data" / "gold_labels"

    csv_path = csv or gold_dir / "gold_review_round1_labeled.csv"
    output_parquet = gold_dir / "gold_review_round1_labeled.parquet"

    if not csv_path.exists():
        console.print(f"[red]CSV not found: {csv_path}[/red]")
        raise typer.Exit(1)

    from cyberhunter.active_learning.gold_llm_labeler import import_gold_labels

    console.print(f"[bold]Importing gold labels from {csv_path}...[/bold]")
    result = import_gold_labels(csv_path=csv_path, output_parquet=output_parquet)

    console.print(f"[green]Import complete:[/green] {result['imported']} rows, {result['errors']} errors")
    console.print(f"  Labeled: {result['labeled']}")
    console.print(f"  is_cyber=yes: {result.get('is_cyber_yes', 0)}")
    console.print(f"  is_cyber=no: {result.get('is_cyber_no', 0)}")
    console.print(f"  cpt_worthy=yes: {result.get('cpt_worthy_yes', 0)}")
    for subset, count in result.get("by_subset", {}).items():
        console.print(f"  subset {subset}: {count} labeled")


@app.command()
def gold_calibration_report(
    config: Path = typer.Option("configs/pipeline_industrial.yaml", "--config"),
):
    """Generate gold-label calibration report."""
    cfg = _load_cfg(config)
    output_root = _output_root(cfg)
    gold_dir = output_root / "data" / "gold_labels"

    labeled_path = gold_dir / "gold_review_round1_labeled.parquet"
    if not labeled_path.exists():
        console.print("[red]Labeled gold data not found. Run import-gold-labels first.[/red]")
        raise typer.Exit(1)

    from cyberhunter.active_learning.gold_calibration import generate_gold_calibration_report

    report_path = output_root / "reports" / "gold_label_calibration_report.md"

    console.print("[bold]Generating gold calibration report...[/bold]")
    result = generate_gold_calibration_report(
        labeled_parquet=labeled_path,
        output_report=report_path,
    )

    if "error" in result:
        console.print(f"[red]Error: {result['error']}[/red]")
        raise typer.Exit(1)

    console.print(f"[green]Calibration report written to {report_path}[/green]")
    console.print(f"  Labeled samples: {result['total_labeled']}")
    console.print(f"  Cyber-positive: {result['cyber_pos']}")
    console.print(f"  CPT-worthy: {result['cpt_worthy']}")
    thresholds = result.get("thresholds", {})
    console.print(f"  high_precision_cpt: {thresholds.get('high_precision_cpt', '?')}")
    console.print(f"  balanced_cpt: {thresholds.get('balanced_cpt', '?')}")


@app.command()
def write_gold_thresholds(
    config: Path = typer.Option("configs/pipeline_industrial.yaml", "--config"),
):
    """Write gold-calibrated threshold config."""
    cfg = _load_cfg(config)
    output_root = _output_root(cfg)
    gold_dir = output_root / "data" / "gold_labels"

    labeled_path = gold_dir / "gold_review_round1_labeled.parquet"
    if not labeled_path.exists():
        console.print("[red]Labeled gold data not found. Run import-gold-labels first.[/red]")
        raise typer.Exit(1)

    from cyberhunter.active_learning.gold_calibration import write_gold_thresholds

    output_yaml = Path("configs") / "gold_thresholds_v2.yaml"

    console.print("[bold]Writing gold-calibrated thresholds...[/bold]")
    result = write_gold_thresholds(
        labeled_parquet=labeled_path,
        output_yaml=output_yaml,
    )

    if "error" in result:
        console.print(f"[red]Error: {result['error']}[/red]")
        raise typer.Exit(1)

    console.print(f"[green]Gold thresholds written to {output_yaml}[/green]")
    default = result.get("thresholds", {}).get("default", {})
    console.print(f"  high_precision_cpt: {default.get('high_precision_cpt', '?')}")
    console.print(f"  balanced_cpt: {default.get('balanced_cpt', '?')}")
    console.print(f"  broad_candidates: {default.get('broad_candidates', '?')}")


@app.command()
def build_final_corpus(
    config: Path = typer.Option("configs/pipeline_industrial.yaml", "--config"),
    thresholds: Optional[Path] = typer.Option(None, "--thresholds"),
    shard_prefix: Optional[str] = typer.Option(None, "--shard-prefix"),
    cpt_worthy_threshold_high: float = typer.Option(0.75, "--cpt-worthy-threshold-high"),
    cpt_worthy_threshold_balanced: float = typer.Option(0.60, "--cpt-worthy-threshold-balanced"),
):
    """Build final 6-way CPT-ready corpus splits using cyber_score + CPT-worthy scoring.

    Splits: technical_high_precision_cpt, balanced_technical_cpt,
    general_cyber_awareness, review_candidates, hard_negatives, rejected.

    Use --shard-prefix to process only specific scored shards (e.g., production_v2).
    If no CPT-worthy scores are present in scored data, falls back to cyber_score-only split.
    """
    cfg = _load_cfg(config)
    output_root = _output_root(cfg)
    scored_dir = output_root / "data" / "scored"

    # Find thresholds file
    thresh_path = thresholds or Path("configs/gold_thresholds_v2.yaml")
    if not thresh_path.exists():
        thresh_path = Path("configs/calibrated_thresholds_v2.yaml")
    if not thresh_path.exists():
        console.print("[red]No thresholds file found. Run write-gold-thresholds first.[/red]")
        raise typer.Exit(1)

    from cyberhunter.active_learning.corpus_builder import build_corpus_splits

    final_dir = output_root / "final"

    console.print(f"[bold]Building 6-way corpus splits (thresholds: {thresh_path})...[/bold]")
    console.print(f"  CPT-worthy thresholds: high={cpt_worthy_threshold_high}, balanced={cpt_worthy_threshold_balanced}")
    if shard_prefix:
        console.print(f"  Shard prefix filter: {shard_prefix}")

    result = build_corpus_splits(
        scored_dir=scored_dir,
        thresholds_yaml=thresh_path,
        output_dir=final_dir,
        shard_prefix=shard_prefix,
        cpt_worthy_threshold_high=cpt_worthy_threshold_high,
        cpt_worthy_threshold_balanced=cpt_worthy_threshold_balanced,
    )

    if "error" in result:
        console.print(f"[red]Error: {result['error']}[/red]")
        raise typer.Exit(1)

    has_cpt = result.get("has_cpt_worthy_scores", False)
    mode = "6-way (cyber_score + CPT-worthy)" if has_cpt else "5-way (cyber_score only)"
    console.print(f"[green]Corpus splits built ({mode}):[/green]")
    for split_name, info in result.items():
        if isinstance(info, dict) and "count" in info:
            cpt_info = ""
            if info.get("cpt_worthy_score_min") is not None:
                cpt_info = f", CPT-worthy: {info['cpt_worthy_score_min']:.3f}-{info['cpt_worthy_score_max']:.3f}"
            console.print(f"  {split_name}: {info['count']:,} docs, {info.get('tokens_est', 0):,} tokens{cpt_info}")


@app.command()
def train_cpt_worthy(
    config: Path = typer.Option("configs/pipeline_industrial.yaml", "--config"),
    max_chars: int = typer.Option(3000, "--max-chars"),
    seed: int = typer.Option(42, "--seed"),
):
    """Train CPT-worthy quality classifier from gold-labeled data.

    Second-stage filter that predicts whether a cyber-relevant document has
    sufficient technical depth for continued pre-training. Uses TF-IDF + LogReg
    trained on the 4,595 gold-labeled documents (593 CPT-worthy, 3,998 not).
    """
    cfg = _load_cfg(config)
    output_root = _output_root(cfg)

    labeled_parquet = output_root / "data" / "gold_labels" / "gold_review_round1_labeled.parquet"
    full_parquet = output_root / "data" / "gold_labels" / "gold_review_round1.parquet"
    output_dir = output_root / "models" / "cpt_worthy_v1"

    if not labeled_parquet.exists():
        console.print(f"[red]Labeled parquet not found: {labeled_parquet}[/red]")
        console.print("Run build-gold-review-set and label-gold-review-set first.")
        raise typer.Exit(1)

    from cyberhunter.classifiers.train_cpt_worthy import train_cpt_worthy_classifier

    console.print("[bold]Training CPT-worthy classifier...[/bold]")
    metrics = train_cpt_worthy_classifier(
        labeled_parquet=labeled_parquet,
        full_parquet=full_parquet if full_parquet.exists() else None,
        output_dir=output_dir,
        max_chars=max_chars,
        seed=seed,
    )

    if "error" in metrics:
        console.print(f"[red]Error: {metrics['error']}[/red]")
        raise typer.Exit(1)

    console.print(f"[green]CPT-worthy classifier trained:[/green]")
    console.print(f"  F1: {metrics['f1']:.3f}")
    console.print(f"  PR-AUC: {metrics['pr_auc']:.3f}")
    console.print(f"  ROC-AUC: {metrics['roc_auc']:.3f}")
    console.print(f"  CV PR-AUC: {metrics['cv_pr_auc_mean']:.3f} ± {metrics['cv_pr_auc_std']:.3f}")
    console.print(f"\n  Threshold analysis:")
    for t in [0.5, 0.6, 0.7, 0.8, 0.9]:
        p = metrics["threshold_metrics"].get(f"precision@{t}", 0)
        r = metrics["threshold_metrics"].get(f"recall@{t}", 0)
        console.print(f"    @{t}: precision={p:.1%}, recall={r:.1%}")


@app.command("build-cpt-worthy-review-set")
def build_cpt_worthy_review_set(
    config: Path = typer.Option("configs/pipeline_industrial.yaml", "--config"),
    shard_prefix: Optional[str] = typer.Option("production_v2", "--shard-prefix"),
    n_per_bin: int = typer.Option(20, "--n-per-bin"),
    seed: int = typer.Option(42, "--seed"),
):
    """Build stratified review set for CPT-worthiness evaluation.

    Samples documents across score/CPT bins for human review:
    - high_cyber_high_cpt: cyber>=0.93, cpt>=0.75 (likely good)
    - high_cyber_low_cpt: cyber>=0.93, cpt<0.25 (likely shallow)
    - medium_cyber_borderline_cpt: cyber 0.85-0.93, cpt 0.25-0.60
    - topic_balanced: technical vs awareness topics at medium cyber_score
    - awareness_false_positive: awareness topic but cyber>=0.85
    - hard_negatives: cyber 0.50-0.70, lexical matched but low cpt
    """
    cfg = _load_cfg(config)
    output_root = _output_root(cfg)
    scored_dir = output_root / "data" / "scored"
    output_path = output_root / "data" / "cpt_worthy_review" / "review_set.json"

    output_path.parent.mkdir(parents=True, exist_ok=True)

    from cyberhunter.active_learning.cpt_review_builder import build_cpt_review_set

    console.print("[bold]Building CPT-worthy review set...[/bold]")
    result = build_cpt_review_set(
        scored_dir=scored_dir,
        shard_prefix=shard_prefix,
        n_per_bin=n_per_bin,
        seed=seed,
        output_path=output_path,
    )

    if "error" in result:
        console.print(f"[red]Error: {result['error']}[/red]")
        raise typer.Exit(1)

    console.print(f"[green]CPT-worthy review set built:[/green]")
    for bin_name, items in result["bins"].items():
        console.print(f"  {bin_name}: {len(items)} samples")
    console.print(f"  Total: {result['total_samples']} samples")
    console.print(f"  Output: {output_path}")


@app.command("cpt-worthy-report")
def cpt_worthy_report(
    config: Path = typer.Option("configs/pipeline_industrial.yaml", "--config"),
    shard_prefix: Optional[str] = typer.Option("production_v2", "--shard-prefix"),
):
    """Generate CPT-worthiness evaluation report.

    Analyzes scored data with CPT-worthy scores and produces a markdown report
    with score distributions, topic-level breakdowns, examples, and token estimates.
    """
    cfg = _load_cfg(config)
    output_root = _output_root(cfg)
    scored_dir = output_root / "data" / "scored"
    report_path = output_root / "reports" / "cpt_worthiness_report.md"

    from cyberhunter.reports.cpt_worthy_report import generate_cpt_worthy_report

    console.print("[bold]Generating CPT-worthiness report...[/bold]")
    result = generate_cpt_worthy_report(
        scored_dir=scored_dir,
        output_path=report_path,
        shard_prefix=shard_prefix,
    )

    if "error" in result:
        console.print(f"[red]Error: {result['error']}[/red]")
        raise typer.Exit(1)

    console.print(f"[green]CPT-worthiness report:[/green] {report_path}")
    console.print(f"  Total records: {result['total']:,}")


@app.command("production-extraction-report")
def production_extraction_report(
    config: Path = typer.Option("configs/pipeline_industrial.yaml", "--config"),
):
    """Generate production candidate extraction report.

    Summarizes final corpus splits with token estimates and topic distributions.
    """
    cfg = _load_cfg(config)
    output_root = _output_root(cfg)
    final_dir = output_root / "final"
    report_path = output_root / "reports" / "production_candidate_extraction_report.md"

    from cyberhunter.reports.cpt_worthy_report import generate_production_extraction_report

    console.print("[bold]Generating production extraction report...[/bold]")
    result = generate_production_extraction_report(
        final_dir=final_dir,
        output_path=report_path,
    )

    if "error" in result:
        console.print(f"[red]Error: {result['error']}[/red]")
        raise typer.Exit(1)

    console.print(f"[green]Production extraction report:[/green] {report_path}")
    console.print(f"  Total docs: {result['total_docs']:,}")
    console.print(f"  Total tokens: {result['total_tokens']:,} ({result['total_tokens']/1e9:.2f}B)")


@app.command("backfill-cpt-scores")
def backfill_cpt_scores(
    config: Path = typer.Option("configs/pipeline_industrial.yaml", "--config"),
    shard_prefix: str = typer.Option("production_v2", "--shard-prefix"),
    cpt_worthy_model: Optional[Path] = typer.Option(None, "--cpt-worthy-model"),
    num_workers: int = typer.Option(4, "--num-workers"),
):
    """Backfill CPT-worthy scores into existing production scored shards.

    Processes v1 scored parquet shards, adds cpt_worthy_score, cpt_worthy_label,
    and cpt_worthy_reasons columns. Overwrites existing shards with updated versions.
    """
    cfg = _load_cfg(config)
    output_root = _output_root(cfg)
    scored_dir = output_root / "data" / "scored"

    cpt_model_path = cpt_worthy_model
    if cpt_model_path is None:
        default_cpt = output_root / "models" / "cpt_worthy_v1" / "model.joblib"
        if default_cpt.exists():
            cpt_model_path = default_cpt

    if not cpt_model_path or not cpt_model_path.exists():
        console.print("[red]CPT-worthy model not found. Run train-cpt-worthy first.[/red]")
        raise typer.Exit(1)

    from cyberhunter.scoring.add_cpt_scores import backfill_cpt_scores as _backfill

    console.print(f"[bold]Backfilling CPT-worthy scores (prefix: {shard_prefix})...[/bold]")
    console.print(f"  Model: {cpt_model_path}")

    result = _backfill(
        scored_dir=scored_dir,
        shard_prefix=shard_prefix,
        cpt_model_path=cpt_model_path,
        num_workers=num_workers,
    )

    if "error" in result:
        console.print(f"[red]Error: {result['error']}[/red]")
        raise typer.Exit(1)

    console.print(f"[green]CPT-worthy backfill complete:[/green]")
    console.print(f"  Docs scored: {result['total_scored']:,}")
    console.print(f"  Elapsed: {result['elapsed']:.1f}s ({result['docs_per_sec']:.0f} docs/s)")
    for label, count in sorted(result.get("label_counts", {}).items()):
        pct = count / max(result["total_scored"], 1) * 100
        console.print(f"  {label}: {count:,} ({pct:.1f}%)")


@app.command("benchmark-pipeline-stages")
def benchmark_pipeline_stages(
    config: Path = typer.Option("configs/pipeline_industrial.yaml", "--config"),
    model_version: str = typer.Option("v2", "--model-version"),
    sample_docs: int = typer.Option(100000, "--sample-docs"),
    num_workers: int = typer.Option(44, "--num-workers"),
    run_name: Optional[str] = typer.Option(None, "--run-name"),
):
    """Benchmark marginal cost of major pipeline stages on a fixed sample.

    Measures the incremental cost of adding each stage:
    1. read_only: Read documents and count them
    2. read_plus_text_extract: Read + extract text
    3. read_plus_recall: Add recall filtering
    4. read_plus_recall_plus_lexical: Add lexical scoring
    5. read_plus_recall_plus_lexical_plus_classifier: Add classifier scoring
    6. full_scoring_path: Add topic, CPT-worthiness, secret scan, quality, write
    """
    import json as json_mod
    import pyarrow.parquet as pq
    import joblib

    from cyberhunter.utils.files import discover_files
    from cyberhunter.config import RecallConfig
    from cyberhunter.schemas import NormalizedDocument
    from cyberhunter.filters.recall_filter import recall_check, lexical_cyber_score
    from cyberhunter.classifiers.topic_rules import classify_topic
    from cyberhunter.filters.pii_secret_filter import detect_secrets
    from cyberhunter.utils.hashing import sha256_str, make_doc_id
    from cyberhunter.utils.domains import extract_domain
    from cyberhunter.ingest.shard_writer import write_parquet_shard

    name = run_name or f"stage_benchmark_{sample_docs // 1000}k"
    cfg = _load_cfg(config)
    output_root = _output_root(cfg)
    model_name = "cyber_relevance_mvp" if model_version == "mvp" else f"cyber_relevance_{model_version}"

    model_dir = output_root / "models" / model_name
    model_path = str(model_dir / "model.joblib")
    if not model_dir.exists():
        console.print(f"[red]Model not found: {model_dir}[/red]")
        raise typer.Exit(1)

    parquet_files = sorted(discover_files(cfg.paths.nemotron_v1_root, extensions={".parquet"}))
    cfg_dict = cfg.model_dump()
    cfg_recall = RecallConfig(**cfg_dict.get("recall", {})) if cfg_dict.get("recall") else None
    min_lexical = cfg_recall.min_lexical_score_for_classifier if cfg_recall else 3
    max_chars = cfg.runtime.max_chars_per_doc

    console.print(f"[bold]Benchmarking pipeline stages ({name})...[/bold]")
    console.print(f"  Sample docs: {sample_docs}, Files: {len(parquet_files)}, Workers: {num_workers}")

    # Sample files
    from cyberhunter.scoring.file_parallel import _stratified_file_sample
    avg_docs_per_file = 3000
    n_files = min(len(parquet_files), max(num_workers * 2, (sample_docs // avg_docs_per_file) * 3))
    files = _stratified_file_sample(parquet_files, n_files)
    console.print(f"  Using {len(files)} files")

    # Load model
    model = joblib.load(model_path)

    # Stage 1: read_only
    console.print("\n[bold]Stage 1: read_only[/bold]")
    t0 = time.time()
    docs_read = 0
    for fpath in files:
        try:
            pf = pq.ParquetFile(str(fpath))
            for batch in pf.iter_batches(batch_size=4096, columns=["id"]):
                docs_read += batch.num_rows
                if docs_read >= sample_docs:
                    break
        except Exception:
            continue
        if docs_read >= sample_docs:
            break
    t_read_only = time.time() - t0
    console.print(f"  {docs_read:,} docs in {t_read_only:.1f}s = {docs_read/t_read_only:.0f} docs/s")

    # Stage 2: read_plus_text_extract
    console.print("\n[bold]Stage 2: read_plus_text_extract[/bold]")
    t0 = time.time()
    docs_extracted = 0
    for fpath in files:
        try:
            pf = pq.ParquetFile(str(fpath))
            for batch in pf.iter_batches(batch_size=4096, columns=["id", "text", "metadata"]):
                for i in range(batch.num_rows):
                    text = batch.column("text")[i].as_py()
                    if text and isinstance(text, str) and len(text.strip()) >= 50:
                        docs_extracted += 1
                    if docs_extracted >= sample_docs:
                        break
                if docs_extracted >= sample_docs:
                    break
        except Exception:
            continue
        if docs_extracted >= sample_docs:
            break
    t_text_extract = time.time() - t0
    console.print(f"  {docs_extracted:,} docs in {t_text_extract:.1f}s = {docs_extracted/t_text_extract:.0f} docs/s")

    # Stage 3: read_plus_recall
    console.print("\n[bold]Stage 3: read_plus_recall[/bold]")
    t0 = time.time()
    docs_scanned = 0
    docs_recalled = 0
    for fpath in files:
        try:
            pf = pq.ParquetFile(str(fpath))
            for batch in pf.iter_batches(batch_size=4096, columns=["id", "text", "metadata"]):
                for i in range(batch.num_rows):
                    text = batch.column("text")[i].as_py()
                    meta = batch.column("metadata")[i].as_py()
                    if not text or not isinstance(text, str) or len(text.strip()) < 50:
                        continue
                    docs_scanned += 1
                    subset = _infer_subset_from_path_bench(fpath)
                    doc = NormalizedDocument(
                        doc_id=str(batch.column("id")[i].as_py()),
                        text=text, source_path=str(fpath),
                        source_dataset="nvidia/Nemotron-CC-v2",
                        source_subset=subset, language="en",
                        char_count=len(text),
                        metadata=meta if isinstance(meta, dict) else {},
                    )
                    matched, _ = recall_check(doc, cfg_recall)
                    if matched:
                        docs_recalled += 1
                    if docs_scanned >= sample_docs:
                        break
                if docs_scanned >= sample_docs:
                    break
        except Exception:
            continue
        if docs_scanned >= sample_docs:
            break
    t_recall = time.time() - t0
    console.print(f"  {docs_scanned:,} scanned, {docs_recalled:,} recalled in {t_recall:.1f}s = {docs_scanned/t_recall:.0f} docs/s")

    # Stage 4: read_plus_recall_plus_lexical
    console.print("\n[bold]Stage 4: read_plus_recall_plus_lexical[/bold]")
    t0 = time.time()
    docs_scanned_4 = 0
    docs_after_lexical = 0
    for fpath in files:
        try:
            pf = pq.ParquetFile(str(fpath))
            for batch in pf.iter_batches(batch_size=4096, columns=["id", "text", "metadata"]):
                for i in range(batch.num_rows):
                    text = batch.column("text")[i].as_py()
                    meta = batch.column("metadata")[i].as_py()
                    if not text or not isinstance(text, str) or len(text.strip()) < 50:
                        continue
                    docs_scanned_4 += 1
                    subset = _infer_subset_from_path_bench(fpath)
                    doc = NormalizedDocument(
                        doc_id=str(batch.column("id")[i].as_py()),
                        text=text, source_path=str(fpath),
                        source_dataset="nvidia/Nemotron-CC-v2",
                        source_subset=subset, language="en",
                        char_count=len(text),
                        metadata=meta if isinstance(meta, dict) else {},
                    )
                    matched, _ = recall_check(doc, cfg_recall)
                    if not matched:
                        continue
                    lex_score = lexical_cyber_score(text[:3000])
                    if lex_score >= min_lexical:
                        docs_after_lexical += 1
                    if docs_scanned_4 >= sample_docs:
                        break
                if docs_scanned_4 >= sample_docs:
                    break
        except Exception:
            continue
        if docs_scanned_4 >= sample_docs:
            break
    t_lexical = time.time() - t0
    console.print(f"  {docs_scanned_4:,} scanned, {docs_after_lexical:,} after lexical in {t_lexical:.1f}s = {docs_scanned_4/t_lexical:.0f} docs/s")

    # Stage 5: read_plus_recall_plus_lexical_plus_classifier
    console.print("\n[bold]Stage 5: read_plus_recall_plus_lexical_plus_classifier[/bold]")
    t0 = time.time()
    docs_scanned_5 = 0
    docs_classified = 0
    for fpath in files:
        try:
            pf = pq.ParquetFile(str(fpath))
            for batch in pf.iter_batches(batch_size=4096, columns=["id", "text", "metadata"]):
                for i in range(batch.num_rows):
                    text = batch.column("text")[i].as_py()
                    meta = batch.column("metadata")[i].as_py()
                    if not text or not isinstance(text, str) or len(text.strip()) < 50:
                        continue
                    docs_scanned_5 += 1
                    subset = _infer_subset_from_path_bench(fpath)
                    doc = NormalizedDocument(
                        doc_id=str(batch.column("id")[i].as_py()),
                        text=text, source_path=str(fpath),
                        source_dataset="nvidia/Nemotron-CC-v2",
                        source_subset=subset, language="en",
                        char_count=len(text),
                        metadata=meta if isinstance(meta, dict) else {},
                    )
                    matched, _ = recall_check(doc, cfg_recall)
                    if not matched:
                        continue
                    lex_score = lexical_cyber_score(text[:3000])
                    if lex_score < min_lexical:
                        continue
                    proba = model.predict_proba([text[:max_chars]])
                    docs_classified += 1
                    if docs_scanned_5 >= sample_docs:
                        break
                if docs_scanned_5 >= sample_docs:
                    break
        except Exception:
            continue
        if docs_scanned_5 >= sample_docs:
            break
    t_classifier = time.time() - t0
    console.print(f"  {docs_scanned_5:,} scanned, {docs_classified:,} classified in {t_classifier:.1f}s = {docs_scanned_5/t_classifier:.0f} docs/s")

    # Stage 6: full_scoring_path
    console.print("\n[bold]Stage 6: full_scoring_path[/bold]")
    t0 = time.time()
    docs_scanned_6 = 0
    docs_full = 0
    scored_records = []
    for fpath in files:
        try:
            pf = pq.ParquetFile(str(fpath))
            for batch in pf.iter_batches(batch_size=4096, columns=["id", "text", "metadata"]):
                for i in range(batch.num_rows):
                    text = batch.column("text")[i].as_py()
                    meta = batch.column("metadata")[i].as_py()
                    if not text or not isinstance(text, str) or len(text.strip()) < 50:
                        continue
                    docs_scanned_6 += 1
                    subset = _infer_subset_from_path_bench(fpath)
                    doc = NormalizedDocument(
                        doc_id=str(batch.column("id")[i].as_py()),
                        text=text, source_path=str(fpath),
                        source_dataset="nvidia/Nemotron-CC-v2",
                        source_subset=subset, language="en",
                        char_count=len(text),
                        metadata=meta if isinstance(meta, dict) else {},
                    )
                    matched, reason = recall_check(doc, cfg_recall)
                    if not matched:
                        continue
                    lex_score = lexical_cyber_score(text[:3000])
                    if lex_score < min_lexical:
                        continue
                    proba = model.predict_proba([text[:max_chars]])
                    cyber_score = float(proba[0][1])
                    text_sha = sha256_str(text)
                    url = doc.url
                    domain = extract_domain(url)
                    topic, topic_conf = classify_topic(text, url)
                    secret_flags = detect_secrets(text[:5000])
                    from cyberhunter.classifiers.cpt_worthiness import score_cpt_worthiness_rules
                    cpt_result = score_cpt_worthiness_rules(text, topic, cyber_score, lex_score)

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
                        "token_count_est": len(text) // 4,
                        "recall_matched": matched,
                        "recall_reason": reason,
                        "lexical_score": lex_score,
                        "cyber_score": cyber_score,
                        "cyber_classifier_version": f"{model_name}_v1",
                        "topic": topic,
                        "topic_confidence": topic_conf,
                        "cpt_worthy_score": cpt_result.cpt_worthy_score,
                        "cpt_worthy_label": cpt_result.cpt_worthy_label,
                        "cpt_worthy_reasons": cpt_result.cpt_worthy_reasons,
                        "quality_flags": [],
                        "secret_flags": secret_flags,
                        "pipeline_version": "cyberhunter_v2",
                    }
                    scored_records.append(rec)
                    docs_full += 1
                    if docs_scanned_6 >= sample_docs:
                        break
                if docs_scanned_6 >= sample_docs:
                    break
        except Exception:
            continue
        if docs_scanned_6 >= sample_docs:
            break
    # Write a test shard
    tmp_dir = output_root / "data" / "scored" / "_benchmark_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    if scored_records:
        write_parquet_shard(scored_records[:1000], tmp_dir / "bench.parquet")
    t_full = time.time() - t0
    console.print(f"  {docs_scanned_6:,} scanned, {docs_full:,} full scored in {t_full:.1f}s = {docs_scanned_6/t_full:.0f} docs/s")

    # Marginal costs
    results = {
        "run_name": name,
        "sample_docs": sample_docs,
        "benchmarks": [
            {"variant": "read_only", "wall_time": round(t_read_only, 2), "docs": docs_read, "docs_per_sec": round(docs_read / t_read_only, 0) if t_read_only > 0 else 0, "marginal_cost": 0},
            {"variant": "read_plus_text_extract", "wall_time": round(t_text_extract, 2), "docs": docs_extracted, "docs_per_sec": round(docs_extracted / t_text_extract, 0) if t_text_extract > 0 else 0, "marginal_cost": round(t_text_extract - t_read_only, 2)},
            {"variant": "read_plus_recall", "wall_time": round(t_recall, 2), "docs": docs_scanned, "docs_per_sec": round(docs_scanned / t_recall, 0) if t_recall > 0 else 0, "marginal_cost": round(t_recall - t_text_extract, 2)},
            {"variant": "read_plus_recall_plus_lexical", "wall_time": round(t_lexical, 2), "docs": docs_scanned_4, "docs_per_sec": round(docs_scanned_4 / t_lexical, 0) if t_lexical > 0 else 0, "marginal_cost": round(t_lexical - t_recall, 2)},
            {"variant": "read_plus_recall_plus_lexical_plus_classifier", "wall_time": round(t_classifier, 2), "docs": docs_scanned_5, "docs_per_sec": round(docs_scanned_5 / t_classifier, 0) if t_classifier > 0 else 0, "marginal_cost": round(t_classifier - t_lexical, 2)},
            {"variant": "full_scoring_path", "wall_time": round(t_full, 2), "docs": docs_scanned_6, "docs_per_sec": round(docs_scanned_6 / t_full, 0) if t_full > 0 else 0, "marginal_cost": round(t_full - t_classifier, 2)},
        ],
    }

    # Write reports
    reports_dir = output_root / "reports" / "profiles"
    reports_dir.mkdir(parents=True, exist_ok=True)
    json_path = reports_dir / f"stage_benchmark_{name}.json"
    md_path = reports_dir / f"stage_benchmark_{name}.md"

    with open(json_path, "w") as f:
        json_mod.dump(results, f, indent=2)

    with open(md_path, "w") as f:
        f.write(f"# Stage Benchmark: {name}\n\n")
        f.write(f"Sample size: {sample_docs:,} docs\n\n")
        f.write("| Variant | Wall Time | Docs/sec | Marginal Cost |\n")
        f.write("|---------|-----------|----------|---------------|\n")
        for b in results["benchmarks"]:
            f.write(f"| {b['variant']} | {b['wall_time']:.1f}s | {b['docs_per_sec']:.0f} | {b['marginal_cost']:.1f}s |\n")

    console.print(f"\n[green]Stage benchmark complete:[/green]")
    console.print(f"  JSON: {json_path}")
    console.print(f"  Markdown: {md_path}")


def _infer_subset_from_path_bench(fpath: Path) -> str:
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


if __name__ == "__main__":
    app()
