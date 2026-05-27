# CyberHunter

Industrial pipeline for mining English cybersecurity CPT (Continued Pre-Training) data from local Nemotron-CC-v2 using an existing high-quality cyber corpus as seed.

## What It Does

CyberHunter builds a production-quality CPT corpus from unstructured web data:

```
Existing cybersecurity corpus (60+ sources)
  → balanced positive seed
  → Nemotron random + hard negatives
  → train cyber relevance classifier (TF-IDF + LogReg)
  → scan 88B Nemotron-CC-v2 documents
  → two-stage filtering: cyber relevance + CPT-worthiness
  → 6-way corpus split with provenance
  → CPT-ready English cybersecurity corpus
```

## Pipeline Overview

```
┌──────────────┐     ┌──────────────┐     ┌───────────────────┐
│  inspect-data │ ──→ │  build-seed  │ ──→ │  sample-negatives │
└──────────────┘     └──────────────┘     └───────────────────┘
                                                   │
                                                   ▼
┌──────────────┐     ┌──────────────┐     ┌───────────────────┐
│ score-nemotron│ ←── │train-relevance│ ←── │  gold calibration │
└──────────────┘     └──────────────┘     └───────────────────┘
       │
       ▼
┌──────────────────┐     ┌──────────────────┐     ┌──────────────┐
│ build-cpt-worthy │ ──→ │ build-final-corpus│ ──→ │   report     │
│   review-set     │     │   (6-way split)   │     │              │
└──────────────────┘     └──────────────────┘     └──────────────┘
```

## Two-Stage Filtering

### Stage 1: Cyber Relevance (TF-IDF + Logistic Regression)

Classifies whether a document is cybersecurity-related. Trained on balanced positive seed + Nemotron negatives.

- **v2 model**: PR-AUC 0.891, ROC-AUC 0.985
- **At threshold 0.93**: 82.3% precision
- **Pipeline**: recall keyword filter → lexical pre-rank → sklearn classifier

### Stage 2: CPT-Worthiness (Rules + Optional Sklearn Ensemble)

Filters for **technical depth** — whether a cyber-relevant document has sufficient depth for CPT, separate from topic relevance.

- **Rule-based MVP**: 50+ positive signals (CVE references, exploit analysis, detection rules) and 20+ negative signals (consumer tips, marketing CTAs, VPN promos)
- **Sklearn ensemble**: TF-IDF + LogReg (PR-AUC 0.757, 77.9% precision at threshold 0.7)
- **Ensemble weighting**: sklearn 70% + rules 30% (85%/15% at extreme scores)

## 6-Way Corpus Split

| Split | Criteria | Use Case |
|-------|----------|----------|
| `technical_high_precision_cpt` | cyber_score >= 0.93, CPT-worthy >= 0.75, technical topic | Core CPT training data |
| `balanced_technical_cpt` | cyber_score >= 0.85, CPT-worthy >= 0.60 | Broader CPT coverage |
| `general_cyber_awareness` | cyber_score high, CPT-worthy low/medium | Downweighted supplementary |
| `review_candidates` | Uncertain CPT-worthy, near boundary | Human review queue |
| `hard_negatives` | Recall/lexical matched, low cyber or CPT-worthy | Training negatives |
| `rejected` | Non-cyber, low quality, spam | Discarded |

## Profiling

Built-in profiling system identifies real bottlenecks:

```bash
cyberhunter score-nemotron --profile --profile-run-label my_run

cyberhunter benchmark-pipeline-stages --sample-docs 100000
```

Key findings from profiling (1M docs, 44 workers):
- **Recall filtering**: 92.6% of cumulative worker time (but parallelizes well)
- **CPT-worthiness rules**: +55.2s marginal cost in single-thread
- **Wall-clock throughput**: ~24K docs/s with CPT-worthy, ~49K without
- **Full 88B dataset estimate**: 2.3-2.8 days with 44 workers

## Installation

```bash
pip install -e .

# With ML dependencies (transformers, torch):
pip install -e ".[ml]"

# With dedup support:
pip install -e ".[dedup]"

# Development:
pip install -e ".[dev]"
```

## Configuration

Pipeline is configured via YAML:

```bash
cyberhunter --config configs/pipeline_industrial.yaml <command>
```

Key config paths (edit `configs/pipeline_industrial.yaml`):

```yaml
paths:
  cyber_cpt_data_root: /path/to/cyber_cpt/data
  nemotron_v1_root: /path/to/nemotron-cc-v2/v1
  output_root: /path/to/output

runtime:
  scoring_backend: file_parallel_sklearn
  max_chars_per_doc: 3000
  num_workers: 44
```

## CLI Commands

### Core Pipeline

```bash
# Data inspection
cyberhunter inspect-data --config configs/pipeline_industrial.yaml

# Seed and training data
cyberhunter build-seed --config configs/pipeline_industrial.yaml
cyberhunter sample-negatives --config configs/pipeline_industrial.yaml

# Classifier training
cyberhunter train-relevance-mvp --config configs/pipeline_industrial.yaml
cyberhunter train-relevance-v2 --config configs/pipeline_industrial.yaml

# Scoring
cyberhunter score-nemotron --config configs/pipeline_industrial.yaml \
  --model-version v2 --max-docs 1000000 --num-workers 44 \
  --enable-cpt-worthy-filter

# Gold calibration
cyberhunter build-gold-review-set --config configs/pipeline_industrial.yaml
cyberhunter label-gold-review-set --config configs/pipeline_industrial.yaml
cyberhunter import-gold-labels --config configs/pipeline_industrial.yaml
cyberhunter write-gold-thresholds --config configs/pipeline_industrial.yaml

# CPT-worthiness
cyberhunter train-cpt-worthy --config configs/pipeline_industrial.yaml
cyberhunter build-cpt-worthy-review-set --config configs/pipeline_industrial.yaml
cyberhunter backfill-cpt-scores --config configs/pipeline_industrial.yaml

# Corpus building
cyberhunter build-final-corpus --config configs/pipeline_industrial.yaml

# Reports
cyberhunter report --config configs/pipeline_industrial.yaml
cyberhunter cpt-worthy-report --config configs/pipeline_industrial.yaml
cyberhunter production-extraction-report --config configs/pipeline_industrial.yaml
```

### Profiling

```bash
# Profile a scoring run
cyberhunter score-nemotron --config configs/pipeline_industrial.yaml \
  --model-version v2 --max-docs 1000000 --num-workers 44 \
  --profile --profile-run-label profile_1m

# Benchmark individual pipeline stages
cyberhunter benchmark-pipeline-stages \
  --config configs/pipeline_industrial.yaml \
  --model-version v2 --sample-docs 100000

# Full batch pipeline with profiling
cyberhunter run-batch --config configs/pipeline_industrial.yaml \
  --max-docs 1000000 --num-workers 44 --profile
```

### One-Command Pipeline

```bash
# End-to-end MVP run (small subset)
cyberhunter run-mvp --config configs/pipeline_industrial.yaml --max-docs 100000

# Batch scoring with existing classifier
cyberhunter run-batch --config configs/pipeline_industrial.yaml --max-docs 1000000
```

## Architecture

```
src/cyberhunter/
├── cli.py                    # Typer CLI with all commands
├── config.py                 # Pydantic YAML config
├── schemas.py                # Data schemas (NormalizedDocument, etc.)
│
├── classifiers/
│   ├── topic_rules.py        # Rule-based topic classification
│   ├── cpt_worthiness.py     # CPT-worthy scoring (rules + sklearn ensemble)
│   ├── train_cpt_worthy.py   # CPT-worthy classifier training
│   └── predict_relevance.py  # Cyber relevance prediction
│
├── filters/
│   ├── recall_filter.py      # Keyword recall + lexical pre-rank
│   └── pii_secret_filter.py  # Secret/credential detection
│
├── scoring/
│   ├── file_parallel.py      # File-parallel scoring backend (primary)
│   └── add_cpt_scores.py     # Backfill CPT-worthy scores to existing shards
│
├── active_learning/
│   ├── corpus_builder.py     # 6-way corpus split logic
│   ├── cpt_review_builder.py # CPT-worthy review set construction
│   ├── gold_calibration.py   # Gold label calibration
│   └── gold_labels.py        # Gold label management
│
├── ingest/
│   ├── cyber_seed_loader.py  # Positive seed loading with quality filters
│   ├── nemotron_reader.py    # Nemotron-CC-v2 streaming reader
│   └── shard_writer.py       # Parquet shard writer with Zstandard
│
├── profiling/
│   ├── timers.py             # StageTimer context manager
│   ├── worker_profile.py     # WorkerProfile / PipelineProfile dataclasses
│   ├── aggregate.py          # Aggregation + percentile computation
│   └── report.py             # JSON + Markdown report generation
│
├── reports/
│   ├── cpt_worthy_report.py  # CPT-worthiness evaluation report
│   ├── batch_report.py       # Batch extraction report
│   └── classifier_report.py  # Classifier metrics report
│
└── utils/
    ├── hashing.py             # SHA-256 + doc_id generation
    ├── domains.py             # URL domain extraction
    ├── files.py               # File discovery
    └── text.py                # Text normalization utilities
```

## Data Format

All output is sharded Parquet with Zstandard compression. Each scored document contains:

| Field | Type | Description |
|-------|------|-------------|
| `doc_id` | string | Unique document identifier |
| `cyber_score` | float | Cyber relevance probability [0, 1] |
| `cpt_worthy_score` | float | CPT-worthiness score [0, 1] |
| `cpt_worthy_label` | string | high / medium / low / reject |
| `topic` | string | Topic classification |
| `lexical_score` | int | Lexical cyber keyword score |
| `source_subset` | string | Nemotron subset (organic_cc, diverse_qa, etc.) |
| `text` | string | Full document text |
| `secret_flags` | list | Detected secrets/credentials (metadata only) |

## Testing

```bash
pytest tests/ -q
```

## Key Design Decisions

1. **File-parallel scoring**: Each worker reads a complete parquet file independently, avoiding shared-memory bottlenecks
2. **Two-stage filtering**: Cyber relevance is necessary but not sufficient — CPT-worthiness ensures technical depth
3. **Stratified file sampling**: Interleaves across Nemotron subset directories to prevent Diverse-QA bias
4. **Main-process shard writing**: Workers return records; main process batches into properly-sized 100K-doc shards
5. **Cumulative vs wall-clock time**: Profiling explicitly distinguishes these — recall filtering dominates cumulative worker time but parallelizes well

## Project Structure

```
cyberhunter/
├── src/cyberhunter/     # Python package
├── tests/               # pytest tests
├── configs/             # YAML pipeline configs
├── docs/                # Design documents (00-11)
├── reports/             # Generated profiling and milestone reports
└── pyproject.toml       # Package configuration
```

## License

Internal research tool. All rights reserved.
