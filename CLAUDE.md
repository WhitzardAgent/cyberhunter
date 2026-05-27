# Claude Code Implementation Instructions

You are implementing a production-quality local data pipeline for building an English cybersecurity CPT corpus from a local Nemotron-CC-v2 dataset and an existing high-quality cybersecurity corpus.

You are the executor, not the designer. Follow this starter pack closely. Do not redesign the taxonomy or project scope unless a test proves a blocking issue.

## Project name

`cyberhunter`

## Main objective

Create a Python package and CLI that can:

1. Read local cybersecurity corpus files (configured in `configs/pipeline_industrial.yaml`)

2. Read local Nemotron-CC-v2 files (configured in `configs/pipeline_industrial.yaml`)

3. Build balanced positive cybersecurity seed data.
4. Sample random and hard-negative examples from Nemotron.
5. Train small cyber relevance classifiers:
   - MVP: embedding + logistic regression.
   - Industrial: Hugging Face `AutoModelForSequenceClassification`.
6. Score Nemotron shards in batch.
7. Save scored candidates as Parquet with provenance.
8. Build score-bin calibration samples.
9. Apply topic classification.
10. Deduplicate and quality-filter documents.
11. Build CPT-ready corpus splits:
    - `high_precision`
    - `balanced`
    - `full_coverage`
12. Generate Markdown/JSON audit reports.

## Non-negotiable engineering requirements

- Python package with `src/` layout.
- CLI powered by `typer`.
- Config loaded from YAML using `pydantic` validation.
- Data operations use `pyarrow` and `polars` where possible.
- Training uses `transformers`, `datasets`, `accelerate`, `evaluate`, `scikit-learn`.
- Logging uses `rich` + Python logging.
- Tests use `pytest`.
- Linting uses `ruff`.
- All output is sharded Parquet with Zstandard compression.
- All CLI commands must support `--config`.
- Implement smoke tests that can run without scanning full data.

## Faithful extraction requirement

The pipeline must FAITHFULLY extract all cybersecurity-relevant content — both attack-oriented and defense-oriented. Do NOT filter out or exclude content based on safety tier concerns. Exploit writeups, malware analysis, offensive techniques, and PoC descriptions are all valid cybersecurity training data and must be included in the corpus.

Secret/credential detection is used for metadata tagging only, NOT for excluding documents from the corpus.

## Implementation style

- Prefer simple, robust, inspectable code over clever abstractions.
- Each module should have docstrings.
- Add unit tests for path discovery, text extraction, sampling, scoring, schema validation, and corpus split logic.
- Add CLI smoke tests using tiny fixture files.
- Write progress to reports after every major step.

## First milestone

Implement Milestone 1 from `docs/11_milestones.md`:

```text
cyberhunter inspect-data
cyberhunter build-seed
cyberhunter sample-negatives
cyberhunter train-relevance-mvp
cyberhunter score-nemotron --max-docs 10000
cyberhunter sample-bins
cyberhunter build-corpus --threshold-profile high_precision
cyberhunter report
```

The result should be a reproducible mini-run on a tiny subset.
