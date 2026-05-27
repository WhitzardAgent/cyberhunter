# 11. Implementation Milestones

## Milestone 0 — Repository setup

Deliver:

- `pyproject.toml`
- package skeleton under `src/cyberhunter`
- CLI entrypoint
- config loader
- fixture tests
- README

Commands:

```bash
ruff check .
pytest
cyberhunter --help
```

## Milestone 1 — MVP local run

Deliver:

- `inspect-data`
- `build-seed`
- `sample-negatives`
- `train-relevance-mvp`
- `score-nemotron`
- `sample-bins`
- `build-corpus`
- `report`

Run on 10k Nemotron docs first.

Acceptance:

```text
All commands run from config.
A small high_precision parquet corpus is produced.
A data_card.md report is generated.
```

## Milestone 2 — Industrial classifier

Deliver:

- transformer classifier training
- evaluation metrics
- model saving/loading
- batch inference on GPU
- hard-negative mining

Acceptance:

```text
Transformer classifier can train on local seed/negative data.
Metrics are saved.
Scoring uses batching and does not OOM.
```

## Milestone 3 — Calibration and active learning

Deliver:

- score-bin sampler
- manual label file support
- calibration report
- threshold update suggestions
- hard-negative export

Acceptance:

```text
Calibration report estimates precision by bin.
Suggested thresholds are written to YAML or Markdown.
```

## Milestone 4 — Topic and safety tiering

Deliver:

- weak-rule topic labeling
- trainable topic classifier
- rule-first safety tiering
- optional safety classifier
- defensive-only and research-isolated splits

Acceptance:

```text
No T3/T4/T5 records enter default high_precision or balanced CPT.
```

## Milestone 5 — Dedup and quality filtering

Deliver:

- exact text dedup
- URL canonicalization
- optional MinHash near-dedup
- topic-specific quality filter overrides

Acceptance:

```text
Dedup report shows removed records and clusters.
Quality filter report is included in data card.
```

## Milestone 6 — Full sharded scanning

Deliver:

- resumeable shard scanning
- manifest files
- progress logs
- failure recovery
- aggregate report

Acceptance:

```text
Can process many local Nemotron files without manual intervention.
Can resume from partial run.
```

## Milestone 7 — CPT-ready release

Deliver:

- `final/high_precision`
- `final/balanced`
- `final/defensive_only`
- `final/research_isolated`
- `manifests/train_manifest.jsonl`
- `reports/data_card.md`
- `reports/pipeline_audit.json`

Acceptance:

```text
Training mixture is documented.
All records retain provenance.
Default CPT excludes high-risk tiers.
```
