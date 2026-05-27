# 06. Nemotron Filtering Pipeline

## Goal

Stream local Nemotron-CC-v2 documents, score them for cybersecurity relevance, classify topic and safety tier, and write accepted candidates.

## Recall filter

Before neural scoring, apply a lightweight recall filter.

A document is a candidate if:

```text
url_match OR high_value_phrase_match OR keyword_count >= min_keyword_count
```

Default:

```yaml
recall:
  enabled: true
  min_keyword_count: 2
```

Recall filter must be configurable. It is acceptable to disable it for small runs.

## Cyber keywords

Use the keyword lists in `configs/taxonomy.yaml`.

Important hard-negative terms:

```text
social security
food security
job security
physical security
national security
financial security
security deposit
security guard
```

These should not automatically reject documents, but they should be used for hard-negative sampling.

## Scoring

CLI:

```bash
cyberhunter score-nemotron \
  --config configs/pipeline_mvp.yaml \
  --model models/cyber_relevance_mvp_v1 \
  --max-docs 10000 \
  --out data/scored/demo.parquet
```

Output schema must include:

```json
{
  "doc_id": "...",
  "url": "...",
  "domain": "...",
  "text": "...",
  "cyber_score": 0.94,
  "recall_reason": ["keyword:cve", "url:/security/"],
  "source_path": "...",
  "source_dataset": "nemotron_cc_v2",
  "pipeline_version": "v1"
}
```

## Batch writing

- Write Parquet shards.
- Use Zstandard compression.
- Default shard size: 50k records.
- Never keep all scored docs in memory.

## Threshold profiles

```yaml
threshold_profiles:
  high_precision:
    cyber_score_min: 0.90
  balanced:
    cyber_score_min: 0.75
  long_tail_candidates:
    cyber_score_min: 0.45
```

These are initial values. They must be updated after calibration.
