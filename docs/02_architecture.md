# 02. Architecture

## Pipeline overview

```text
┌──────────────────────────┐
│ Cyber CPT local corpus   │
└─────────────┬────────────┘
              │
              ▼
┌──────────────────────────┐
│ Balanced positive seeds  │
└─────────────┬────────────┘
              │
              ▼
┌──────────────────────────┐       ┌──────────────────────────┐
│ Relevance/topic/safety   │◀──────│ Nemotron negatives       │
│ classifier training      │       │ random + hard negatives  │
└─────────────┬────────────┘       └──────────────────────────┘
              │
              ▼
┌──────────────────────────┐
│ Nemotron shard scanning  │
└─────────────┬────────────┘
              │
              ▼
┌──────────────────────────┐
│ Relevance scoring        │
└─────────────┬────────────┘
              │
              ▼
┌──────────────────────────┐
│ Calibration bin sampling │
└─────────────┬────────────┘
              │
              ▼
┌──────────────────────────┐
│ Topic + safety tiering   │
└─────────────┬────────────┘
              │
              ▼
┌──────────────────────────┐
│ Quality filters + dedup  │
└─────────────┬────────────┘
              │
              ▼
┌──────────────────────────┐
│ CPT-ready corpus splits  │
└──────────────────────────┘
```

## Main modules

| Module | Responsibility |
|---|---|
| `ingest` | Discover local files, stream documents, normalize text records |
| `seeds` | Build positive cyber seed and negative Nemotron seed |
| `filters` | Recall filter, quality filter, language filter, PII/secret filter |
| `classifiers` | Train and run relevance/topic/safety classifiers |
| `scoring` | Batch inference over Nemotron shards |
| `calibration` | Score-bin sampler and calibration reports |
| `dedup` | Exact and near-duplicate removal |
| `mixture` | Build train-ready splits and manifests |
| `reports` | Produce data cards, audit reports, stats |

## Data flow principles

- Raw files are never modified.
- Every output record has provenance.
- Every model has a version string.
- Every threshold comes from config or calibration.
- Every accepted record has `topic` and `safety_tier`.
