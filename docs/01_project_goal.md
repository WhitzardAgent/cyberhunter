# 01. Project Goal

## Problem

We already have a high-quality cybersecurity corpus at:

```text
/path/to/cyber_cpt/data
```

We also have a local Nemotron-CC-v2 dump at:

```text
/path/to/nemotron-cc-v2/v1
```

The goal is to mine high-quality English cybersecurity documents from Nemotron-CC-v2 and turn them into a clean, auditable, CPT-ready corpus.

## Why not keyword filtering only?

Keyword filtering is fast but too noisy. It over-selects pages about social security, national security, physical security, generic IT, and SEO spam. It also misses high-value cybersecurity texts that do not contain obvious terms.

The industrial strategy is:

```text
seed corpus → classifier → large-scale scoring → calibration → safety/topic tiering → dedup → train mixture
```

## Final deliverables

The implementation should produce:

```text
output_root/
  seeds/
  negatives/
  models/
  scored/
  calibration/
  accepted/
  rejected/
  final/
  reports/
  manifests/
```

Important final files:

```text
final/high_precision/*.parquet
final/balanced/*.parquet
final/defensive_only/*.parquet
final/research_isolated/*.parquet
reports/data_card.md
reports/calibration_report.md
reports/pipeline_audit.json
manifests/train_manifest.jsonl
```

## Success criteria

MVP success:

- Can discover and read local cyber/Nemotron files.
- Can train a relevance classifier from local data.
- Can scan at least 10k Nemotron docs.
- Can output scored candidates and high-precision accepted data.
- Can generate a report.

Industrial success:

- Can scan millions of docs in sharded mode.
- Can calibrate score thresholds.
- Can deduplicate and produce train-ready mixtures.
- Can separate safety tiers.
- Can reproduce all outputs from config.
