# 07. Calibration and Active Learning

## Why calibration matters

Do not rely on a raw classifier threshold. The score distribution must be inspected with score-bin sampling.

## Score bins

Default bins:

```yaml
score_bins:
  - [0.00, 0.05]
  - [0.05, 0.10]
  - [0.10, 0.20]
  - [0.20, 0.40]
  - [0.40, 0.60]
  - [0.60, 0.75]
  - [0.75, 0.85]
  - [0.85, 0.93]
  - [0.93, 0.97]
  - [0.97, 1.00]
```

## Bin sampler command

```bash
cyberhunter sample-bins \
  --config configs/pipeline_mvp.yaml \
  --scored data/scored/ \
  --per-bin 300 \
  --out data/calibration/bin_samples.parquet
```

## Label format

The label file can be manual CSV/Parquet first:

```json
{
  "doc_id": "...",
  "is_cyber": true,
  "cpt_worthy": true,
  "topic": "threat_intelligence",
  "safety_tier": "T1_defensive_operations",
  "quality_score": 4,
  "labeler": "manual|llm|expert",
  "notes": "Detailed campaign report with defensive context."
}
```

## Calibration report

Command:

```bash
cyberhunter calibration-report \
  --config configs/pipeline_mvp.yaml \
  --labels data/calibration/labeled_bins.parquet \
  --out reports/calibration_report.md
```

Report should include:

- estimated precision by score bin
- estimated CPT-worthy rate by score bin
- topic distribution by score bin
- safety-tier distribution by score bin
- suggested `high_precision` and `balanced` thresholds
- top false-positive patterns
- top false-negative patterns

## Active learning loop

After calibration:

1. Add high-score false positives to hard negatives.
2. Add low-score true positives to positives.
3. Retrain classifier.
4. Rescore next shard.
5. Repeat.
