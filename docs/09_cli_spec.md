# 09. CLI Specification

Package entrypoint:

```bash
cyberhunter
```

## Commands

### inspect-data

```bash
cyberhunter inspect-data --config configs/paths.yaml
```

### build-seed

```bash
cyberhunter build-seed \
  --config configs/pipeline_mvp.yaml \
  --out data/seeds/cyber_positive_seed.parquet \
  --max-docs 100000
```

### sample-negatives

```bash
cyberhunter sample-negatives \
  --config configs/pipeline_mvp.yaml \
  --out data/seeds/nemotron_negatives.parquet \
  --n-random 200000 \
  --n-hard 100000
```

### train-relevance-mvp

```bash
cyberhunter train-relevance-mvp \
  --config configs/classifier.yaml \
  --positive data/seeds/cyber_positive_seed.parquet \
  --negative data/seeds/nemotron_negatives.parquet \
  --out models/cyber_relevance_mvp_v1
```

### train-relevance-transformer

```bash
cyberhunter train-relevance-transformer \
  --config configs/classifier.yaml \
  --train data/train/relevance_train.parquet \
  --out models/cyber_relevance_transformer_v1
```

### score-nemotron

```bash
cyberhunter score-nemotron \
  --config configs/pipeline_mvp.yaml \
  --model models/cyber_relevance_mvp_v1 \
  --out data/scored/ \
  --max-docs 10000
```

### sample-bins

```bash
cyberhunter sample-bins \
  --config configs/pipeline_mvp.yaml \
  --scored data/scored/ \
  --out data/calibration/bin_samples.parquet \
  --per-bin 300
```

### calibration-report

```bash
cyberhunter calibration-report \
  --config configs/pipeline_mvp.yaml \
  --labels data/calibration/labeled_bins.parquet \
  --out reports/calibration_report.md
```

### dedup

```bash
cyberhunter dedup \
  --config configs/pipeline_mvp.yaml \
  --input data/accepted/high_precision/ \
  --out data/deduped/high_precision/
```

### build-corpus

```bash
cyberhunter build-corpus \
  --config configs/pipeline_mvp.yaml \
  --scored data/scored/ \
  --threshold-profile high_precision \
  --out data/final/high_precision/
```

### report

```bash
cyberhunter report \
  --config configs/pipeline_mvp.yaml \
  --final data/final/high_precision/ \
  --out reports/data_card.md
```
