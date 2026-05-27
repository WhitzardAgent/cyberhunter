# 10. Validation and Reports

## Data validation

Every stage should validate:

- required fields exist
- text is non-empty
- doc_id is stable
- output row count is non-zero unless expected
- no raw source files are modified

## Reports

### Data card

`reports/data_card.md` should include:

- input paths
- run timestamp
- pipeline version
- classifier versions
- thresholds
- total scanned docs
- accepted docs
- accepted token estimate
- topic distribution
- safety-tier distribution
- top domains
- duplicate removal
- quality filter removals
- known limitations

### Audit JSON

`reports/pipeline_audit.json` should include machine-readable stats.

### Calibration report

`reports/calibration_report.md` should include:

- score-bin precision
- suggested thresholds
- examples of false positives
- examples of false negatives

## Acceptance metrics

MVP:

```text
estimated cyber precision >= 90%
accepted_docs >= 1,000 for demo scan, if data exists
all commands have smoke tests
```

Industrial:

```text
high_precision estimated cyber precision >= 95%
balanced estimated cyber precision >= 85%
T3/T4/T5 leakage into default CPT < 1%
top 100 domains share reported
topic distribution reported
```

## Tests

Required tests:

- config loading
- path discovery with fixtures
- text field inference
- keyword recall
- quality filter
- exact dedup
- threshold profile logic
- schema validation
- CLI smoke tests
