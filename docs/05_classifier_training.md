# 05. Classifier Training Plan

## Classifiers to implement

### 1. Cyber relevance classifier

Binary classifier:

```text
cybersecurity text vs non-cyber web text
```

### 2. Cyber topic classifier

Multi-class classifier:

```text
vulnerability, threat_intelligence, malware_analysis, incident_response,
digital_forensics, secure_coding, application_security, cloud_security,
network_security, identity_access, detection_engineering, security_tools,
exploit_writeup, ctf_training, compliance_policy, cryptography_security,
general_cybersecurity
```

### 3. Safety-tier classifier

Multi-class classifier:

```text
T0_safe_reference
T1_defensive_operations
T2_dual_use_technical
T3_exploit_or_poc
T4_malware_like
T5_sensitive_or_credential
```

## MVP classifier

Implement `train-relevance-mvp` first.

Recommended MVP:

1. Use `sentence-transformers` if available.
2. Encode texts.
3. Train `LogisticRegression(class_weight="balanced")`.
4. Save model with `joblib`.
5. Save metrics JSON and Markdown report.

If `sentence-transformers` is unavailable, implement a fallback using:

```text
TfidfVectorizer + LinearSVC / LogisticRegression
```

## Industrial transformer classifier

Implement `train-relevance-transformer`.

Use Hugging Face `AutoTokenizer` and `AutoModelForSequenceClassification`.

### Training design

- Dataset format: Parquet with `text`, `label`, optional `sample_weight`.
- Text truncation: default 512 tokens.
- Batch size: configurable.
- Evaluation: stratified validation split.
- Metrics: precision, recall, F1, PR-AUC, ROC-AUC.
- Save: model, tokenizer, config, label mapping, metrics.

### Weighted loss

Implement a custom Trainer if needed to support class weights.

### Suggested config

```yaml
training:
  model_name_or_path: microsoft/deberta-v3-small
  max_length: 512
  learning_rate: 2.0e-5
  num_train_epochs: 2
  per_device_train_batch_size: 32
  per_device_eval_batch_size: 64
  gradient_accumulation_steps: 1
  fp16: true
  seed: 42
```

## Seed construction

Positive examples come from local CyberSecurity corpus. Sampling must be balanced by category if category metadata exists. If no category exists, use weak rules to label categories, then sample.

Negative examples come from Nemotron:

- random negatives
- keyword hard negatives
- technical hard negatives

## Output

```text
models/
  cyber_relevance_mvp_v1/
  cyber_relevance_transformer_v1/
  cyber_topic_v1/
  cyber_safety_v1/
```
