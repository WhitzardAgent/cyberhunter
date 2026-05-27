# cyberhunter Milestone 5B/5C Task Brief

**Task type:** Claude Code execution brief  
**Project:** `cyberhunter`  
**Purpose:** Targeted Python optimization + storage-budgeted, code-aware full Nemotron-CC-v2 extraction  
**Machine:** 55 CPU cores + 500GB RAM  
**Output budget:** default 8TB, hard cap 10TB  
**Status:** Continue from the completed profiling milestone

---

## 0. Executive Instruction

You are Claude Code acting as the implementation engineer for the project `cyberhunter`.

This task continues from the profiling milestone. The profiling result showed that full Nemotron-CC-v2 extraction is computationally feasible, but output storage and corpus quality must be controlled carefully.

The goal of this milestone is to:

1. Optimize the current Python pipeline only where profiling shows bottlenecks.
2. Add storage-budgeted output so full extraction does not accidentally write many TB of low-value text.
3. Add code-aware detection and splitting, because cybersecurity documents containing code, commands, logs, rules, configs, patches, or exploit/analysis snippets are often more technical and more useful for GPT-style cybersecurity model training.
4. Run 1M and 10M regression checks.
5. If the regressions look sane, start the full Nemotron-CC-v2 production extraction.

Do **not** rename the project.  
Do **not** rewrite the project in Rust.  
Do **not** introduce a major new architecture.  
Do **not** lower data-quality thresholds just to produce more data.  
Do **not** try to fill the storage budget with low-quality content.

---

## 1. Project Identity

- Project name: `cyberhunter`
- Python package: `cyberhunter`
- CLI command: `cyberhunter`
- Main purpose: Mine, filter, classify, score, split, and package high-value cybersecurity training data from Nemotron-CC-v2.

Important local paths:

```text
Local Nemotron-CC-v2:
  /inspire/dataset/nemotron-cc-v2/v1

cyberhunter output root:
  /inspire/qb-ilm/project/control-technology/25015/cyber_data/cyberhunter

Existing high-quality cybersecurity seed corpus:
  /inspire/qb-ilm/project/control-technology/25015/cyber_data/cyber_cpt/data
```

---

## 2. Machine Resources and Runtime Policy

Available machine resources:

```text
CPU cores: 55
RAM: 500GB
```

Runtime policy:

- Use up to 44 worker processes by default.
- Leave 8–12 CPU cores free for OS, filesystem, compression, monitoring, and background tasks.
- Do not require GPU.
- The machine can run long batch jobs.

---

## 3. Profiling-Based Current Understanding

The profiling milestone found:

- Full Nemotron-CC-v2 scale is estimated at roughly **8.82B documents** across **8,971 parquet files**.
- Current full run estimate with 44 workers:
  - ideal balanced case: roughly **56 hours**
  - with load imbalance: roughly **67 hours**
- This **2.3–2.8 day** runtime is acceptable.
- I/O is not the bottleneck.
- sklearn scoring is not the bottleneck.
- Parquet writing is not the bottleneck.
- Primary bottleneck: `recall_filter`, around **92.6% cumulative worker time**.
- Secondary bottleneck: CPT-worthiness rule-based scoring.
- Worker imbalance exists but is manageable.
- A full rewrite in another language is not justified.

Key engineering conclusion:

```text
2.8 days of compute is acceptable.
15TB of uncontrolled output is not acceptable.
```

---

## 4. Data-Quality Understanding

Current data-quality understanding:

- v2 classifier exists and is much better than v1 for Nemotron-native candidate discovery.
- v2 high-score candidates contain real cybersecurity material.
- `cyber_score` alone is not enough for final CPT selection.
- CPT-worthiness filtering must be used.
- Code-aware signals must be added because code-rich technical cyber documents are more valuable.
- Success should be measured by:
  - high-quality technical token count,
  - topic diversity,
  - code-rich technical coverage,
  - CPT-worthy ratio,
  - storage efficiency,
  not by filling a TB quota.

Do not try to fill disk space with low-value security awareness, generic cyber tips, marketing pages, product pages, or generic “protect your business” content.

---

## 5. Milestone Name

```text
Milestone 5B/5C:
Targeted Python Optimization + Storage-Budgeted Code-Aware Full Production Extraction
```

---

## 6. Primary Goals

1. Optimize `recall_check` without changing recall semantics.
2. Optimize CPT-worthiness rule scoring without changing scoring semantics.
3. Add code-aware document detection.
4. Use code-aware signals in CPT-worthiness scoring and split design.
5. Implement storage-budgeted output with default 8TB budget and 10TB hard cap.
6. Ensure full text is stored only for high-value splits.
7. Store pointer/preview metadata for review candidates, hard negatives, and rejected rows.
8. Run 1M and 10M regression checks.
9. If regressions are sane, start full Nemotron-CC-v2 production extraction.
10. Produce final reports, storage estimates, and resume/recovery instructions.

---

## 7. Non-Goals

Do **not** do the following in this milestone:

- Do not rewrite the pipeline in Rust.
- Do not introduce a major distributed framework.
- Do not require online downloads.
- Do not require GPU.
- Do not change classifier thresholds unless required by existing config.
- Do not change recall semantics.
- Do not change CPT-worthiness semantics except to add explicitly documented code-aware boost.
- Do not store full text for all rejected/review/hard-negative rows.
- Do not run full production extraction before 1M and 10M regression checks pass.
- Do not fill 8TB with low-quality content.

---

## 8. Part A — Targeted Optimization: `recall_check`

### 8.1 Current Bottleneck

Profiling showed `recall_check` dominates cumulative worker time.

### 8.2 Objective

Optimize `recall_check` while preserving current behavior.

### 8.3 Requirements

Preserve:

- recall semantics,
- high-value phrase exceptions,
- `min_keyword_count` behavior,
- negative/false-positive phrase behavior if present,
- `recall_reason`,
- `lexical_cyber_score` behavior if currently linked,
- diagnostic counters.

### 8.4 Implementation Requirements

1. Precompile all regex patterns at import or worker initialization time.
2. Split rules into:
   - `high_value_phrases`
   - `exact_keywords`
   - `phrase_keywords`
   - `regex_keywords`
   - `negative_false_positive_phrases`
3. Normalize/lowercase each document only once.
4. Avoid repeated `.lower()` calls inside loops.
5. Use grouped regex alternation where safe.
6. Use set/intersection matching for exact token terms where possible.
7. Short-circuit when recall decision is already satisfied.
8. Keep diagnostic counters:
   - `matched_high_value`
   - `matched_keyword_count`
   - `matched_negative_terms`
   - `recall_reason`
   - `lexical_cyber_score`

### 8.5 CLI Command

Add command:

```bash
cyberhunter benchmark-recall-filter
```

Example:

```bash
cyberhunter benchmark-recall-filter \
  --config configs/pipeline_industrial.yaml \
  --sample-docs 100000 \
  --num-workers 44 \
  --run-name recall_opt_100k
```

### 8.6 Benchmark Report

Generate:

```text
reports/recall_optimization_report.md
```

The report must include:

- old implementation docs/sec if available,
- new implementation docs/sec,
- recall rate,
- matched reason distribution,
- mismatch rate against old `recall_check` on 10k documents,
- mismatch examples if any.

### 8.7 Acceptance Criteria

- Mismatch rate between old and optimized recall decisions must be `<= 0.1%`.
- Any mismatch examples must be written to:

```text
reports/recall_mismatch_examples.parquet
```

- If mismatch is higher, keep old logic as fallback and report the issue.

---

## 9. Part B — Targeted Optimization: CPT-Worthiness Scoring

### 9.1 Current Bottleneck

CPT-worthiness rule-based scoring is the secondary bottleneck.

### 9.2 Objective

Optimize CPT-worthiness scoring while preserving semantics.

### 9.3 Requirements

Preserve:

- `cpt_worthy_score`,
- `cpt_worthy_label`,
- `cpt_worthy_reasons`,
- existing final split behavior,
- current rule semantics as much as possible.

### 9.4 Implementation Requirements

1. Precompile all CPT-worthiness patterns.
2. Group positive patterns:
   - `vulnerability_analysis`
   - `malware_analysis`
   - `exploit_analysis`
   - `threat_intelligence`
   - `incident_response`
   - `detection_engineering`
   - `digital_forensics`
   - `secure_coding`
   - `security_tools`
   - `cloud_security`
   - `application_security`
3. Group negative patterns:
   - `awareness_tips`
   - `marketing`
   - `consumer_advice`
   - `privacy_policy`
   - `generic_business_tips`
   - `product_promo`
   - `event_announcement`
   - `shallow_definition`
4. Use combined regex per group where safe.
5. Short-circuit within each group if scoring only needs group-level match.
6. Normalize/lowercase text once and reuse it.
7. Return:
   - `cpt_worthy_score`
   - `cpt_worthy_label`
   - `cpt_worthy_reasons`
   - `positive_groups_matched`
   - `negative_groups_matched`

### 9.5 CLI Command

Add command:

```bash
cyberhunter benchmark-cpt-worthiness
```

Example:

```bash
cyberhunter benchmark-cpt-worthiness \
  --config configs/pipeline_industrial.yaml \
  --sample-docs 100000 \
  --run-name cpt_worthy_opt_100k
```

### 9.6 Benchmark Report

Generate:

```text
reports/cpt_worthiness_optimization_report.md
```

The report must include:

- docs/sec,
- old vs new score correlation if old scorer is available,
- label agreement,
- score distribution agreement,
- top mismatch examples,
- positive/negative group distribution.

### 9.7 Acceptance Criteria

- Label agreement with old scorer should be `>= 99%` if old scorer exists.
- If exact agreement is not possible, report differences and keep old scorer as fallback.

---

## 10. Part C — Code-Aware Detection and Splitting

### 10.1 Rationale

Cybersecurity documents containing code, commands, configs, detection rules, stack traces, logs, patches, or exploit/analysis snippets are often more technical and more valuable for training a GPT-style cybersecurity model.

The pipeline must distinguish documents with code from documents without code.

### 10.2 Module

Implement:

```text
src/cyberhunter/features/code_detection.py
```

### 10.3 Code/Technical Content Types to Detect

Detect the following:

#### 1. `programming_code`

Examples:

- Python
- C/C++
- JavaScript/TypeScript
- Java
- Go
- Rust
- PHP
- Ruby
- Shell/Bash
- PowerShell
- SQL

#### 2. `command_line`

Examples:

- CLI commands
- Linux commands
- Windows commands
- PowerShell commands
- tool invocations such as:
  - `nmap`
  - `curl`
  - `wget`
  - `openssl`
  - `git`
  - `docker`
  - `kubectl`
  - `metasploit`
  - `sqlmap`
  - `yara`
  - `sigma`
  - `snort`
  - `suricata`
  - `tcpdump`
  - `tshark`
  - `volatility`
  - `strings`
  - `objdump`
  - `gdb`

#### 3. `security_rules`

Examples:

- YARA rules
- Sigma rules
- Snort rules
- Suricata rules
- Wazuh/OSSEC rules
- Splunk SPL
- KQL
- EQL
- YQL
- Lucene queries

#### 4. `configuration`

Examples:

- YAML
- JSON
- TOML
- INI
- nginx/apache config
- firewall rules
- iptables/nftables
- cloud IAM policy snippets
- Kubernetes manifests
- Dockerfiles

#### 5. `logs_and_iocs`

Examples:

- log lines
- stack traces
- IP/domain/hash/URL IoCs
- Windows Event IDs
- Sysmon logs
- HTTP request/response snippets
- PCAP/tcpdump-like output

#### 6. `patch_or_diff`

Examples:

- git diff
- unified diff
- patch hunks
- CVE patch snippets

#### 7. `exploit_or_poc_code`

Examples:

- exploit script
- payload generation code
- shellcode-like content
- PoC snippets
- exploit commands

### 10.4 False Positive Control

Do not classify a document as code only because it contains one IP address, one hash, or one command word.

Require:

- multiple weak indicators, or
- one strong indicator, such as a YARA rule, patch hunk, code block, or structured command sequence.

Avoid false positives from ordinary prose.

### 10.5 Output Fields

Add these fields to scored outputs and final corpus rows:

```json
{
  "has_code": true,
  "code_score": 0.82,
  "code_types": ["command_line", "security_rules", "logs_and_iocs"],
  "code_line_count_est": 34,
  "code_block_count_est": 2,
  "command_count_est": 8,
  "ioc_count_est": 12,
  "code_detection_reasons": [
    "matched_nmap_command",
    "matched_yara_rule",
    "multiple_sha256_iocs"
  ]
}
```

Required fields:

- `has_code`
- `code_score`
- `code_types`
- `code_line_count_est`
- `code_block_count_est`
- `command_count_est`
- `ioc_count_est`
- `code_detection_reasons`

---

## 11. Part D — Code-Aware CPT-Worthiness Boost

### 11.1 Requirement

Update CPT-worthiness scoring to use code-aware signals.

### 11.2 Positive Boost

If:

```text
has_code = true
AND topic is technical
AND cyber context exists
```

then boost `cpt_worthy_score`.

Strong boost for:

- `security_rules`
- `patch_or_diff`
- `logs_and_iocs`
- `command_line` with security tools
- `exploit_or_poc_code`
- secure coding examples
- vulnerability patch snippets

Moderate boost for:

- configuration
- stack traces
- API/security config examples
- cloud IAM/Kubernetes security policies

Do not blindly boost:

- tiny code snippets,
- single command mentions,
- generic install commands,
- generic JSON snippets unrelated to security.

### 11.3 Config

Add:

```yaml
code_aware_scoring:
  enabled: true
  boost_cpt_worthiness: true
  min_code_score_for_boost: 0.35
  strong_code_score: 0.70
  max_boost: 0.15
  require_cyber_context: true
```

---

## 12. Part E — Storage-Budgeted Output

### 12.1 Storage Context

Available disk space is around 75TB.

Do not attempt to fill all available disk.

Default production budget:

```text
storage budget: 8TB
hard cap: 10TB
```

Realistic expectation:

- high-value output may be 1–4TB,
- 8TB is a budget cap,
- 10TB is a hard cap,
- do not lower quality to fill the budget.

### 12.2 Config

Add config section:

```yaml
storage_budget:
  enabled: true
  total_budget_tb: 8
  hard_cap_tb: 10
  compression: zstd
  parquet_compression_level: 6

  split_budgets_tb:
    technical_high_precision_cpt_code: 2.0
    technical_high_precision_cpt_text: 1.0
    balanced_technical_cpt_code: 1.5
    balanced_technical_cpt_text: 0.5
    general_cyber_awareness: 0.3
    code_review_candidates: 0.5
    review_candidates: 0.5
    code_hard_negatives: 0.3
    hard_negatives: 0.2
    raw_scored_metadata: 0.5
    reports_manifests_indexes: 0.2
    temp_buffer: 0.5

  full_text_policy:
    technical_high_precision_cpt_code: true
    technical_high_precision_cpt_text: true
    balanced_technical_cpt_code: true
    balanced_technical_cpt_text: true
    general_cyber_awareness: sampled
    code_review_candidates: preview_pointer
    review_candidates: preview_pointer
    code_hard_negatives: preview_pointer
    hard_negatives: preview_pointer
    rejected: stats_only

  preview_chars:
    general_cyber_awareness: 1200
    code_review_candidates: 2000
    review_candidates: 1600
    code_hard_negatives: 1200
    hard_negatives: 800
    rejected: 300

  max_text_chars:
    technical_high_precision_cpt_code: 32000
    technical_high_precision_cpt_text: 24000
    balanced_technical_cpt_code: 24000
    balanced_technical_cpt_text: 16000
    general_cyber_awareness: 8000

  store_source_reference: true
  store_row_position: true
  store_text_sha256: true
  store_full_text_override: false

  budget_action_when_full:
    technical_high_precision_cpt_code: keep_best_replace_worse
    technical_high_precision_cpt_text: keep_best_replace_worse
    balanced_technical_cpt_code: keep_best_replace_worse
    balanced_technical_cpt_text: keep_best_replace_worse
    general_cyber_awareness: pointer_only
    code_review_candidates: pointer_only
    review_candidates: pointer_only
    code_hard_negatives: pointer_only
    hard_negatives: pointer_only
    rejected: stats_only
```

### 12.3 Critical Rule

The pipeline must never write full text for all scored/rejected/review rows unless an explicit CLI override is passed.

Default production run must be storage-budgeted.

---

## 13. Part F — Output Modes

Implement four output modes.

### 13.1 `full_text`

Used for:

- `technical_high_precision_cpt_code`
- `technical_high_precision_cpt_text`
- `balanced_technical_cpt_code`
- `balanced_technical_cpt_text`
- sampled `general_cyber_awareness`

Fields:

- `text`
- `doc_id`
- `source_path`
- `source_subset`
- `row_group` / `row_index` if available
- `text_sha256`
- `cyber_score`
- `cpt_worthy_score`
- `cpt_worthy_label`
- `has_code`
- `code_score`
- `code_types`
- `topic`
- `split`
- provenance fields

### 13.2 `preview_pointer`

Used for:

- `code_review_candidates`
- `review_candidates`
- `code_hard_negatives`
- `hard_negatives`
- overflow `general_cyber_awareness`

Fields:

- `text_preview`
- `doc_id`
- `source_path`
- `source_subset`
- `row_group` / `row_index` if available
- `text_sha256`
- `cyber_score`
- `cpt_worthy_score`
- `has_code`
- `code_score`
- `code_types`
- `topic`
- `split`
- no full text

### 13.3 `pointer_only`

Used for large low-value candidate pools if needed.

Fields:

- `doc_id`
- `source_path`
- `source_subset`
- `row_group` / `row_index` if available
- `text_sha256`
- scores
- labels
- no text except optional tiny preview

### 13.4 `stats_only`

Used for rejected by default.

Behavior:

- Do not store per-document rejected rows by default.
- Store aggregate counts and small samples only.

---

## 14. Part G — Provenance and Restore

### 14.1 Provenance Requirement

Every non-full-text row must have enough provenance for reconstruction.

Required fields:

- `doc_id`
- `source_dataset`
- `source_path`
- `source_subset`
- `file_index` if available
- `row_group` if available
- `row_index_in_file` or `row_index_in_row_group`
- `text_sha256`
- `char_count`
- `token_count_est`
- `text_preview`
- `cyber_score`
- `cpt_worthy_score`
- `cpt_worthy_label`
- `has_code`
- `code_score`
- `code_types`
- `topic`
- `split`
- `pipeline_version`

### 14.2 Restore Command

Implement:

```bash
cyberhunter restore-text
```

Example:

```bash
cyberhunter restore-text \
  --input data/final/review_candidates/pointers.parquet \
  --doc-ids doc_ids.txt \
  --output restored_text.parquet
```

Requirements:

- `restore-text` works on toy fixtures.
- If current reader does not track row index, update the reader to record row position during scanning.
- If exact row restore is not possible for some source files, report this clearly and preserve enough fallback provenance.

---

## 15. Part H — Storage Modules

Create:

```text
src/cyberhunter/storage/
  __init__.py
  budget.py
  budgeted_writer.py
  size_estimator.py
  restore.py
```

### 15.1 `BudgetManager`

Responsibilities:

- track bytes written per split,
- track total bytes written,
- estimate compressed size before writing if possible,
- enforce split budgets,
- enforce hard cap,
- support warning threshold,
- record rows demoted due to budget.

### 15.2 `BudgetedShardWriter`

Responsibilities:

- write parquet shards per split,
- support `full_text`, `preview_pointer`, `pointer_only`, and `stats_only` modes,
- write temp files then atomic rename,
- rotate shards by size and row count,
- record actual file sizes,
- update `BudgetManager` after each shard.

### 15.3 `SizeEstimator`

Responsibilities:

- estimate row size from sample,
- estimate projected final output size,
- estimate storage saved vs full-text-everywhere,
- warn early if projected output exceeds budget.

---

## 16. Part I — Code-Aware Split Definitions

Final splits must distinguish code-rich and non-code documents.

### 16.1 `technical_high_precision_cpt_code`

Criteria:

- high `cyber_score`
- high `cpt_worthy_score`
- `has_code = true`
- technical topic
- full text stored
- highest training priority

### 16.2 `technical_high_precision_cpt_text`

Criteria:

- high `cyber_score`
- high `cpt_worthy_score`
- `has_code = false`
- technical topic
- full text stored

### 16.3 `balanced_technical_cpt_code`

Criteria:

- medium/high `cyber_score`
- medium/high `cpt_worthy_score`
- `has_code = true`
- full text stored within budget

### 16.4 `balanced_technical_cpt_text`

Criteria:

- same as balanced technical,
- `has_code = false`

### 16.5 `general_cyber_awareness`

Criteria:

- cyber-related but low technical depth,
- awareness/business/consumer security,
- sampled full text only,
- strict budget cap.

### 16.6 `code_review_candidates`

Criteria:

- `has_code = true`
- borderline cyber score or CPT-worthiness score
- preview pointer or sampled full text
- useful for later active learning.

### 16.7 `review_candidates`

Criteria:

- uncertain score,
- uncertain cpt_worthiness,
- no strong code signal.

### 16.8 `code_hard_negatives`

Criteria:

- `has_code = true`
- not cyber or not CPT-worthy
- preview pointer
- useful for training better classifiers.

### 16.9 `hard_negatives`

Criteria:

- recall matched,
- low cyber or low CPT-worthiness,
- no strong code signal.

### 16.10 `rejected`

Criteria:

- low value,
- aggregate stats only by default.

---

## 17. Part J — Topic Quota and Quality-Aware Retention

If a full-text split approaches budget, do not keep only early rows.

Implement quality-aware retention or at least topic-aware streaming quotas.

Ranking for `technical_high_precision_cpt_code` and `technical_high_precision_cpt_text`:

1. `cpt_worthy_score`
2. `cyber_score`
3. `has_code` / `code_score` where appropriate
4. topic priority
5. text quality score
6. dedup uniqueness

Topic priority:

1. `vulnerability`
2. `malware_analysis`
3. `threat_intelligence`
4. `exploit_writeup`
5. `incident_response`
6. `digital_forensics`
7. `detection_engineering`
8. `secure_coding`
9. `application_security`
10. `cloud_security`
11. `security_tools`
12. `network_security`
13. `general_cybersecurity`

For balanced technical splits:

- apply topic quotas to prevent vulnerability/malware from dominating too much,
- still preserve enough vulnerability/malware because they are naturally abundant.

If top-k replacement is too complex for first implementation:

- implement streaming per-topic quotas,
- report the policy clearly,
- keep exact score metadata so later compaction can improve selection.

---

## 18. Part K — CLI Changes

Add flags to `score-nemotron`, `run-batch`, and `build-corpus`:

```text
--storage-budget-tb 8
--storage-hard-cap-tb 10
--storage-policy configs/storage_budget.yaml
--store-full-text-for-all-splits false
--preview-chars 1200
--enable-budgeted-writer
--dry-run-storage-estimate
--enable-code-aware-scoring
```

Add commands:

### 18.1 `estimate-storage`

```bash
cyberhunter estimate-storage \
  --input runs/sample/scored \
  --storage-budget-tb 8 \
  --output reports/storage_estimate_8tb.md
```

### 18.2 `compact-budgeted-corpus`

```bash
cyberhunter compact-budgeted-corpus \
  --input data/final/raw_budgeted \
  --output data/final/budgeted_8tb \
  --storage-budget-tb 8 \
  --storage-hard-cap-tb 10
```

### 18.3 `restore-text`

```bash
cyberhunter restore-text \
  --input data/final/review_candidates/pointers.parquet \
  --doc-ids doc_ids.txt \
  --output restored_text.parquet
```

### 18.4 `benchmark-recall-filter`

### 18.5 `benchmark-cpt-worthiness`

### 18.6 `compare-runs`

### 18.7 `code-aware-report`

Generate:

```text
reports/code_aware_corpus_report.md
```

---

## 19. Part L — Storage Estimate Before Full Run

Before full extraction, run a 1M storage sample.

```bash
cyberhunter score-nemotron \
  --config configs/pipeline_industrial.yaml \
  --model-version v2 \
  --max-docs 1000000 \
  --num-workers 44 \
  --out-shard-prefix storage_codeaware_1m \
  --enable-cpt-worthy-filter \
  --enable-code-aware-scoring \
  --enable-budgeted-writer \
  --storage-budget-tb 8 \
  --storage-hard-cap-tb 10 \
  --store-full-text-for-all-splits false \
  --profile \
  --profile-run-label storage_codeaware_1m
```

Then run:

```bash
cyberhunter estimate-storage \
  --input data/scored/storage_codeaware_1m* \
  --storage-budget-tb 8 \
  --output reports/storage_estimate_from_1m_8tb.md
```

The estimate must report:

- projected full-text-everywhere storage,
- projected budgeted storage,
- projected final high-value full-text corpus size,
- projected metadata/pointer size,
- projected topic distribution,
- projected code-rich vs non-code distribution,
- whether 8TB is likely sufficient,
- whether hard cap 10TB may be hit.

---

## 20. Part M — Optimized Regression Runs

After implementation and tests pass, run:

### 20.1 Recall Benchmark

```bash
cyberhunter benchmark-recall-filter \
  --config configs/pipeline_industrial.yaml \
  --sample-docs 100000 \
  --num-workers 44 \
  --run-name recall_opt_100k
```

### 20.2 CPT-Worthiness Benchmark

```bash
cyberhunter benchmark-cpt-worthiness \
  --config configs/pipeline_industrial.yaml \
  --sample-docs 100000 \
  --run-name cpt_worthy_opt_100k
```

### 20.3 1M Optimized Storage-Budgeted Code-Aware Regression

```bash
cyberhunter score-nemotron \
  --config configs/pipeline_industrial.yaml \
  --model-version v2 \
  --max-docs 1000000 \
  --num-workers 44 \
  --out-shard-prefix opt_codeaware_1m \
  --enable-cpt-worthy-filter \
  --enable-code-aware-scoring \
  --enable-budgeted-writer \
  --storage-budget-tb 8 \
  --storage-hard-cap-tb 10 \
  --store-full-text-for-all-splits false \
  --profile \
  --profile-run-label opt_codeaware_1m
```

### 20.4 10M Optimized Storage-Budgeted Code-Aware Regression

```bash
cyberhunter score-nemotron \
  --config configs/pipeline_industrial.yaml \
  --model-version v2 \
  --max-docs 10000000 \
  --num-workers 44 \
  --out-shard-prefix opt_codeaware_10m \
  --enable-cpt-worthy-filter \
  --enable-code-aware-scoring \
  --enable-budgeted-writer \
  --storage-budget-tb 8 \
  --storage-hard-cap-tb 10 \
  --store-full-text-for-all-splits false \
  --profile \
  --profile-run-label opt_codeaware_10m
```

Do not start the full 8.82B-doc run until:

- 1M regression succeeds,
- 10M regression succeeds,
- storage estimate is sane,
- output distribution is not obviously degraded,
- code-aware splits are populated sensibly.

---

## 21. Part N — Full Production Extraction

If 1M and 10M regressions pass, start full extraction.

Recommended command:

```bash
cyberhunter score-nemotron \
  --config configs/pipeline_industrial.yaml \
  --model-version v2 \
  --max-docs 9000000000 \
  --num-workers 44 \
  --out-shard-prefix production_full_budgeted_codeaware_8tb \
  --enable-cpt-worthy-filter \
  --enable-code-aware-scoring \
  --enable-budgeted-writer \
  --storage-budget-tb 8 \
  --storage-hard-cap-tb 10 \
  --store-full-text-for-all-splits false \
  --profile \
  --profile-run-label production_full_budgeted_codeaware_8tb
```

Requirements:

- Use resumable output.
- Write per-worker manifests.
- Write progress report every N files or every hour.
- Record processed files.
- Record skipped files.
- Record output size by split.
- Record code-rich vs non-code counts by split.
- If interrupted, provide exact resume command.
- Do not overwrite previous successful outputs.
- Store logs under:

```text
/inspire/qb-ilm/project/control-technology/25015/cyber_data/cyberhunter/runs/production_full_budgeted_codeaware_8tb/
```

---

## 22. Part O — Reports

Generate the following reports:

```text
reports/recall_optimization_report.md
reports/cpt_worthiness_optimization_report.md
reports/storage_estimate_from_1m_8tb.md
reports/storage_budget_report.md
reports/code_aware_corpus_report.md
reports/milestone_5bc_codeaware_optimization_and_production_report.md
```

### 22.1 Final Milestone Report Structure

Create:

```text
reports/milestone_5bc_codeaware_optimization_and_production_report.md
```

Structure:

```markdown
# Milestone 5B/5C Code-Aware Optimization and Production Report

## 1. Executive Summary
- What was optimized?
- Is full extraction running or complete?
- Estimated / actual runtime.
- Estimated / actual storage.
- Did we stay under 8TB / 10TB?
- Is output suitable for CPT preparation?

## 2. Recall Optimization
- Old approach.
- New approach.
- Benchmark results.
- Mismatch rate.
- Data quality impact.

## 3. CPT-worthiness Optimization
- Old approach.
- New approach.
- Benchmark results.
- Label/score agreement.
- Data quality impact.

## 4. Code-aware Detection
- has_code distribution.
- code_score distribution.
- code_types distribution.
- examples of code-rich accepted docs.
- examples of code-rich hard negatives.

## 5. Storage Budget
| Split | Budget | Full Text Policy | Actual/Projected Size | Rows |

## 6. 1M Regression
- Wall time.
- Docs/sec.
- Recall rate.
- Sent to classifier.
- Score distribution.
- CPT-worthy distribution.
- Code-aware distribution.
- Split counts.
- Storage size.

## 7. 10M Regression
- Same as 1M.
- Extrapolated full runtime.
- Extrapolated storage.

## 8. Full Production Run
If complete:
- total docs scanned
- total files processed
- total runtime
- docs/sec
- total recalled
- sent to classifier
- high-score docs
- CPT-worthy high docs
- CPT-worthy high+medium docs
- code-rich technical docs
- output size by split
- token estimates

If running:
- progress so far
- ETA
- current output size
- next monitoring command

## 9. Corpus Quality
- topic distribution by split
- source_subset distribution
- cyber_score distribution
- cpt_worthy_score distribution
- code type distribution
- examples from each split
- estimated token count

## 10. Storage Saved
- estimated full-text-everywhere size
- actual budgeted output size
- reduction ratio
- full-text rows preserved
- pointer rows preserved

## 11. Resume and Recovery
- exact resume command
- how to detect completed files
- how to restore text from pointers

## 12. Language Recommendation
- Is Rust needed? Expected answer: no.
- Why Python remains sufficient.
- What future evidence would justify native extension.

## 13. Next Step
- recommended next command after extraction
- recommended next data-quality validation step
- recommended CPT packing/tokenization step
```

### 22.2 Code-Aware Corpus Report

Create:

```text
reports/code_aware_corpus_report.md
```

Required sections:

```markdown
# Code-aware Corpus Report

## 1. Summary
- total docs with code
- total docs without code
- code-rich percentage
- code-rich full-text rows
- code-rich pointer rows

## 2. Code Type Distribution
| Code Type | Count | Avg Cyber Score | Avg CPT-worthy Score |

## 3. Split Distribution
| Split | Has Code | Count | Storage | Avg Score |

## 4. Topic × Code Matrix
| Topic | Code Docs | Non-code Docs | Code Ratio |

## 5. Examples
- accepted code-rich examples
- accepted non-code technical examples
- code-rich review candidates
- code-rich hard negatives

## 6. Recommendation for Training Mixture
Suggest mixture weights:
- code-rich technical docs
- text-only technical docs
- awareness docs
- review candidates excluded by default
```

---

## 23. Part P — Tests

Add/update tests for:

### Optimization Tests

- optimized recall parity
- optimized CPT-worthiness parity
- benchmark-recall-filter command
- benchmark-cpt-worthiness command

### Storage Tests

- storage budget config loading
- `BudgetManager`
- `BudgetedShardWriter`
- full_text / preview_pointer / pointer_only / stats_only modes
- hard cap enforcement
- no accidental full-text output for rejected/review/hard-negative rows
- restore-text on toy fixture
- estimate-storage on toy data

### Code-Aware Tests

Create:

```text
tests/test_code_detection.py
tests/test_code_aware_splits.py
tests/test_code_aware_cpt_worthiness.py
```

Test cases:

1. Python exploit-like snippet → `has_code=true`, code types include `programming_code` or `exploit_or_poc_code`.
2. `nmap` / `sqlmap` / `yara` command lines → `command_line` / `security_rules`.
3. YARA rule → `security_rules`.
4. Sigma YAML rule → `security_rules` / `configuration`.
5. CVE prose without code → `has_code=false` but cyber relevance can remain high.
6. Generic business cybersecurity tips → `has_code=false`, low code score.
7. JSON config unrelated to cyber → may be code-like but no CPT boost unless cyber context exists.
8. Log lines with IPs/hashes → `logs_and_iocs`.
9. git diff patch → `patch_or_diff`.

### Run Tests

```bash
pytest -q
```

---

## 24. Acceptance Criteria

This milestone is complete when:

1. `pytest -q` passes.
2. Recall optimization benchmark exists.
3. CPT-worthiness optimization benchmark exists.
4. Code-aware detection is implemented.
5. `has_code`, `code_score`, `code_types`, and code statistics appear in scored outputs.
6. Code-aware CPT-worthiness boost works.
7. Code-aware final splits are created.
8. Storage budget system works.
9. No path writes full text for all rejected/review/hard-negative rows unless explicitly overridden.
10. `restore-text` works on toy fixtures.
11. `estimate-storage` works.
12. 1M storage-budgeted code-aware regression completes.
13. 10M storage-budgeted code-aware regression completes or failure is explained.
14. Storage estimate shows output will not exceed 8TB target / 10TB hard cap.
15. Full production extraction is started only after regressions pass.
16. If full production extraction completes, final reports are generated.
17. If full extraction is still running, progress report and resume command exist.
18. `reports/code_aware_corpus_report.md` exists.
19. `reports/milestone_5bc_codeaware_optimization_and_production_report.md` exists.
20. The final report gives exact next steps for CPT data packing.

---

## 25. Final Production Command

After all regressions and storage estimate pass, use:

```bash
cyberhunter score-nemotron \
  --config configs/pipeline_industrial.yaml \
  --model-version v2 \
  --max-docs 9000000000 \
  --num-workers 44 \
  --out-shard-prefix production_full_budgeted_codeaware_8tb \
  --enable-cpt-worthy-filter \
  --enable-code-aware-scoring \
  --enable-budgeted-writer \
  --storage-budget-tb 8 \
  --storage-hard-cap-tb 10 \
  --store-full-text-for-all-splits false \
  --profile \
  --profile-run-label production_full_budgeted_codeaware_8tb
```

---

## 26. Final Reminder

The goal is not to maximize TB.

The goal is:

```text
Within an 8TB budget and 10TB hard cap,
extract the highest-value, code-aware, technical cybersecurity CPT corpus
from full Nemotron-CC-v2.
```

Do not fill the budget with low-value cyber awareness or marketing content.

Prefer:

- technical depth,
- code-rich content,
- vulnerability/malware/threat intelligence/DFIR/detection/secure coding diversity,
- source provenance,
- recoverability,
- topic balance,
- storage efficiency.
