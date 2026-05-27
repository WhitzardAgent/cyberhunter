# 08. Deduplication, Quality Filtering, and Safety Tiering

## Quality filter

Implement a configurable quality filter:

```yaml
quality:
  min_chars: 800
  max_chars: 80000
  min_alpha_ratio: 0.45
  max_symbol_ratio: 0.35
  max_repeated_line_ratio: 0.25
  min_sentence_count: 5
```

Topic-specific overrides are needed because cybersecurity documents can contain code, hashes, command lines, YARA/Sigma rules, logs, and IOCs.

## Exact dedup

Use SHA256 of normalized text:

```text
lowercase
strip whitespace
collapse repeated whitespace
remove boilerplate if obvious
```

## URL canonicalization

Normalize URLs:

- lowercase domain
- remove tracking query params
- strip fragments
- normalize trailing slash

## Near dedup

Industrial version:

- MinHash over 5-gram shingles.
- `datasketch` MinHashLSH.
- Configurable Jaccard threshold, default `0.85`.

## PII/secret filter

Implement rule-based detection for:

- API keys / tokens
- private keys
- passwords
- emails if excessive
- IPs and domains are allowed in threat intel context, but should be flagged

If `T5_sensitive_or_credential`, delete from default outputs.

## Safety tiering

Default CPT excludes:

```text
T3_exploit_or_poc
T4_malware_like
T5_sensitive_or_credential
```

Those records can be written to `research_isolated` with strict metadata and no default training manifest entry.
