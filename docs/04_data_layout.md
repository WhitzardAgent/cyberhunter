# 04. Local Data Layout and Discovery

## Default paths

```yaml
cyber_cpt_data_root: /path/to/cyber_cpt/data
nemotron_v1_root: /path/to/nemotron-cc-v2/v1
output_root: /path/to/cyberhunter/output
```

## Supported file types

Implement local recursive discovery for:

```text
*.jsonl
*.jsonl.zst
*.jsonl.gz
*.parquet
*.arrow
*.txt
*.md
```

The reader must infer the text field. Candidate text fields:

```text
text
content
raw_content
document
body
markdown
```

Candidate metadata fields:

```text
url
source
domain
id
dump
snapshot
warc_headers
metadata
```

## Inspection command

```bash
cyberhunter inspect-data --config configs/paths.yaml
```

It should output:

- number of files by extension
- sample schema for Parquet/JSONL
- estimated document count from a small sample
- top-level directory tree
- warnings if no files are found

## Normalized document schema

All readers should produce:

```json
{
  "doc_id": "string-or-null",
  "text": "string",
  "url": "string-or-null",
  "domain": "string-or-null",
  "source_path": "string",
  "source_dataset": "cyber_cpt|nemotron_cc_v2",
  "source_subset": "string-or-null",
  "metadata": {}
}
```

## Important

Do not load full datasets into memory. Implement iterators/generators and batch writers.
