# 03. Technical Stack

## Language and packaging

- Python 3.10 or 3.11
- `uv` or `pip`
- `pyproject.toml`
- `src/` layout

## CLI and config

- `typer` for CLI
- `pydantic` for config validation
- `pyyaml` for YAML config
- `rich` for logging/progress

## Data processing

- `pyarrow` for Parquet reading/writing
- `polars` for fast tabular stats
- `orjson` / `ujson` for JSONL
- `zstandard` for `.zst`
- `fsspec` optional

## Machine learning

MVP classifier:

- `sentence-transformers` or `transformers` embeddings
- `scikit-learn` logistic regression / linear SVM

Industrial classifier:

- `transformers`
- `datasets`
- `accelerate`
- `evaluate`
- `torch`

Recommended default model:

```yaml
base_model: microsoft/deberta-v3-small
```

If this is unavailable offline, config should allow:

```yaml
local_model_path: /path/to/local/deberta-or-modernbert
```

## Deduplication

MVP:

- exact hash
- URL canonicalization

Industrial:

- `datasketch` MinHash LSH
- optional integration with NVIDIA NeMo Curator if available

## Testing and quality

- `pytest`
- `ruff`
- `mypy` optional
- CLI smoke tests with tiny fixtures

## Optional scaling

Do not implement first unless needed:

- `ray`
- `dask`
- NeMo Curator
- Slurm array jobs
