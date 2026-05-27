"""Write Parquet shards with Zstandard compression."""

import logging
import tempfile
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

logger = logging.getLogger("cyberhunter")


def write_parquet_shard(
    records: list[dict[str, Any]],
    out_path: Path,
    compression: str = "zstd",
) -> None:
    """Write a list of record dicts to a Parquet file with atomic rename."""
    if not records:
        return

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Build table from records
    table = _records_to_table(records)

    # Write to temp, then atomic rename
    tmp_path = out_path.with_suffix(".tmp")
    try:
        pq.write_table(table, str(tmp_path), compression=compression)
        tmp_path.rename(out_path)
        logger.info(f"Wrote {len(records)} records to {out_path}")
    except Exception as e:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def _records_to_table(records: list[dict[str, Any]]) -> pa.Table:
    """Convert list of dicts to a PyArrow table, inferring schema."""
    if not records:
        return pa.table({})

    # Collect all keys
    all_keys: list[str] = []
    seen: set[str] = set()
    for rec in records:
        for k in rec:
            if k not in seen:
                all_keys.append(k)
                seen.add(k)

    arrays: dict[str, list[Any]] = {k: [] for k in all_keys}
    for rec in records:
        for k in all_keys:
            arrays[k].append(rec.get(k))

    # Build pyarrow arrays, handling list types
    pa_arrays: dict[str, pa.Array] = {}
    for k, vals in arrays.items():
        try:
            pa_arrays[k] = pa.array(vals)
        except (pa.ArrowInvalid, pa.ArrowTypeError):
            # Fallback: convert to strings
            pa_arrays[k] = pa.array([str(v) if v is not None else None for v in vals])

    return pa.table(pa_arrays)
