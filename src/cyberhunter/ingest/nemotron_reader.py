"""Stream Nemotron-CC-v2 parquet files batch by batch."""

import logging
from pathlib import Path
from typing import Generator

import pyarrow as pa
import pyarrow.parquet as pq

from cyberhunter.schemas import NormalizedDocument
from cyberhunter.utils.files import discover_files

logger = logging.getLogger("cyberhunter")

# Mapping from Nemotron subdirectory name to source_subset
SUBSET_MAP = {
    "High-Quality": "organic_cc",
    "Medium-High-Quality": "organic_cc",
    "Medium-Quality": "organic_cc",
    "High-Quality-Synthetic": "synthetic_rephrased",
    "Diverse-QA": "diverse_qa",
    "Translated-Diverse-QA": "diverse_qa",
}


def stream_nemotron_docs(
    root: str | Path,
    batch_size: int = 4096,
    max_docs: int | None = None,
    score_all: bool = False,
) -> Generator[list[NormalizedDocument], None, None]:
    """Stream Nemotron documents in batches."""
    root = Path(root)
    total = 0
    parquet_files = sorted(discover_files(root, extensions={".parquet"}))
    logger.info(f"Found {len(parquet_files)} Nemotron parquet files under {root}")

    for fpath in parquet_files:
        if max_docs is not None and total >= max_docs:
            break
        try:
            yield from _stream_parquet_file(fpath, batch_size, max_docs, total)
            # We need to track total across files
        except Exception as e:
            logger.warning(f"Failed to stream {fpath}: {e}")
            continue


def _stream_parquet_file(
    fpath: Path,
    batch_size: int,
    max_docs: int | None,
    current_total: int,
) -> Generator[list[NormalizedDocument], None, None]:
    """Stream documents from a single parquet file."""
    subset = _infer_subset(fpath)
    pf = pq.ParquetFile(str(fpath))

    for batch in pf.iter_batches(batch_size=batch_size, columns=["id", "text", "metadata"]):
        docs = []
        for i in range(batch.num_rows):
            doc_id = batch.column("id")[i].as_py()
            text = batch.column("text")[i].as_py()
            meta = batch.column("metadata")[i].as_py()

            if not text or not isinstance(text, str) or len(text.strip()) < 50:
                continue

            docs.append(NormalizedDocument(
                doc_id=str(doc_id),
                text=text,
                source_path=str(fpath),
                source_dataset="nvidia/Nemotron-CC-v2",
                source_subset=subset,
                language="en",
                char_count=len(text),
                metadata=meta if isinstance(meta, dict) else {},
            ))

        if docs:
            yield docs


def _infer_subset(fpath: Path) -> str:
    """Infer the Nemotron subset from the file path."""
    for part_name, subset in SUBSET_MAP.items():
        if part_name in fpath.parts:
            return subset
    return "unknown"
