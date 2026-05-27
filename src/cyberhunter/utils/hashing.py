"""Hashing utilities for document dedup and ID generation."""

import hashlib


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_str(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def make_doc_id(url: str | None, source_path: str, text_sha256: str) -> str:
    """Generate a doc_id from url + source_path + text_sha256."""
    raw = f"{url or ''}|{source_path}|{text_sha256}"
    return sha256_str(raw)
