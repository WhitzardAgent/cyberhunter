"""Shared data schemas for cyberhunter."""

from typing import Any, Optional

from pydantic import BaseModel, Field


class NormalizedDocument(BaseModel):
    doc_id: Optional[str] = None
    text: str
    url: Optional[str] = None
    domain: Optional[str] = None
    source_path: str
    source_dataset: str
    source_subset: Optional[str] = None
    language: Optional[str] = None
    char_count: Optional[int] = None
    token_count_est: Optional[int] = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class ScoredDocument(BaseModel):
    doc_id: str
    source_dataset: str = "nvidia/Nemotron-CC-v2"
    source_path: str
    source_subset: Optional[str] = None
    url: Optional[str] = None
    domain: Optional[str] = None
    text: str
    text_sha256: str
    language: str = "en"
    char_count: int
    token_count_est: int
    recall_matched: bool = False
    recall_reason: str = ""
    cyber_score: float
    cyber_classifier_version: str = "cyber_relevance_mvp_v1"
    topic: str = "general_cybersecurity"
    topic_confidence: float = 0.0
    quality_flags: list[str] = Field(default_factory=list)
    secret_flags: list[str] = Field(default_factory=list)
    accepted_split: str = "rejected"
    pipeline_version: str = "cyberhunter_v1"


class SeedDocument(BaseModel):
    doc_id: str
    text: str
    text_sha256: str
    source_path: str
    url: Optional[str] = None
    domain: Optional[str] = None
    category: str = "general_cybersecurity"
    negative_type: Optional[str] = None
    reason: Optional[str] = None
    char_count: int = 0


def estimate_tokens(char_count: int) -> int:
    """Rough token estimate: ~0.25 tokens per character for English."""
    return max(1, char_count // 4)
