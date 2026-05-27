"""Predict cyber relevance scores using a trained model."""

import logging
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.pipeline import Pipeline

logger = logging.getLogger("cyberhunter")

_model_cache: Pipeline | None = None
_model_path_cache: str | None = None


def load_model(model_dir: str | Path) -> Pipeline:
    """Load a trained sklearn pipeline from directory."""
    model_path = Path(model_dir) / "model.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found at {model_path}")
    return joblib.load(model_path)


def _predict_batch_single(args: tuple) -> np.ndarray:
    """Worker function: load model (cached) and predict one batch."""
    model_path, texts, max_chars = args
    global _model_cache, _model_path_cache

    if _model_cache is None or _model_path_cache != model_path:
        _model_cache = joblib.load(model_path)
        _model_path_cache = model_path

    truncated = [t[:max_chars] for t in texts]
    proba = _model_cache.predict_proba(truncated)
    return proba[:, 1]


def predict_scores(
    model: Pipeline,
    texts: list[str],
    max_chars: int = 6000,
    batch_size: int = 4096,
    num_workers: int = 0,
) -> np.ndarray:
    """Predict cyber relevance scores for a batch of texts.

    Args:
        model: Trained sklearn pipeline (used directly if num_workers <= 0)
        texts: List of document texts
        max_chars: Truncate texts to this length
        batch_size: Sub-batch size for memory management
        num_workers: Number of worker processes for parallel scoring.
                     0 or negative = single-process (default).

    Returns array of probability scores (float, 0-1).
    """
    if not texts:
        return np.array([])

    if num_workers <= 0:
        return _predict_single_process(model, texts, max_chars, batch_size)

    # Multiprocessing path — get model path for worker deserialization
    model_path = getattr(model, "_cyberhunter_model_path", None)
    if model_path is None:
        # Fallback: try to find from joblib internals
        logger.warning("Multiprocessing scoring requires model_path; falling back to single-process")
        return _predict_single_process(model, texts, max_chars, batch_size)

    # Split texts into sub-batches
    sub_batches: list[tuple] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        sub_batches.append((model_path, batch, max_chars))

    all_proba: list[np.ndarray] = []
    with Pool(processes=min(num_workers, len(sub_batches))) as pool:
        for result in pool.imap(_predict_batch_single, sub_batches):
            all_proba.append(result)

    return np.concatenate(all_proba)


def predict_scores_mp(
    model_path: str,
    texts: list[str],
    max_chars: int = 6000,
    batch_size: int = 4096,
    num_workers: int = 4,
) -> np.ndarray:
    """Predict scores using multiprocessing (convenience wrapper).

    Args:
        model_path: Path to model.joblib file
        texts: List of document texts
        max_chars: Truncate texts to this length
        batch_size: Sub-batch size per worker
        num_workers: Number of worker processes
    """
    if not texts:
        return np.array([])

    sub_batches: list[tuple] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        sub_batches.append((model_path, batch, max_chars))

    all_proba: list[np.ndarray] = []
    with Pool(processes=min(num_workers, len(sub_batches))) as pool:
        for result in pool.imap(_predict_batch_single, sub_batches):
            all_proba.append(result)

    return np.concatenate(all_proba)


def _predict_single_process(
    model: Pipeline,
    texts: list[str],
    max_chars: int,
    batch_size: int,
) -> np.ndarray:
    """Single-process prediction (original behavior)."""
    truncated = [t[:max_chars] for t in texts]
    all_proba: list[np.ndarray] = []
    for i in range(0, len(truncated), batch_size):
        batch = truncated[i : i + batch_size]
        proba = model.predict_proba(batch)
        all_proba.append(proba[:, 1])
    return np.concatenate(all_proba)


def predict_labels(
    model: Pipeline,
    texts: list[str],
    max_chars: int = 6000,
) -> np.ndarray:
    """Predict binary labels (0/1) for a batch of texts."""
    if not texts:
        return np.array([])
    truncated = [t[:max_chars] for t in texts]
    return model.predict(truncated)
