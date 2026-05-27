"""Train fast relevance classifier using HashingVectorizer + SGDClassifier."""

import json
import logging
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    f1_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

logger = logging.getLogger("cyberhunter")


def train_fast_classifier(
    texts: list[str],
    labels: list[int],
    max_features: int = 2**20,
    max_chars: int = 3000,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Train a HashingVectorizer + SGDClassifier pipeline.

    Much faster than TF-IDF for both training and inference.
    No vocabulary to store — hashing is stateless.
    """
    start_time = time.time()
    logger.info(f"Training fast classifier on {len(texts)} documents")

    # Split
    min_class_count = min(labels.count(0), labels.count(1))
    stratify = labels if min_class_count >= 5 else None
    test_size = 0.1 if min_class_count >= 5 else max(2 / len(labels), 0.2)

    X_train, X_val, y_train, y_val = train_test_split(
        texts, labels, test_size=test_size, random_state=42, stratify=stratify,
    )

    # Truncate
    X_train = [t[:max_chars] for t in X_train]
    X_val = [t[:max_chars] for t in X_val]

    # HashingVectorizer (stateless — no fit needed, works with partial_fit)
    vectorizer = HashingVectorizer(
        n_features=max_features,
        ngram_range=(1, 2),
        alternate_sign=False,
        norm="l2",
    )

    # Transform
    X_train_vec = vectorizer.transform(X_train)
    X_val_vec = vectorizer.transform(X_val)

    # Train
    clf = SGDClassifier(
        loss="log_loss",
        class_weight="balanced",
        max_iter=1000,
        random_state=42,
        n_jobs=-1,
    )
    clf.fit(X_train_vec, y_train)

    # Evaluate
    y_pred = clf.predict(X_val_vec)
    y_proba = clf.predict_proba(X_val_vec)[:, 1]

    report = classification_report(y_val, y_pred, output_dict=True)
    roc_auc = roc_auc_score(y_val, y_proba)
    pr_auc = float(average_precision_score(y_val, y_proba))
    f1 = f1_score(y_val, y_pred)

    # Prediction throughput benchmark
    t0 = time.time()
    _ = vectorizer.transform(X_val[:10000])
    _ = clf.predict_proba(vectorizer.transform(X_val[:10000]))
    throughput_time = time.time() - t0
    throughput = min(10000, len(X_val)) / max(throughput_time, 0.001)

    metrics = {
        "precision": report["1"]["precision"],
        "recall": report["1"]["recall"],
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "train_size": len(X_train),
        "val_size": len(X_val),
        "training_time_seconds": time.time() - start_time,
        "prediction_throughput_docs_per_sec": round(throughput, 0),
    }

    logger.info(
        f"Fast classifier trained: F1={f1:.3f}, AP={pr_auc:.3f}, "
        f"throughput={throughput:.0f} docs/s, time={metrics['training_time_seconds']:.1f}s"
    )

    # Save
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump({"vectorizer": vectorizer, "classifier": clf}, output_dir / "model.joblib")
        with open(output_dir / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=2, default=str)
        logger.info(f"Fast model saved to {output_dir / 'model.joblib'}")

    return metrics
