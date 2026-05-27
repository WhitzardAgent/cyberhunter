"""Train MVP cyber relevance classifier using TF-IDF + LogisticRegression."""

import json
import logging
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

from cyberhunter.config import MvpClassifierConfig

logger = logging.getLogger("cyberhunter")


def train_mvp_classifier(
    texts: list[str],
    labels: list[int],
    cfg: MvpClassifierConfig | None = None,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Train the MVP TF-IDF + LogisticRegression classifier.

    Args:
        texts: list of document texts
        labels: list of labels (1=cyber, 0=non-cyber)
        cfg: classifier configuration
        output_dir: directory to save model artifacts

    Returns:
        dict with metrics and model info
    """
    cfg = cfg or MvpClassifierConfig()
    start_time = time.time()

    logger.info(f"Training MVP classifier on {len(texts)} documents")

    # Split train/val — use non-stratified split if too few samples per class
    min_class_count = min(labels.count(0), labels.count(1))
    stratify = labels if min_class_count >= 5 else None
    test_size = 0.1 if min_class_count >= 5 else max(2 / len(labels), 0.2)

    X_train, X_val, y_train, y_val = train_test_split(
        texts, labels,
        test_size=test_size,
        random_state=42,
        stratify=stratify,
    )
    logger.info(f"Train: {len(X_train)}, Val: {len(X_val)}")

    # Truncate texts
    max_chars = cfg.max_chars_per_doc
    X_train = [t[:max_chars] for t in X_train]
    X_val = [t[:max_chars] for t in X_val]

    # Build feature pipeline
    word_tfidf = TfidfVectorizer(
        analyzer=cfg.word_tfidf.analyzer,
        ngram_range=tuple(cfg.word_tfidf.ngram_range),
        max_features=cfg.word_tfidf.max_features,
        min_df=cfg.word_tfidf.min_df,
        max_df=cfg.word_tfidf.max_df,
        sublinear_tf=True,
    )
    char_tfidf = TfidfVectorizer(
        analyzer=cfg.char_tfidf.analyzer,
        ngram_range=tuple(cfg.char_tfidf.ngram_range),
        max_features=cfg.char_tfidf.max_features,
        min_df=cfg.char_tfidf.min_df,
        sublinear_tf=True,
    )

    features = FeatureUnion([
        ("word", word_tfidf),
        ("char", char_tfidf),
    ])

    logreg = LogisticRegression(
        class_weight=cfg.logreg.class_weight,
        max_iter=cfg.logreg.max_iter,
        n_jobs=cfg.logreg.n_jobs,
        random_state=42,
    )

    pipeline = Pipeline([
        ("features", features),
        ("classifier", logreg),
    ])

    # Train
    logger.info("Fitting TF-IDF + LogisticRegression pipeline...")
    pipeline.fit(X_train, y_train)

    # Evaluate
    y_pred = pipeline.predict(X_val)
    y_proba = pipeline.predict_proba(X_val)[:, 1]

    report = classification_report(y_val, y_pred, output_dict=True)
    cm = confusion_matrix(y_val, y_pred)
    roc_auc = roc_auc_score(y_val, y_proba)

    # PR-AUC (average precision)
    pr_auc = float(average_precision_score(y_val, y_proba))

    # Score distribution histogram
    score_bins = np.linspace(0, 1, 11)
    pos_hist = np.histogram(y_proba[np.array(y_val) == 1], bins=score_bins)[0].tolist()
    neg_hist = np.histogram(y_proba[np.array(y_val) == 0], bins=score_bins)[0].tolist()

    metrics = {
        "precision": report["1"]["precision"],
        "recall": report["1"]["recall"],
        "f1": report["1"]["f1-score"],
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "confusion_matrix": cm.tolist(),
        "train_size": len(X_train),
        "val_size": len(X_val),
        "training_time_seconds": time.time() - start_time,
        "score_histogram_positive": pos_hist,
        "score_histogram_negative": neg_hist,
    }

    logger.info(
        f"MVP classifier trained: precision={metrics['precision']:.3f}, "
        f"recall={metrics['recall']:.3f}, f1={metrics['f1']:.3f}, "
        f"roc_auc={metrics['roc_auc']:.3f}, pr_auc={metrics['pr_auc']:.3f}"
    )

    # Extract top features
    classifier_step = pipeline.named_steps["classifier"]
    feature_names_word = pipeline.named_steps["features"].transformer_list[0][1].get_feature_names_out()
    feature_names_char = pipeline.named_steps["features"].transformer_list[1][1].get_feature_names_out()
    all_feature_names = list(feature_names_word) + list(feature_names_char)
    coefs = classifier_step.coef_[0]

    top_pos_idx = np.argsort(coefs)[-20:][::-1]
    top_neg_idx = np.argsort(coefs)[:20]
    metrics["top_positive_features"] = [(all_feature_names[i], float(coefs[i])) for i in top_pos_idx]
    metrics["top_negative_features"] = [(all_feature_names[i], float(coefs[i])) for i in top_neg_idx]

    # Find false positives and false negatives
    fp_indices = [i for i in range(len(y_val)) if y_pred[i] == 1 and y_val[i] == 0]
    fn_indices = [i for i in range(len(y_val)) if y_pred[i] == 0 and y_val[i] == 1]
    metrics["false_positive_examples"] = [X_val[i][:200] for i in fp_indices[:5]]
    metrics["false_negative_examples"] = [X_val[i][:200] for i in fn_indices[:5]]

    # Save model
    if output_dir:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, output_dir / "model.joblib")
        logger.info(f"Model saved to {output_dir / 'model.joblib'}")

        # Save metrics
        with open(output_dir / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=2, default=str)

    return metrics
