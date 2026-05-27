"""Train CPT-worthy quality classifier from gold-labeled data.

Second-stage filter that predicts whether a cyber-relevant document has
sufficient technical depth for continued pre-training (CPT).

Uses TF-IDF text features to distinguish exploit analyses and vulnerability
research from generic security news and marketing.

Evaluation shows text-only TF-IDF outperforms text+metadata (topic,
lexical_score, etc.) for this task — the vocabulary signal is strong enough.
"""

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
    f1_score,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

logger = logging.getLogger("cyberhunter")


def _load_labeled_data(
    labeled_parquet: Path,
    full_parquet: Path | None = None,
) -> list[dict]:
    """Load gold-labeled data, merging text_full from full parquet if needed."""
    import pyarrow.parquet as pq

    records = {}
    for fpath in [labeled_parquet, full_parquet]:
        if fpath is None or not fpath.exists():
            continue
        pf = pq.ParquetFile(str(fpath))
        for batch in pf.iter_batches(batch_size=8192):
            for i in range(batch.num_rows):
                rec = {}
                for col_name in batch.schema.names:
                    rec[col_name] = batch.column(col_name)[i].as_py()
                doc_id = rec.get("doc_id", "")
                if doc_id:
                    if doc_id in records:
                        existing = records[doc_id]
                        for k, v in rec.items():
                            if v is not None and v != "":
                                existing[k] = v
                    else:
                        records[doc_id] = rec

    return list(records.values())


def train_cpt_worthy_classifier(
    labeled_parquet: Path,
    full_parquet: Path | None = None,
    output_dir: Path | None = None,
    max_chars: int = 3000,
    seed: int = 42,
) -> dict[str, Any]:
    """Train CPT-worthy classifier from gold labels.

    The classifier predicts whether a document has sufficient technical depth
    for cybersecurity CPT, distinguishing exploit analyses and vulnerability
    research from generic security news and marketing.

    Uses text-only TF-IDF features (word 1-2 grams) with balanced logistic
    regression. Metadata features were evaluated but did not improve over
    text-only (PR-AUC 0.757 text vs 0.746 text+meta).

    Args:
        labeled_parquet: Path to labeled parquet with label_cpt_worthy column.
        full_parquet: Optional path to full review set with text_full column.
        output_dir: Directory to save model and metrics.
        max_chars: Maximum characters for text features.
        seed: Random seed.
    """
    start_time = time.time()
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)

    records = _load_labeled_data(labeled_parquet, full_parquet)
    logger.info(f"Loaded {len(records)} records for CPT-worthy training")

    # Extract features and labels
    texts = []
    labels = []

    for r in records:
        cpt_label = (r.get("label_cpt_worthy", "") or "").strip().lower()
        if cpt_label not in ("yes", "no"):
            continue

        text = r.get("text_full", "") or r.get("text", "") or r.get("text_preview", "")
        if not text or len(text.strip()) < 100:
            continue

        texts.append(text[:max_chars])
        labels.append(1 if cpt_label == "yes" else 0)

    n_pos = sum(labels)
    n_neg = len(labels) - n_pos
    logger.info(f"CPT-worthy training data: {n_pos} positive, {n_neg} negative")

    if n_pos < 20 or n_neg < 20:
        return {"error": f"insufficient data: {n_pos} pos, {n_neg} neg"}

    y = np.array(labels)

    # Split
    min_class = min(n_pos, n_neg)
    stratify = y if min_class >= 5 else None
    test_size = 0.2 if min_class >= 10 else 0.3

    X_train, X_val, y_train, y_val = train_test_split(
        texts, y, test_size=test_size, random_state=seed, stratify=stratify,
    )

    # Pipeline: text TF-IDF + logistic regression
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            max_features=200000,
            min_df=2,
            sublinear_tf=True,
            strip_accents="unicode",
        )),
        ("clf", LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=1000,
            solver="lbfgs",
            random_state=seed,
        )),
    ])

    pipeline.fit(X_train, y_train)

    # Evaluate
    y_proba = pipeline.predict_proba(X_val)[:, 1]
    y_pred = pipeline.predict(X_val)

    report = classification_report(y_val, y_pred, output_dict=True, zero_division=0)
    f1 = f1_score(y_val, y_pred)
    roc_auc = roc_auc_score(y_val, y_proba) if len(set(y_val)) > 1 else 0.0
    pr_auc = float(average_precision_score(y_val, y_proba))

    # Precision at thresholds
    threshold_metrics = {}
    for t in [0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95]:
        mask = y_proba >= t
        if mask.sum() > 0:
            precision_at_t = (y_val[mask] == 1).mean()
            recall_at_t = mask.sum() / max((y_val == 1).sum(), 1)
            threshold_metrics[f"precision@{t}"] = round(float(precision_at_t), 4)
            threshold_metrics[f"recall@{t}"] = round(float(recall_at_t), 4)
            threshold_metrics[f"yield@{t}"] = int(mask.sum())
        else:
            threshold_metrics[f"precision@{t}"] = 0.0
            threshold_metrics[f"recall@{t}"] = 0.0
            threshold_metrics[f"yield@{t}"] = 0

    # Cross-validation for robustness check
    cv_scores = []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    for fold_train, fold_val in skf.split(texts, y):
        pipe_cv = Pipeline([
            ("tfidf", TfidfVectorizer(
                analyzer="word",
                ngram_range=(1, 2),
                max_features=200000,
                min_df=2,
                sublinear_tf=True,
                strip_accents="unicode",
            )),
            ("clf", LogisticRegression(
                C=1.0,
                class_weight="balanced",
                max_iter=1000,
                solver="lbfgs",
                random_state=seed,
            )),
        ])
        X_t = [texts[i] for i in fold_train]
        X_v = [texts[i] for i in fold_val]
        pipe_cv.fit(X_t, y[fold_train])
        y_proba_cv = pipe_cv.predict_proba(X_v)[:, 1]
        cv_scores.append(float(average_precision_score(y[fold_val], y_proba_cv)))

    metrics = {
        "precision": report.get("1", {}).get("precision", 0),
        "recall": report.get("1", {}).get("recall", 0),
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "cv_pr_auc_mean": round(float(np.mean(cv_scores)), 4),
        "cv_pr_auc_std": round(float(np.std(cv_scores)), 4),
        "train_size": len(y_train),
        "val_size": len(y_val),
        "train_pos": int(y_train.sum()),
        "train_neg": int((y_train == 0).sum()),
        "val_pos": int(y_val.sum()),
        "val_neg": int((y_val == 0).sum()),
        "threshold_metrics": threshold_metrics,
        "training_time_seconds": round(time.time() - start_time, 1),
    }

    logger.info(
        f"CPT-worthy classifier: F1={f1:.3f}, AP={pr_auc:.3f}, "
        f"CV-AP={np.mean(cv_scores):.3f}±{np.std(cv_scores):.3f}"
    )

    # Save
    if output_dir:
        joblib.dump(pipeline, output_dir / "model.joblib")
        with open(output_dir / "metrics.json", "w") as f:
            json.dump(metrics, f, indent=2, default=str)
        logger.info(f"Saved CPT-worthy model to {output_dir}")

    return metrics


def predict_cpt_worthy(
    model_path: Path,
    texts: list[str],
    max_chars: int = 3000,
) -> np.ndarray:
    """Predict CPT-worthy probability for a batch of documents.

    Args:
        model_path: Path to trained CPT-worthy model.joblib.
        texts: Document texts.
        max_chars: Max characters for text feature.

    Returns:
        Array of CPT-worthy probabilities (class 1).
    """
    pipeline = joblib.load(model_path)
    truncated = [t[:max_chars] for t in texts]
    proba = pipeline.predict_proba(truncated)
    return proba[:, 1]
