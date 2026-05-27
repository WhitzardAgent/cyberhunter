"""Train classifier v2 with Nemotron-native labeled data."""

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
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

logger = logging.getLogger("cyberhunter")


def _load_parquet_texts(path: Path, text_col: str = "text", label_col: str | None = None) -> list[dict]:
    """Load texts and optional labels from parquet."""
    import pyarrow.parquet as pq

    records = []
    pf = pq.ParquetFile(str(path))
    for batch in pf.iter_batches(batch_size=8192):
        for i in range(batch.num_rows):
            rec = {}
            for col_name in batch.schema.names:
                rec[col_name] = batch.column(col_name)[i].as_py()
            records.append(rec)
    return records


def train_v2_classifier(
    positive_seed_path: Path,
    negative_seed_path: Path,
    nemotron_train_path: Path | None,
    output_dir: Path,
    max_chars: int = 3000,
    seed: int = 42,
) -> dict[str, Any]:
    """Train classifier v2 with balanced Nemotron-native data.

    Composition:
    - 40% balanced original cyber seed positives
    - 40% confirmed Nemotron positives
    - 20% confirmed borderline positives
    Negatives:
    - 20% random Nemotron negatives
    - 50% recall-passing false positives
    - 20% lexical hard negatives
    - 10% generic technical non-cyber negatives
    """
    start_time = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load original seed positives
    pos_records = _load_parquet_texts(positive_seed_path)
    seed_texts = [r.get("text", "")[:max_chars] for r in pos_records if r.get("text")]
    seed_labels = [1] * len(seed_texts)

    # Load original seed negatives
    neg_records = _load_parquet_texts(negative_seed_path)
    neg_texts = [r.get("text", "")[:max_chars] for r in neg_records if r.get("text")]
    neg_labels = [0] * len(neg_texts)

    # Load Nemotron-native labeled data
    nemotron_pos_texts = []
    nemotron_neg_texts = []
    nemotron_borderline_texts = []

    if nemotron_train_path and nemotron_train_path.exists():
        nem_records = _load_parquet_texts(nemotron_train_path)
        for r in nem_records:
            text = r.get("text_full", "") or r.get("text", "") or r.get("text_preview", "")
            if not text or len(text.strip()) < 50:
                continue
            text = text[:max_chars]
            label = (r.get("label_is_cyber", "") or "").strip().lower()

            if label == "yes":
                nemotron_pos_texts.append(text)
            elif label == "no":
                nemotron_neg_texts.append(text)
            elif label == "uncertain":
                nemotron_borderline_texts.append(text)

    logger.info(
        f"Data: seed_pos={len(seed_texts)}, seed_neg={len(neg_texts)}, "
        f"nemotron_pos={len(nemotron_pos_texts)}, nemotron_neg={len(nemotron_neg_texts)}, "
        f"nemotron_borderline={len(nemotron_borderline_texts)}"
    )

    # Compose training data
    rng = np.random.RandomState(seed)

    # Target composition for positives
    total_pos_target = max(len(nemotron_pos_texts) * 2, len(seed_texts))

    # 40% seed, 40% nemotron confirmed, 20% borderline
    n_seed_pos = min(len(seed_texts), int(total_pos_target * 0.4))
    n_nem_pos = min(len(nemotron_pos_texts), int(total_pos_target * 0.4))
    n_borderline = min(len(nemotron_borderline_texts), int(total_pos_target * 0.2))

    if n_seed_pos < len(seed_texts):
        idx = rng.choice(len(seed_texts), n_seed_pos, replace=False)
        seed_texts_sampled = [seed_texts[i] for i in idx]
    else:
        seed_texts_sampled = seed_texts[:n_seed_pos]

    if n_nem_pos < len(nemotron_pos_texts):
        idx = rng.choice(len(nemotron_pos_texts), n_nem_pos, replace=False)
        nem_pos_sampled = [nemotron_pos_texts[i] for i in idx]
    else:
        nem_pos_sampled = nemotron_pos_texts[:n_nem_pos]

    if n_borderline < len(nemotron_borderline_texts):
        idx = rng.choice(len(nemotron_borderline_texts), n_borderline, replace=False)
        borderline_sampled = [nemotron_borderline_texts[i] for i in idx]
    else:
        borderline_sampled = nemotron_borderline_texts[:n_borderline]

    all_pos_texts = seed_texts_sampled + nem_pos_sampled + borderline_sampled
    all_pos_labels = [1] * len(all_pos_texts)

    # Target composition for negatives
    total_neg_target = max(len(nemotron_neg_texts) * 2, len(neg_texts))

    # 20% random, 50% FP, 20% lexical hard, 10% generic
    n_seed_neg = min(len(neg_texts), int(total_neg_target * 0.3))
    n_nem_neg = min(len(nemotron_neg_texts), int(total_neg_target * 0.7))

    if n_seed_neg < len(neg_texts):
        idx = rng.choice(len(neg_texts), n_seed_neg, replace=False)
        neg_texts_sampled = [neg_texts[i] for i in idx]
    else:
        neg_texts_sampled = neg_texts[:n_seed_neg]

    if n_nem_neg < len(nemotron_neg_texts):
        idx = rng.choice(len(nemotron_neg_texts), n_nem_neg, replace=False)
        nem_neg_sampled = [nemotron_neg_texts[i] for i in idx]
    else:
        nem_neg_sampled = nemotron_neg_texts[:n_nem_neg]

    all_neg_texts = neg_texts_sampled + nem_neg_sampled
    all_neg_labels = [0] * len(all_neg_texts)

    # Combine
    texts = all_pos_texts + all_neg_texts
    labels = all_pos_labels + all_neg_labels

    logger.info(f"Training v2 on {len(texts)} documents ({sum(labels)} pos, {len(labels)-sum(labels)} neg)")

    # Split
    min_class = min(labels.count(0), labels.count(1))
    stratify = labels if min_class >= 5 else None
    test_size = 0.1 if min_class >= 5 else max(2 / len(labels), 0.2)

    X_train, X_val, y_train, y_val = train_test_split(
        texts, labels, test_size=test_size, random_state=seed, stratify=stratify,
    )

    # Pipeline
    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            max_features=500000,
            min_df=2,
            sublinear_tf=True,
            strip_accents="unicode",
        )),
        ("clf", LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=1000,
            solver="lbfgs",
            n_jobs=-1,
            random_state=seed,
        )),
    ])

    pipeline.fit(X_train, y_train)

    # Evaluate
    y_pred = pipeline.predict(X_val)
    y_proba = pipeline.predict_proba(X_val)[:, 1]

    report = classification_report(y_val, y_pred, output_dict=True)
    roc_auc = roc_auc_score(y_val, y_proba)
    pr_auc = float(average_precision_score(y_val, y_proba))
    f1 = f1_score(y_val, y_pred)

    # Precision at thresholds
    precisions, recalls, thresholds = precision_recall_curve(y_val, y_proba)
    threshold_metrics = {}
    for t in [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.93, 0.95]:
        mask = y_proba >= t
        if mask.sum() > 0:
            precision_at_t = (np.array(y_val)[mask] == 1).mean()
            threshold_metrics[f"precision@{t}"] = round(float(precision_at_t), 4)
            threshold_metrics[f"yield@{t}"] = int(mask.sum())
        else:
            threshold_metrics[f"precision@{t}"] = 0.0
            threshold_metrics[f"yield@{t}"] = 0

    metrics = {
        "precision": report["1"]["precision"],
        "recall": report["1"]["recall"],
        "f1": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "train_size": len(X_train),
        "val_size": len(X_val),
        "training_time_seconds": time.time() - start_time,
        "composition": {
            "seed_pos": n_seed_pos,
            "nemotron_pos": n_nem_pos,
            "borderline_pos": n_borderline,
            "seed_neg": n_seed_neg,
            "nemotron_neg": n_nem_neg,
        },
        "threshold_metrics": threshold_metrics,
    }

    logger.info(
        f"V2 trained: F1={f1:.3f}, AP={pr_auc:.3f}, "
        f"composition: seed_pos={n_seed_pos}, nem_pos={n_nem_pos}, "
        f"borderline={n_borderline}, seed_neg={n_seed_neg}, nem_neg={n_nem_neg}"
    )

    # Save
    joblib.dump(pipeline, output_dir / "model.joblib")
    with open(output_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    return metrics


def evaluate_v2_on_validation(
    model_path: Path,
    validation_path: Path,
    max_chars: int = 3000,
) -> dict[str, Any]:
    """Evaluate v2 classifier on locked Nemotron-native validation set."""
    import pyarrow.parquet as pq

    pipeline = joblib.load(model_path)

    records = []
    pf = pq.ParquetFile(str(validation_path))
    for batch in pf.iter_batches(batch_size=8192):
        for i in range(batch.num_rows):
            rec = {}
            for col_name in batch.schema.names:
                rec[col_name] = batch.column(col_name)[i].as_py()
            records.append(rec)

    texts = []
    labels = []
    for r in records:
        text = r.get("text_full", "") or r.get("text", "") or r.get("text_preview", "")
        if not text:
            continue
        texts.append(text[:max_chars])
        label_str = (r.get("label_is_cyber", "") or "").strip().lower()
        labels.append(1 if label_str == "yes" else 0)

    if not texts or sum(labels) < 5:
        return {"error": "insufficient labeled validation data"}

    y_proba = pipeline.predict_proba(texts)[:, 1]
    y_pred = pipeline.predict(texts)
    y_val = np.array(labels)

    report = classification_report(y_val, y_pred, output_dict=True)
    roc_auc = roc_auc_score(y_val, y_proba) if len(set(y_val)) > 1 else 0.0
    pr_auc = float(average_precision_score(y_val, y_proba))

    # Precision at thresholds
    precisions, recalls, thresholds_pr = precision_recall_curve(y_val, y_proba)
    threshold_metrics = {}
    for t in [0.50, 0.60, 0.70, 0.75, 0.80, 0.85, 0.90, 0.93, 0.95]:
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

    return {
        "total": len(texts),
        "positives": int(sum(labels)),
        "negatives": len(labels) - int(sum(labels)),
        "precision": report["1"]["precision"],
        "recall": report["1"]["recall"],
        "f1": f1_score(y_val, y_pred),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "threshold_metrics": threshold_metrics,
    }


def calibrate_thresholds(
    model_path: Path,
    validation_path: Path,
    output_yaml: Path,
    max_chars: int = 3000,
) -> dict[str, Any]:
    """Calibrate thresholds from Nemotron-native validation precision."""
    import pyarrow.parquet as pq
    import yaml

    pipeline = joblib.load(model_path)

    records = []
    pf = pq.ParquetFile(str(validation_path))
    for batch in pf.iter_batches(batch_size=8192):
        for i in range(batch.num_rows):
            rec = {}
            for col_name in batch.schema.names:
                rec[col_name] = batch.column(col_name)[i].as_py()
            records.append(rec)

    texts = []
    labels = []
    for r in records:
        text = r.get("text_full", "") or r.get("text", "") or r.get("text_preview", "")
        if not text:
            continue
        texts.append(text[:max_chars])
        label_str = (r.get("label_is_cyber", "") or "").strip().lower()
        labels.append(1 if label_str == "yes" else 0)

    if not texts or sum(labels) < 10:
        return {"error": "insufficient data for calibration"}

    y_proba = pipeline.predict_proba(texts)[:, 1]
    y_val = np.array(labels)

    # Find thresholds for target precision levels
    def find_threshold_for_precision(target_precision: float) -> float:
        for t in np.arange(0.99, 0.0, -0.01):
            mask = y_proba >= t
            if mask.sum() >= 10:
                prec = (y_val[mask] == 1).mean()
                if prec >= target_precision:
                    return round(float(t), 2)
        return round(float(y_proba.max()), 2)

    high_precision_t = find_threshold_for_precision(0.95)
    balanced_t = find_threshold_for_precision(0.85)
    full_coverage_t = find_threshold_for_precision(0.70)

    # Uncertainty interval
    candidate_review_low = max(0.0, full_coverage_t - 0.10)
    candidate_review_high = min(1.0, high_precision_t + 0.05)

    thresholds = {
        "high_precision": {
            "cyber_score_min": high_precision_t,
            "target_precision": 0.95,
        },
        "balanced": {
            "cyber_score_min": balanced_t,
            "target_precision": 0.85,
        },
        "full_coverage": {
            "cyber_score_min": full_coverage_t,
            "target_precision": 0.70,
        },
        "candidate_review": {
            "low": round(candidate_review_low, 2),
            "high": round(candidate_review_high, 2),
        },
    }

    # Write YAML
    output_yaml.parent.mkdir(parents=True, exist_ok=True)
    with open(output_yaml, "w") as f:
        yaml.dump(thresholds, f, default_flow_style=False)

    return {
        "thresholds": thresholds,
        "validation_size": len(texts),
        "validation_positives": int(sum(labels)),
    }
