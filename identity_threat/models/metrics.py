"""Event-level detection metrics. Higher scores always mean more suspicious."""
import numpy as np
from sklearn.metrics import (
    average_precision_score, confusion_matrix, precision_score, recall_score,
    f1_score, roc_auc_score,
)


def metrics_at_threshold(labels, scores, threshold: float) -> dict:
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    if len(y) == 0 or len(y) != len(s):
        raise ValueError("Labels/scores must be non-empty and have matching lengths")
    if not np.isin(y, [0, 1]).all() or not np.isfinite(s).all():
        raise ValueError("Invalid labels or nonfinite scores")
    preds = (s >= threshold).astype(int)
    tn, fp, fn, tp = (int(n) for n in confusion_matrix(y, preds, labels=[0, 1]).ravel())
    negatives = fp + tn
    return {
        "threshold": float(threshold), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": float(precision_score(y, preds, zero_division=0)),
        "recall": float(recall_score(y, preds, zero_division=0)),
        "f1": float(f1_score(y, preds, zero_division=0)),
        "fpr": float(fp / negatives) if negatives else None,
        "false_alarms_per_1000_benign_events": float(1000 * fp / negatives) if negatives else None,
        "average_precision": float(average_precision_score(y, s)) if len(np.unique(y)) == 2 else None,
        "roc_auc": float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else None,
        "alerts": int(preds.sum()),
    }


def choose_threshold_on_validation(labels, scores, max_fpr: float) -> float:
    """Maximize recall with a hard FP-rate cap using VALIDATION only.

    Tie break by higher precision, then higher threshold. A +inf cutoff
    representing 'no alerts' is included as a safe fallback.
    """
    y = np.asarray(labels, dtype=int)
    s = np.asarray(scores, dtype=float)
    if not 0 <= max_fpr < 1:
        raise ValueError("max_fpr must be in [0, 1)")
    if len(y) != len(s) or len(y) == 0 or not np.isin(y, [0, 1]).all():
        raise ValueError("Invalid validation arrays")
    if not np.isfinite(s).all() or len(np.unique(y)) != 2:
        raise ValueError("Two validation classes and finite scores are required")
    # A finite cutoff above all observed scores means "no alerts". This
    # avoids nonstandard Infinity values in our JSON output.
    no_alert_cutoff = float(np.nextafter(np.max(s), np.inf))
    candidate_thresholds = np.r_[no_alert_cutoff, np.unique(s)]
    best_key = (-1.0, -1.0, -1.0)
    best_threshold = no_alert_cutoff
    for threshold in candidate_thresholds:
        detected = s >= threshold
        fp = int(np.sum(detected & (y == 0)))
        fpr = fp / np.sum(y == 0)
        if fpr > max_fpr + 1e-12:
            continue
        tp = int(np.sum(detected & (y == 1)))
        recall = tp / np.sum(y == 1)
        precision = tp / max(int(np.sum(detected)), 1)
        # Higher threshold preferred when other measures tie.
        key = (recall, precision, float(threshold))
        if key > best_key:
            best_key, best_threshold = key, float(threshold)
    return best_threshold
