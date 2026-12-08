"""Shared evaluation: thresholds are tuned on validation data only, then frozen for test."""
import numpy as np
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, confusion_matrix)


def best_threshold(y_val, p_val):
    """Threshold that maximises F1 on the validation set."""
    pr, rc, th = precision_recall_curve(y_val, p_val)
    f1 = 2 * pr * rc / np.clip(pr + rc, 1e-12, None)
    i = int(np.nanargmax(f1[:-1])) if len(th) else 0
    return float(th[i]) if len(th) else 0.5


def report(y, p, thr):
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return dict(precision=round(precision_score(y, yhat, zero_division=0), 4),
                recall=round(recall_score(y, yhat, zero_division=0), 4),
                f1=round(f1_score(y, yhat, zero_division=0), 4),
                pr_auc=round(average_precision_score(y, p), 4),
                roc_auc=round(roc_auc_score(y, p), 4) if len(set(y)) > 1 else None,
                threshold=round(float(thr), 4), tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn),
                n=int(len(y)), positives=int(np.sum(y)))
