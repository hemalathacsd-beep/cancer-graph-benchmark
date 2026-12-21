"""Test-set metrics. Positive class = cancer. Threshold 0.5 for the label-based metrics."""
import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, matthews_corrcoef, brier_score_loss,
                             confusion_matrix)


def all_metrics(y, p, thr=0.5):
    yhat = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yhat, labels=[0, 1]).ravel()
    return dict(
        accuracy=accuracy_score(y, yhat),
        balanced_accuracy=balanced_accuracy_score(y, yhat),
        precision=precision_score(y, yhat, zero_division=0),            # TP / (TP + FP)
        recall=recall_score(y, yhat, zero_division=0),                  # TP / (TP + FN)
        specificity=tn / (tn + fp) if tn + fp else 0.0,                 # TN / (TN + FP)
        f1=f1_score(y, yhat, zero_division=0),
        mcc=matthews_corrcoef(y, yhat),
        auroc=roc_auc_score(y, p),
        auprc=average_precision_score(y, p),
        brier=brier_score_loss(y, p),
        tp=int(tp), fp=int(fp), tn=int(tn), fn=int(fn))
