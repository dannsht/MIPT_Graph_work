"""Prediction projection and metrics for exact cop counts."""

from collections import Counter

import numpy as np
from sklearn.metrics import f1_score


def discretize(raw):
    return np.floor(np.asarray(raw, dtype=float) + 0.5).astype(int)


def projection(raw, upper):
    return np.clip(discretize(raw), 1, np.asarray(upper, dtype=int))


def metrics(truth, predicted, upper):
    continuous = np.asarray(predicted, dtype=float)
    predicted_class = discretize(continuous)
    error = continuous - truth
    class_recall = [np.mean(predicted_class[truth == label] == label) for label in np.unique(truth)]
    return {
        "accuracy": float(np.mean(predicted_class == truth)),
        "balanced_accuracy": float(np.mean(class_recall)),
        "macro_f1": float(f1_score(truth, predicted_class, average="macro", zero_division=0)),
        "mae": float(np.mean(np.abs(error))), "rmse": float(np.sqrt(np.mean(error ** 2))),
        "within_one": float(np.mean(np.abs(predicted_class - truth) <= 1)),
        "underestimate_rate": float(np.mean(predicted_class < truth)),
        "overestimate_rate": float(np.mean(predicted_class > truth)),
        "bound_violation_rate": float(np.mean((continuous < 1) | (continuous > upper))),
        "mean_signed_error": float(np.mean(error)),
    }


def confusion_rows(base, truth, predicted):
    predicted = discretize(predicted)
    classes = sorted(set(truth) | set(predicted))
    counts = Counter(zip(truth, predicted))
    return [dict(base, y_true=int(a), y_pred=int(b), count=counts[a, b]) for a in classes for b in classes]
