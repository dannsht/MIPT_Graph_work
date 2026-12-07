"""Per-target metrics with probabilistic and count-specific diagnostics."""

from collections import defaultdict

import numpy as np
from sklearn.metrics import f1_score

from copsrobbers.ml.evaluate import confusion_rows, discretize
from copsrobbers.ml.extended_data import CLASSIFICATION

METRIC_FIELDS = ("task_id", "model_id", "split_id", "target", "split", "variant", "grouping", "group_value", "metric", "value",
                 "n_samples")
CONFUSION_FIELDS = ("task_id", "model_id", "split_id", "target", "split", "variant", "y_true", "y_pred", "count")
CALIBRATION_FIELDS = ("task_id", "model_id", "split_id", "target", "split", "class_value", "bin_lower", "bin_upper",
                      "mean_probability", "observed_fraction", "n_groups_rows", "n_observations")


def project(raw, target, meta):
    n = np.asarray([row["n_vertices"] for row in meta])
    name = target["name"]
    if name in {"c", "c_L", "gamma"}:
        return np.clip(discretize(raw), 1, n)
    if name == "gap_lazy":
        return np.clip(discretize(raw), 0, n - 1)
    if name == "capture_win":
        return np.clip(discretize(raw), 0, 1)
    if name == "ratio_lazy":
        return np.clip(raw, 1, n)
    if name == "capture_probability":
        return np.clip(raw, 0, 1)
    if name == "strategy_efficiency":
        return np.clip(raw, 0, target["turn_limit"])
    return np.maximum(raw, 0)


def _basic(truth, predicted, classification):
    difference = predicted - truth
    score = dict(mae=float(np.mean(abs(difference))), rmse=float(np.sqrt(np.mean(difference ** 2))),
                 median_absolute_error=float(np.median(abs(difference))))
    if classification:
        categories = np.unique(truth)
        chosen = discretize(predicted)
        recalls = [np.mean(chosen[truth == label] == label) for label in categories]
        score.update(accuracy=float(np.mean(truth == chosen)), balanced_accuracy=float(np.mean(recalls)),
                     macro_f1=float(f1_score(truth, chosen, average="macro", zero_division=0)),
                     underestimate_rate=float(np.mean(chosen < truth)), overestimate_rate=float(np.mean(chosen > truth)))
    else:
        unexplained = np.sum((truth - truth.mean()) ** 2)
        score["r2"] = float(1 - np.dot(difference, difference) / unexplained) if unexplained > 0 else None
    return score


def _calibration(base, first, successes, trials, label):
    for lower in range(10):
        mask = np.minimum(9, np.floor(first * 10)) == lower
        count = np.sum(trials[mask])
        if count:
            yield dict(base, class_value=label, bin_lower=lower / 10, bin_upper=(lower + 1) / 10,
                       mean_probability=float(np.average(first[mask], weights=trials[mask])),
                       observed_fraction=float(np.sum(successes[mask]) / count),
                       n_groups_rows=int(np.sum(mask)), n_observations=int(count))


def score_predictions(base, target, rows, meta, parts, raw, projected, probabilities, classes):
    name = target["name"]
    classification = name in CLASSIFICATION
    truth = np.asarray([row["y_true"] for row in rows])
    scores, confusion, calibration = [], [], []

    def add(part, variant, grouping, group, count, values):
        scores.extend(dict(base, split=part, variant=variant, grouping=grouping, group_value=group,
                           metric=metric, value=score, n_samples=count) for metric, score in values.items())

    for part in ("train", "validation", "test"):
        part_indexes = np.flatnonzero(parts == part)
        if not len(part_indexes):
            continue
        groups = defaultdict(list)
        for i in part_indexes:
            groups["all", "all"].append(i)
            groups["n_vertices", str(meta[i]["n_vertices"])].append(i)
            groups["density_bin", str(min(9, int(10 * meta[i]["density"])))].append(i)
        for variant, values in (("raw", raw), ("projected", projected)):
            for (grouping, group), members in groups.items():
                add(part, variant, grouping, group, len(members), _basic(truth[members], values[members], classification))
            if classification:
                part_truth, chosen = truth[part_indexes], discretize(values[part_indexes])
                confusion.extend(confusion_rows(dict(base, split=part, variant=variant), part_truth, chosen))
                for label in sorted(set(part_truth) | set(chosen)):
                    true_positive = np.sum((part_truth == label) & (chosen == label))
                    known = np.sum(part_truth == label)
                    returned = np.sum(chosen == label)
                    add(part, variant, "class", str(label), len(part_indexes),
                        {"precision": float(true_positive / returned) if returned else None,
                         "recall": float(true_positive / known) if known else None, "class_support": int(known)})
        if probabilities is not None:
            actual = truth[part_indexes, None] == classes[None, :]
            predicted = probabilities[part_indexes]
            chosen = (actual * predicted).sum(axis=1)
            brier = np.mean(np.sum((predicted - actual) ** 2, axis=1) + (~actual.any(axis=1)))
            add(part, "probability", "all", "all", len(part_indexes),
                {"brier": float(brier), "log_loss": float(-np.mean(np.log(np.clip(chosen, 1e-12, 1)))),
                 "unseen_class_rate": float(np.mean(~actual.any(axis=1)))})
            for i, label in enumerate(classes):
                calibration.extend(_calibration(dict(base, split=part), predicted[:, i], actual[:, i],
                                                np.ones(len(part_indexes)), int(label)))
        if name == "capture_probability":
            predicted = projected[part_indexes]
            trials = np.asarray([rows[i]["n_observations"] for i in part_indexes])
            captures = np.asarray([rows[i]["n_captured"] for i in part_indexes])
            p = np.clip(predicted, 1e-12, 1 - 1e-12)
            loss = -(captures * np.log(p) + (trials - captures) * np.log1p(-p)).sum() / trials.sum()
            brier = (captures * (1 - predicted) ** 2 + (trials - captures) * predicted ** 2).sum() / trials.sum()
            add(part, "probability", "all", "all", int(trials.sum()), {"brier": float(brier), "log_loss": float(loss)})
            calibration.extend(_calibration(dict(base, split=part), predicted, captures, trials, 1))
    return scores, confusion, calibration
