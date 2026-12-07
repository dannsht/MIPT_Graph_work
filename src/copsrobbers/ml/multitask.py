"""Opt-in shared graph encoder with three masked regression heads."""

from collections import defaultdict
from time import perf_counter

import joblib
import numpy as np

from copsrobbers.datasets.writer import write_rows
from copsrobbers.ml.extended_data import ablation_columns
from copsrobbers.ml.gnn import fit_multitask_gnn, predict_multitask_gnn
from copsrobbers.ml.models import ModelUnavailable

TARGETS = ("c", "c_L", "gamma")
PREDICTION_FIELDS = ("model_id", "split_id", "protocol", "split", "graph_id", "group_id", "target", "label_available",
                     "y_true", "y_pred_raw", "y_pred_discrete", "y_pred_constrained", "raw_order_violation",
                     "discrete_order_violation", "independent_model_id", "y_pred_independent")
METRIC_FIELDS = ("model_id", "split_id", "protocol", "split", "target", "n_labeled_graphs", "n_labeled_groups",
                 "mae_raw", "mae_discrete", "mae_constrained", "mae_independent", "n_independent_compared",
                 "raw_order_violation_rate", "discrete_order_violation_rate", "constrained_order_violation_rate")
MODEL_FIELDS = ("model_id", "split_id", "protocol", "device", "status", "architecture", "variant", "training_wall_s", "best_epoch",
                "epochs_completed", "n_train", "n_validation", "n_test", "validation_mae_constrained", "reason")


def project_counts(raw, orders):
    integer = np.clip(np.floor(raw + .5).astype(int), 1, np.asarray(orders)[:, None])
    return integer, np.sort(integer, axis=1)


def _observations(truth, records, rows, parts):
    for i, target in enumerate(TARGETS):
        group_counts = defaultdict(set)
        for j, row in enumerate(rows):
            if np.isfinite(truth[j, i]):
                group_counts[parts[j]].add(records[row["graph_id"]]["group_id"])
        yield target, {part: len(group_counts[part]) for part in ("train", "validation", "test")}


def _summaries(base, rows, records, parts, truth, raw, comparison, independent_id):
    discrete, constrained = project_counts(raw, [row["n_vertices"] for row in rows])
    raw_violations = (raw[:, :-1] > raw[:, 1:]).any(axis=1)
    discrete_violations = (discrete[:, :-1] > discrete[:, 1:]).any(axis=1)
    predictions, scores = [], []
    for i, target in enumerate(TARGETS):
        for j, row in enumerate(rows):
            graph = row["graph_id"]
            available = bool(np.isfinite(truth[j, i]))
            predictions.append(dict(base, graph_id=graph, group_id=records[graph]["group_id"], split=parts[j], target=target,
                                    label_available=available, y_true=int(truth[j, i]) if available else None,
                                    y_pred_raw=float(raw[j, i]), y_pred_discrete=int(discrete[j, i]),
                                    y_pred_constrained=int(constrained[j, i]), raw_order_violation=bool(raw_violations[j]),
                                    discrete_order_violation=bool(discrete_violations[j]), independent_model_id=independent_id,
                                    y_pred_independent=comparison.get((independent_id, target, graph))))
        for part in ("train", "validation", "test"):
            eligible = (parts == part) & np.isfinite(truth[:, i])
            indexes = np.flatnonzero(eligible)
            if not len(indexes):
                continue
            independent = [(j, comparison[(independent_id, target, rows[j]["graph_id"])]) for j in indexes
                           if (independent_id, target, rows[j]["graph_id"]) in comparison]
            estimate = {variant: float(np.mean(np.abs(prediction[eligible, i] - truth[eligible, i])))
                        for variant, prediction in (("raw", raw), ("discrete", discrete), ("constrained", constrained))}
            scores.append(dict(base, split=part, target=target, n_labeled_graphs=len(indexes),
                               n_labeled_groups=len({records[rows[j]["graph_id"]]["group_id"] for j in indexes}),
                               mae_raw=estimate["raw"], mae_discrete=estimate["discrete"], mae_constrained=estimate["constrained"],
                               mae_independent=(float(np.mean([abs(value - truth[j, i]) for j, value in independent]))
                                                if independent else None), n_independent_compared=len(independent),
                               raw_order_violation_rate=float(np.mean(raw_violations[parts == part])),
                               discrete_order_violation_rate=float(np.mean(discrete_violations[parts == part])),
                               constrained_order_violation_rate=0.0))
    return predictions, scores


def experiment_multitask(output, options, prepared, metadata, independent_predictions):
    from copsrobbers.ml.extended import _atomic, _save_bundle

    comparison = {(row["model_id"], row["target"], row["graph_id"]): row["y_pred"] for row in independent_predictions
                  if row["target"] in TARGETS}
    labels = [{row["graph_id"]: row["y_true"] for row in prepared["targets"][target]} for target in TARGETS]
    candidates = set().union(*(label.keys() for label in labels))
    rows = [row for row in prepared["graph_rows"] if row["graph_id"] in candidates]
    truth = np.asarray([[label.get(row["graph_id"], np.nan) for label in labels] for row in rows], dtype=float)
    values = [prepared["values"][row["graph_id"]] for row in rows]
    predictions, scores, models, summary = [], [], [], {}
    for protocol, split in prepared["protocols"].items():
        if split["status"] != "prepared" or not rows:
            summary[protocol] = dict(status="insufficient_data", reason="No usable shared graph split")
            continue
        records = {row["graph_id"]: row for row in split["records"]}
        parts = np.asarray([records[row["graph_id"]]["split"] for row in rows])
        counts = dict(_observations(truth, records, rows, parts))
        minimum = options["min_train_groups"], options["min_eval_groups"]
        if any(groups["train"] < minimum[0] or min(groups["validation"], groups["test"]) < minimum[1]
               for groups in counts.values()):
            summary[protocol] = dict(status="insufficient_data", labeled_groups=counts)
            continue
        best = None
        for architecture in options["gnn"]["architectures"]:
            for variant in options["gnn"]["variants"]:
                model_id = f"{protocol}_{architecture}_{variant}_multitask"
                base = dict(model_id=model_id, split_id=split["split_id"], protocol=protocol)
                fields = ablation_columns(prepared["columns"], "all") if variant == "global" else []
                path = output / "checkpoints" / "multitask" / f"{model_id}.joblib"
                started = perf_counter()
                try:
                    if path.is_file():
                        bundle, elapsed = joblib.load(path)
                    else:
                        bundle = fit_multitask_gnn(architecture, variant, fields, rows, values, truth, parts,
                                                   prepared["graphs"], options)
                        elapsed = perf_counter() - started
                        _atomic(path, lambda temporary: joblib.dump((bundle, elapsed), temporary))
                except ModelUnavailable as exc:
                    models.append(dict(base, architecture=architecture, variant=variant, status="unavailable", reason=str(exc)))
                    continue
                raw = predict_multitask_gnn(bundle, rows, values, prepared["graphs"])
                independent_id = f"{protocol}_{architecture}_{variant}"
                result, metrics = _summaries(base, rows, records, parts, truth, raw, comparison, independent_id)
                predictions.extend(result)
                scores.extend(metrics)
                validation_mae = float(np.mean([row["mae_constrained"] for row in metrics if row["split"] == "validation"]))
                models.append(dict(base, architecture=architecture, variant=variant, status="trained", device=bundle["device"],
                                   best_epoch=bundle["best_epoch"], epochs_completed=bundle["epochs_completed"],
                                   training_wall_s=elapsed, validation_mae_constrained=validation_mae,
                                   **{f"n_{part}": int(np.sum(parts == part)) for part in ("train", "validation", "test")}))
                rank = validation_mae, model_id
                if best is None or rank < best[0]:
                    best = rank, bundle, base
        if best:
            _, bundle, base = best
            bundle.update(base, task_id="multitask", target_spec={"name": "multitask"},
                          feature_profile=metadata["feature_profile"], feature_master_seed=metadata["feature_master_seed"])
            _save_bundle(output / "multitask" / f"best_{protocol}", bundle)
            summary[protocol] = dict(status="trained", **base)
        else:
            summary[protocol] = dict(status="unavailable", reason="No configured joint model could be trained")
    write_rows(output / "multitask_predictions.csv", PREDICTION_FIELDS, predictions)
    write_rows(output / "multitask_metrics.csv", METRIC_FIELDS, scores)
    write_rows(output / "multitask_models.csv", MODEL_FIELDS, models)
    return summary


def predict_joint(bundle, sources, rows, values, graphs, output):
    raw = predict_multitask_gnn(bundle, rows, values, graphs)
    discrete, constrained = project_counts(raw, [row["n_vertices"] for row in rows])
    fields = ("model_id", "graph_id", "source", "target", "y_pred_raw", "y_pred_discrete", "y_pred_constrained",
              "raw_order_violation", "discrete_order_violation")
    raw_violations = (raw[:, :-1] > raw[:, 1:]).any(axis=1)
    discrete_violations = (discrete[:, :-1] > discrete[:, 1:]).any(axis=1)
    results = [dict(model_id=bundle["model_id"], graph_id=row["graph_id"], source=source, target=target,
                    y_pred_raw=float(raw[i, j]), y_pred_discrete=int(discrete[i, j]), y_pred_constrained=int(constrained[i, j]),
                    raw_order_violation=bool(raw_violations[i]), discrete_order_violation=bool(discrete_violations[i]))
               for i, (row, source) in enumerate(zip(rows, sources)) for j, target in enumerate(TARGETS)]
    write_rows(output, fields, results)
    return len(results)
