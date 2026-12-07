"""Prepare and train independent targets on shared, frozen graph splits."""

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from time import perf_counter
from uuid import uuid4

import joblib
import numpy as np
import yaml
from scipy.stats import spearmanr
from threadpoolctl import threadpool_limits

from copsrobbers.datasets.schema import FIELDS
from copsrobbers.datasets.writer import write_rows
from copsrobbers.experiments.checkpoint import writer_lock
from copsrobbers.experiments.config import load_yaml, require
from copsrobbers.experiments.runner import code_hash
from copsrobbers.graphs.storage import graph_id, read_import
from copsrobbers.identity import digest, json_text, seed
from copsrobbers.ml.extended_config import extended_config
from copsrobbers.ml.extended_data import (
    ABLATIONS, BASE_FIELDS, CLASSIFICATION, SPLIT_FIELDS, ablation_columns, infer_features, optional_table, prepare, probe_values,
)
from copsrobbers.ml.extended_scores import CALIBRATION_FIELDS, CONFUSION_FIELDS, METRIC_FIELDS, project, score_predictions
from copsrobbers.ml.models import ModelUnavailable, fit_classical, matrix, native_shap, predict_classical

PREDICTION_FIELDS = (*BASE_FIELDS, "model_id", "split_id", "split", "y_pred_raw", "y_pred", "absolute_error",
                     "class_probabilities_json")
IMPORTANCE_FIELDS = ("task_id", "model_id", "split_id", "feature", "method", "importance", "importance_std", "n_repeats")
CORRELATION_FIELDS = ("task_id", "split_id", "feature", "spearman_r", "n_train")
ABLATION_FIELDS = ("task_id", "target", "model_id", "split_id", "protocol", "feature_set", "backend", "device", "status",
                   "n_features", "validation_mae", "test_mae", "validation_macro_f1", "test_macro_f1",
                   "mean_feature_wall_s", "training_wall_s", "reason")
CONSISTENCY_FIELDS = ("split_id", "split", "graph_id", "c_raw", "c_L_raw", "gamma_raw", "raw_violation",
                      "c_independent", "c_L_independent", "gamma_independent", "independent_violation",
                      "c_consistent", "c_L_consistent", "gamma_consistent", "c_true", "c_L_true", "gamma_true")
CONSISTENCY_METRIC_FIELDS = ("split_id", "split", "variant", "target", "n_graphs", "mae", "invariant_violation_rate")


def _atomic(path, callback):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        callback(temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _write_json(path, value):
    _atomic(path, lambda temporary: temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8"))


def _signature(data):
    dataset = {}
    for name in sorted({"config.yaml", "environment.json", "graph_dataset.csv", *(f"{name}.csv" for name in FIELDS)}):
        path = Path(data) / name
        if path.is_file():
            with path.open("rb") as stream:
                dataset[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return dataset


def _prepared(data, supplied, output):
    options = extended_config(supplied)
    source = load_yaml(Path(data) / "config.yaml")
    if options["probe"] and source.get("simulation", {}).get("robber_start") == "hardest":
        raise ValueError("An observation probe cannot use exact ranks for the robber start")
    dataset = _signature(data)
    provenance = dict(dataset_files=dataset, dataset_version=digest(dataset), code_sha256=code_hash(), config=options,
                      feature_profile=source["features"], feature_master_seed=source["master_seed"])
    path = output / "preparation_manifest.json"
    if path.exists():
        previous = json.loads(path.read_text(encoding="utf-8"))
        if any(previous[key] != provenance[key] for key in ("dataset_version", "code_sha256", "config")):
            raise ValueError("The ML output directory belongs to another dataset, code or configuration")
    prepared = prepare(data, options)
    metadata = dict(provenance, n_graphs=len(prepared["graph_rows"]),
                    n_eligible=len({row["graph_id"] for row in prepared["dataset"]}),
                    n_task_rows=len(prepared["dataset"]),
                    protocols={key: {name: value for name, value in item.items() if name != "records"}
                               for key, item in prepared["protocols"].items()},
                    targets={task: len(rows) for task, rows in prepared["targets"].items()})
    write_rows(output / "ml_dataset.csv", (*BASE_FIELDS, *prepared["columns"]), prepared["dataset"])
    write_rows(output / "ml_splits.csv", SPLIT_FIELDS, prepared["splits"])
    _write_json(path, metadata)
    _atomic(output / "config.yaml", lambda temporary: temporary.write_text(yaml.safe_dump(options, sort_keys=False), encoding="utf-8"))
    return options, prepared, metadata


def prepare_ml(data, config, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with writer_lock(output):
        _, _, metadata = _prepared(data, load_yaml(config), output)
    return metadata


def _grids(options, columns):
    for name in options["models"]:
        level = "degree" if name == "degree_baseline" else "all"
        yield name, level, [] if name == "dummy" else ablation_columns(columns, level), "tabular", None
    for level in options["ablations"]:
        name = options["ablation_model"]
        if level == "all" and name in options["models"]:
            continue
        yield name, level, ablation_columns(columns, level), "tabular", None
    if options["probe"] and any(column.startswith("simulation__") for column in columns):
        yield options["ablation_model"], "with_simulation", ablation_columns(columns, "with_simulation"), "tabular", None
    for architecture in options["gnn"]["architectures"]:
        for variant in options["gnn"]["variants"]:
            yield architecture, variant, ablation_columns(columns, "all") if variant == "global" else [], "gnn", variant


def _supported(rows, records, name, options):
    groups = defaultdict(set)
    classes = defaultdict(set)
    for row in rows:
        record = records[row["graph_id"]]
        part = record["split"]
        groups[part].add(record["group_id"])
        if part == "train":
            classes[row["y_true"]].add(record["group_id"])
    counts = {part: len(groups[part]) for part in ("train", "validation", "test")}
    if counts["train"] < options["min_train_groups"] or min(counts["validation"], counts["test"]) < options["min_eval_groups"]:
        return f"Insufficient labeled groups for target, partition counts {counts}"
    if name in CLASSIFICATION and len(classes) < 2:
        return "Fewer than two classes in the training partition"
    rare = {label: len(items) for label, items in classes.items() if len(items) < options["min_class_groups"]}
    if name in CLASSIFICATION and rare and options["rare_class_policy"] == "reject":
        return f"Insufficient independent training groups for classes {rare}"
    return None


def _fit_result(model, variant, backend, features, options, target, rows, values, meta, parts, graphs, base, times):
    train_mask = parts == "train"
    validation = parts == "validation"
    true = np.asarray([row["y_true"] for row in rows])
    classification = target["name"] in CLASSIFICATION
    started = perf_counter()
    if backend == "gnn":
        from copsrobbers.ml.gnn import fit_gnn

        bundle = fit_gnn(model, variant, features, rows, values, true, parts, graphs, classification, options)
    else:
        bundle = fit_classical(model, features, [row for row, keep in zip(values, train_mask) if keep], true[train_mask],
                               classification, options)
    elapsed = perf_counter() - started
    raw, probabilities = _apply(bundle, rows, values, graphs)
    projected = project(raw, target, meta)
    scores, confusion, calibration = score_predictions(base, target, rows, meta, parts, raw, projected, probabilities,
                                                         bundle["classes"])
    metric = lambda segment, name: next((row["value"] for row in scores if row["split"] == segment
                                         and row["metric"] == name and row["variant"] == "projected"
                                         and row["grouping"] == "all"), None)
    predictions = [dict(row, **{key: base[key] for key in ("model_id", "split_id")}, split=part,
                        y_pred_raw=float(raw[i]), y_pred=float(projected[i]), absolute_error=float(abs(true[i] - projected[i])),
                        class_probabilities_json=json_text({int(label): float(probabilities[i, j])
                                                           for j, label in enumerate(bundle["classes"])})
                        if probabilities is not None else None) for i, (row, part) in enumerate(zip(rows, parts))]
    importance = []
    if backend == "tabular" and features:
        validation_rows = [values[i].copy() for i in np.flatnonzero(validation)]
        if options["permutation_repeats"]:
            rng = np.random.default_rng(options["seed"])
            baseline = float(np.mean(abs(raw[validation] - true[validation])))
            for field in features:
                sample = [row.get(field) for row in validation_rows]
                changes = []
                for _ in range(options["permutation_repeats"]):
                    shuffled = rng.permutation(len(sample))
                    transformed = [dict(row, **{field: sample[int(j)]}) for row, j in zip(validation_rows, shuffled)]
                    alternate, _ = predict_classical(bundle, transformed)
                    changes.append(float(np.mean(abs(alternate - true[validation]))) - baseline)
                importance.append(dict(task_id=base["task_id"], model_id=base["model_id"], split_id=base["split_id"],
                                       feature=field, method="validation_permutation_mae", importance=fmean(changes),
                                       importance_std=float(np.std(changes)), n_repeats=len(changes)))
        if options["native_shap"]:
            contributions = native_shap(bundle, validation_rows)
            if contributions is not None:
                importance.extend(dict(task_id=base["task_id"], model_id=base["model_id"], split_id=base["split_id"],
                                       feature=field, method="validation_native_shap_mean_absolute", importance=float(value))
                                  for field, value in zip(features, contributions))
    ablation = dict(base, feature_set=variant, backend=backend, device=bundle.get("device", "cpu"), status="trained",
                    n_features=len(features), validation_mae=metric("validation", "mae"), test_mae=metric("test", "mae"),
                    validation_macro_f1=metric("validation", "macro_f1"), test_macro_f1=metric("test", "macro_f1"),
                    training_wall_s=elapsed, mean_feature_wall_s=times)
    return dict(bundle=bundle, predictions=predictions, scores=scores, confusion=confusion, calibration=calibration,
                importance=importance, ablation=ablation)


def _apply(bundle, rows, values, graphs):
    if bundle["backend"] == "gnn":
        from copsrobbers.ml.gnn import predict_gnn

        return predict_gnn(bundle, rows, values, graphs)
    return predict_classical(bundle, values)


def _feature_cost(meta, timings, level, backend, columns):
    if not columns and backend != "gnn":
        return 0
    depth = ABLATIONS.index(level) if level in ABLATIONS else (6 if level in {"global", "with_simulation"} else 0)
    groups = [] if level == "topology" else ["basic"]
    if backend == "gnn" and level != "topology":
        groups.append("nodes")
    if depth >= 2:
        groups.extend(("legacy", "structural"))
    groups.extend(group for i, group in enumerate(("expansion", "coverage", "expensive"), 3) if depth >= i)
    if level == "with_simulation":
        groups.append("probe")
    measured = [sum(timings[row["graph_id"]][group] for group in groups if group in timings[row["graph_id"]])
                for row in meta if any(group in timings[row["graph_id"]] for group in groups)]
    return fmean(measured) if measured else None


def _correlations(base, rows, values, columns, parts):
    true = np.asarray([row["y_true"] for row in rows])[parts == "train"]
    x = matrix(values, columns)[parts == "train"]
    for col, vector in zip(columns, x.T):
        available = np.isfinite(vector)
        if np.sum(available) >= 3 and np.ptp(vector[available]) and np.ptp(true[available]):
            yield dict(base, feature=col, spearman_r=float(spearmanr(vector[available], true[available]).statistic),
                       n_train=int(np.sum(available)))


def _save_bundle(path, bundle):
    _atomic(path / "pipeline.joblib", lambda temporary: joblib.dump(bundle, temporary))
    metadata = {key: value for key, value in bundle.items()
                if key not in {"estimator", "preprocessing", "classes", "state_dict", "device_state", "node_features"}}
    _write_json(path / "model.json", metadata)


def _consistency(selected):
    collected = {}
    for (_, protocol), best in selected.items():
        name = best["bundle"]["target_spec"]["name"]
        if name in {"c", "c_L", "gamma"}:
            collected[protocol, name] = {row["graph_id"]: row for row in best["predictions"]}
    result = []
    for protocol in sorted({part for part, _ in collected}):
        names = ("c", "c_L", "gamma")
        held = [collected.get((protocol, name), {}) for name in names]
        for graph in sorted(held[0].keys() & held[1].keys() & held[2].keys()):
            predictions = [part[graph] for part in held]
            row = {key: predictions[0][key] for key in ("split_id", "split", "graph_id")}
            raw = [pred["y_pred_raw"] for pred in predictions]
            clipped = [pred["y_pred"] for pred in predictions]
            row.update(raw_violation=raw != sorted(raw), independent_violation=clipped != sorted(clipped))
            for label, value, independent, adjusted, prediction in zip(names, raw, clipped, sorted(clipped), predictions):
                row.update({f"{label}_raw": value, f"{label}_independent": independent, f"{label}_consistent": adjusted,
                            f"{label}_true": prediction["y_true"]})
            result.append(row)
    return result


def _consistency_metrics(rows):
    groups = {(row["split_id"], row["split"]) for row in rows}
    for split_id, split in sorted(groups):
        selected = [row for row in rows if (row["split_id"], row["split"]) == (split_id, split)]
        for variant in ("raw", "independent", "consistent"):
            violation = fmean(row.get(f"{variant}_violation", False) for row in selected)
            for label in ("c", "c_L", "gamma"):
                yield dict(split_id=split_id, split=split, variant=variant, target=label, n_graphs=len(selected),
                           mae=fmean(abs(row[f"{label}_{variant}"] - row[f"{label}_true"]) for row in selected),
                           invariant_violation_rate=violation)


def train_extended(data, supplied, output):
    from copsrobbers.ml.extended_data import task_name

    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with writer_lock(output), threadpool_limits(limits=1):
        options, prepared, metadata = _prepared(data, supplied, output)
        meta_index = {row["graph_id"]: row for row in prepared["graph_rows"]}
        tables = {name: [] for name in ("predictions", "scores", "confusion", "calibration", "importance", "correlation", "ablation")}
        selected, statuses = {}, {}
        for target in options["targets"]:
            task = task_name(target)
            rows = prepared["targets"][task]
            values = [prepared["values"][row["graph_id"]] for row in rows]
            meta = [meta_index[row["graph_id"]] for row in rows]
            statuses[task] = {}
            for protocol, split in prepared["protocols"].items():
                if split["status"] != "prepared":
                    statuses[task][protocol] = split
                    continue
                records = {row["graph_id"]: row for row in split["records"]}
                reason = _supported(rows, records, target["name"], options)
                if reason:
                    statuses[task][protocol] = dict(status="insufficient_data", reason=reason)
                    continue
                parts = np.asarray([records[row["graph_id"]]["split"] for row in rows])
                common = dict(task_id=task, target=target["name"], split_id=split["split_id"])
                columns = prepared["columns"]
                tables["correlation"].extend(_correlations(dict(task_id=task, split_id=split["split_id"]), rows, values, columns, parts))
                best = None
                alternate = {}
                for model, level, features, backend, variant in _grids(options, columns):
                    model_id = f"{protocol}_{model}_{level}"
                    attempt = output / "checkpoints" / task / f"{model_id}.joblib"
                    base = dict(common, model_id=model_id)
                    try:
                        if attempt.is_file():
                            result = joblib.load(attempt)
                        else:
                            times = _feature_cost(meta, prepared["group_times"], level, backend, features)
                            result = _fit_result(model, level, backend, features, options, target, rows, values, meta, parts,
                                                 prepared["graphs"], base, times)
                            _atomic(attempt, lambda temporary: joblib.dump(result, temporary))
                    except ModelUnavailable as exc:
                        tables["ablation"].append(dict(base, protocol=protocol, feature_set=level, backend=backend,
                                                       n_features=len(features), status="unavailable", reason=str(exc)))
                        continue
                    for kind in ("predictions", "scores", "confusion", "calibration", "importance"):
                        tables[kind].extend(result[kind])
                    ablation = dict(result["ablation"], protocol=protocol)
                    tables["ablation"].append(ablation)
                    ranking = (ablation["validation_mae"], -(ablation["validation_macro_f1"] or 0), model_id)
                    result["bundle"].update(model_id=model_id, target_spec=target, task_id=task, split_id=split["split_id"],
                                            feature_profile=metadata["feature_profile"], feature_master_seed=metadata["feature_master_seed"],
                                            probe=options["probe"] if level == "with_simulation" else None)
                    category = "simulation" if level == "with_simulation" else ("gnn" if backend == "gnn" else None)
                    if category and (category not in alternate or ranking < alternate[category][0]):
                        alternate[category] = ranking, result["bundle"]
                    if best is None or ranking < best[0]:
                        best = ranking, result
                if best is None:
                    statuses[task][protocol] = dict(status="unavailable", reason="All configured models are unavailable for this target")
                    continue
                result = best[1]
                selected[task, protocol] = result
                _save_bundle(output / task / f"best_{protocol}", result["bundle"])
                for category, (_, bundle) in alternate.items():
                    _save_bundle(output / task / f"best_{category}_{protocol}", bundle)
                statuses[task][protocol] = dict(status="trained", model_id=best[0][2], split_id=split["split_id"])
        metadata["tasks"] = statuses
        if options["gnn"]["multitask"]:
            from copsrobbers.ml.multitask import experiment_multitask

            metadata["multitask"] = experiment_multitask(output, options, prepared, metadata, tables["predictions"])
        consistency = _consistency(selected)
        for file, fields, records in (
            ("ml_predictions", PREDICTION_FIELDS, tables["predictions"]), ("ml_metrics", METRIC_FIELDS, tables["scores"]),
            ("confusion_matrix", CONFUSION_FIELDS, tables["confusion"]), ("calibration", CALIBRATION_FIELDS, tables["calibration"]),
            ("feature_importance", IMPORTANCE_FIELDS, tables["importance"]),
            ("feature_correlation", CORRELATION_FIELDS, tables["correlation"]),
            ("ablation_results", ABLATION_FIELDS, tables["ablation"]), ("count_consistency", CONSISTENCY_FIELDS, consistency),
            ("count_consistency_metrics", CONSISTENCY_METRIC_FIELDS, _consistency_metrics(consistency)),
        ):
            write_rows(output / f"{file}.csv", fields, records)
        _write_json(output / "training_manifest.json", metadata)
        if not selected:
            raise ValueError(f"No extended ML model trained. See {output / 'training_manifest.json'}")
        first = next((key for key in selected if key[1] == "iid"), next(iter(selected)))
        _save_bundle(output / "best", selected[first]["bundle"])
    return metadata


def predict_extended(bundle, graph_inputs, output, simulation_data=None):
    sources, rows, raw_inputs, graphs = [], [], [], {}
    target = bundle["target_spec"]
    probe = bundle.get("probe")
    simulated = {}
    if probe:
        require(simulation_data is not None, "This model requires --simulation-data containing independent probe episodes")
        config = load_yaml(Path(simulation_data) / "config.yaml")
        require(config.get("simulation", {}).get("robber_start") != "hardest", "Probe prediction requires heuristic starting states")
        simulated, _ = probe_values(optional_table(simulation_data, "episodes"), probe)
    for source, graph in read_import(graph_inputs):
        key = graph_id(graph)
        sources.append(source)
        rows.append(dict(graph_id=key, n_vertices=len(graph)))
        graphs[key] = graph
        feature_seed = seed(bundle["feature_master_seed"], "features", key)
        fields = infer_features(graph, feature_seed, bundle["feature_profile"], bundle["features"])
        if probe:
            require(key in simulated, f"No matching probe episodes for graph {key}")
            fields.update(simulated[key])
        raw_inputs.append(fields)
    require(bool(rows), "No graphs to predict")
    with threadpool_limits(limits=1):
        if bundle["backend"] == "gnn_multitask":
            from copsrobbers.ml.multitask import predict_joint

            return predict_joint(bundle, sources, rows, raw_inputs, graphs, output)
        raw, _ = _apply(bundle, rows, raw_inputs, graphs)
    predicted = project(raw, target, rows)
    records = [dict(model_id=bundle["model_id"], task_id=bundle["task_id"], graph_id=row["graph_id"], source=source,
                    target=target["name"], mode=target.get("mode"), k=target.get("k"), y_pred_raw=float(raw[i]),
                    y_pred=float(predicted[i])) for i, (source, row) in enumerate(zip(sources, rows))]
    write_rows(output, ("model_id", "task_id", "graph_id", "source", "target", "mode", "k", "y_pred_raw", "y_pred"), records)
    return len(records)
