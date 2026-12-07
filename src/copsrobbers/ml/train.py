"""CPU model baselines and an inference pipeline based on graph structure."""

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from copsrobbers.analysis.plots import save_figure, plt
from copsrobbers.datasets.export import GRAPH_FIELDS
from copsrobbers.datasets.validate import load_table, unique
from copsrobbers.datasets.writer import write_rows
from copsrobbers.experiments.config import load_yaml, positive, require
from copsrobbers.game.rules import Board
from copsrobbers.graphs.features import STRUCTURAL, extract
from copsrobbers.graphs.storage import graph_id, read_graph_tables, read_import
from copsrobbers.identity import digest, seed
from copsrobbers.ml.evaluate import confusion_rows, metrics, projection
from copsrobbers.ml.split import graph_groups, make_split, ood_ids

DEFAULT_ML = dict(
    target="c_L", seed=42, fractions=[0.7, 0.15, 0.15], protocols=["iid", "ood"],
    ood=dict(n=[], families=[], p_ranges=[], alpha_ranges=[]),
    verify_isomorphism_max_n=40, min_train_groups=12, min_eval_groups=4, min_class_groups=3,
    rare_class_policy="reject", permutation_repeats=5, tree_count=120, boosting_iterations=100,
)
SPLIT_FIELDS = ("split_id", "graph_id", "group_id", "split", "protocol", "seed")
PREDICTION_FIELDS = ("model_id", "split_id", "graph_id", "target", "mode", "k", "y_true", "y_pred_raw", "y_pred",
                     "lb", "ub", "absolute_error", "split")
METRIC_FIELDS = ("model_id", "split_id", "target", "split", "grouping", "group_value", "metric", "value", "n_samples", "variant")
IMPORTANCE_FIELDS = ("model_id", "feature", "method", "importance", "importance_std", "n_repeats")
CONFUSION_FIELDS = ("model_id", "split_id", "target", "split", "variant", "y_true", "y_pred", "count")
TARGETS = {"c_L": "c_L_status", "c": "c_status", "gap_lazy": None}


def ml_config(path):
    supplied = load_yaml(path)
    require(isinstance(supplied, dict) and set(supplied) <= set(DEFAULT_ML), "Unknown or invalid ML configuration")
    opts = {**DEFAULT_ML, **supplied}
    require(isinstance(opts["ood"], dict) and set(opts["ood"]) <= set(DEFAULT_ML["ood"]), "Invalid OOD rules")
    opts["ood"] = {**DEFAULT_ML["ood"], **opts["ood"]}
    require(opts["target"] in TARGETS, "target must be one of c_L, c or gap_lazy")
    require(isinstance(opts["protocols"], list) and opts["protocols"] and set(opts["protocols"]) <= {"iid", "ood"}
            and len(set(opts["protocols"])) == len(opts["protocols"]), "Choose distinct protocols iid and/or ood")
    ratios = opts["fractions"]
    require(isinstance(ratios, list) and len(ratios) == 3 and all(type(v) in (float, int) and 0 < v < 1 for v in ratios)
            and abs(sum(ratios) - 1) < 1e-8, "fractions must contain three positive proportions summing to one")
    require(opts["rare_class_policy"] in {"train_only", "reject"}, "Invalid rare_class_policy")
    for key in ("seed", "verify_isomorphism_max_n", "permutation_repeats"):
        positive(opts[key], key, 0)
    for key in ("min_train_groups", "min_eval_groups", "min_class_groups", "tree_count", "boosting_iterations"):
        positive(opts[key], key)
    require(opts["min_class_groups"] >= 3, "min_class_groups must be at least three")
    for key in ("p_ranges", "alpha_ranges"):
        require(isinstance(opts["ood"][key], list), f"Invalid {key}")
        for bounds in opts["ood"][key]:
            require(isinstance(bounds, list) and len(bounds) == 2 and all(type(v) in (float, int) for v in bounds)
                    and 0 <= bounds[0] <= bounds[1] <= 1, f"Invalid {key} bounds")
    require(isinstance(opts["ood"]["n"], list), "ood.n must be a list")
    for value in opts["ood"]["n"]:
        positive(value, "ood.n")
    require(isinstance(opts["ood"]["families"], list) and all(isinstance(v, str) for v in opts["ood"]["families"]),
            "ood.families must be a list of graph family names")
    return opts


def _upper(rows, target):
    upper = np.asarray([row["domination_greedy_ub"] for row in rows], dtype=int)
    return upper - 1 if target == "gap_lazy" else upper


def _lower(target):
    return 0 if target == "gap_lazy" else 1


def _target_options(x, opts):
    yield "most_frequent", [], DummyClassifier(strategy="most_frequent")
    yield "median", [], DummyRegressor(strategy="median")
    yield "structural_midpoint", [], None
    estimators = {
        "logistic": lambda: (StandardScaler(), LogisticRegression(max_iter=1500, class_weight="balanced",
                                                                 random_state=opts["seed"])),
        "random_forest": lambda: (RandomForestClassifier(n_estimators=opts["tree_count"], class_weight="balanced",
                                                         random_state=opts["seed"], n_jobs=1),),
        "hist_gradient": lambda: (HistGradientBoostingClassifier(max_iter=opts["boosting_iterations"], min_samples_leaf=5,
                                                                 class_weight="balanced", random_state=opts["seed"]),),
        "ordinal_regression": lambda: (HistGradientBoostingRegressor(max_iter=opts["boosting_iterations"], min_samples_leaf=5,
                                                                     random_state=opts["seed"]),),
    }
    for name in estimators:
        for with_bound in (False, True):
            features = [field for field in STRUCTURAL if field in x.columns
                        and (field != "domination_greedy_ub" or with_bound)]
            estimator = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), *estimators[name]())
            yield name + ("_with_domination" if with_bound else "_without_domination"), features, estimator


def _matrix(rows):
    # Allowlist excludes every identifier, solver outcome, target and cost.
    return pd.DataFrame([{field: row.get(field) for field in STRUCTURAL} for row in rows], columns=STRUCTURAL, dtype=float)


def _input(x, columns):
    return x[columns] if columns else np.zeros((len(x), 1))


def _raw(estimator, features, x, upper, target):
    if estimator is None:
        return (_lower(target) + upper) / 2
    return estimator.predict(_input(x, features))


def _project(raw, upper, target):
    lower = _lower(target)
    return projection(np.asarray(raw) + (1 - lower), upper + (1 - lower)) - (1 - lower)


def _metrics(truth, predicted, upper, target):
    lower = _lower(target)
    if lower == 1:
        return metrics(truth, predicted, upper)
    return metrics(truth + 1, predicted + 1, upper + 1)


def _grouped_metrics(base, rows, parts, truth, raw, projected, upper, target):
    for part in ("train", "validation", "test"):
        groups = {("all", "all"): []}
        for i, row in enumerate(rows):
            if parts[i] != part:
                continue
            groups["all", "all"].append(i)
            density_bin = min(9, int(row["density"] * 10))
            for name, value in (("n_vertices", str(row["n_vertices"])),
                                ("density_bin", f"{density_bin / 10:.1f}-{(density_bin + 1) / 10:.1f}"),
                                ("target_class", str(truth[i]))):
                groups.setdefault((name, value), []).append(i)
        for variant, prediction in (("raw", raw), ("projected", projected)):
            for (name, value), indexes in groups.items():
                if indexes:
                    for metric, measure in _metrics(truth[indexes], prediction[indexes], upper[indexes], target).items():
                        yield dict(base, split=part, grouping=name, group_value=value, variant=variant, metric=metric,
                                   value=measure, n_samples=len(indexes))


def _dataset_signature(path):
    parts = {}
    for name in ("graph_dataset.csv", "graphs.csv", "edges.csv", "graph_samples.csv", "config.yaml", "environment.json"):
        file = Path(path) / name
        if file.is_file():
            with file.open("rb") as stream:
                parts[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return parts


def _exact(row, target):
    if row[target] is None or row["feature_status"] != "completed" or row["domination_greedy_ub"] is None:
        return False
    status = TARGETS[target]
    return row[status] == "exact" if status else row["c_status"] == row["c_L_status"] == "exact"


def train(data_dir, config_path, output):
    from copsrobbers.ml.extended_config import uses_extended

    supplied = load_yaml(config_path)
    if uses_extended(supplied):
        from copsrobbers.ml.extended import train_extended

        return train_extended(data_dir, supplied, output)
    opts, output = ml_config(config_path), Path(output)
    target = opts["target"]
    all_rows = load_table(data_dir, "graph_dataset", GRAPH_FIELDS)
    unique(all_rows, "graph_id")
    rows = [row for row in all_rows if _exact(row, target)]
    samples = load_table(data_dir, "graph_samples")
    signature = _dataset_signature(data_dir)
    source = load_yaml(Path(data_dir) / "config.yaml")
    profile, master_seed = source["features"], source["master_seed"]
    metadata = dict(dataset_files=signature, dataset_version=digest(signature), target=target,
                    feature_profile=profile, feature_master_seed=master_seed, sklearn_version=sklearn.__version__,
                    n_graphs=len(all_rows), n_eligible=len(rows), protocols={}, config=opts,
                    isomorphism_method=f"Canonical or verified isomorphism through n={opts['verify_isomorphism_max_n']}; WL above")
    manifest = output / "training_manifest.json"
    if manifest.exists():
        existing = json.loads(manifest.read_text(encoding="utf-8"))
        require(existing["dataset_version"] == metadata["dataset_version"] and existing["config"] == opts,
                "The model directory belongs to another dataset or configuration")
    output.mkdir(parents=True, exist_ok=True)
    (output / "config.yaml").write_text(yaml.safe_dump(opts, sort_keys=False), encoding="utf-8")
    splits, predictions, scores, importance, confusion = [], [], [], [], []
    selected = {}
    if rows:
        eligible = {row["graph_id"] for row in rows}
        holdout = ood_ids(samples, opts["ood"]) if "ood" in opts["protocols"] else set()
        extra_holdout = holdout - eligible
        ood_rows = [*rows, *(row for row in all_rows if row["graph_id"] in extra_holdout)]
        wanted = {row["graph_id"] for row in ood_rows if row["n_vertices"] <= opts["verify_isomorphism_max_n"]}
        graphs = {key: graph for key, graph in read_graph_tables(data_dir) if key in wanted}
        matrix = _matrix(rows)
        true = np.asarray([row[target] for row in rows], dtype=int)
        upper = _upper(rows, target)
        require(bool(np.all((true >= _lower(target)) & (true <= upper))), "A true label violates its structural bounds")
        for protocol in opts["protocols"]:
            groups = graph_groups(ood_rows if protocol == "ood" else rows, graphs, opts["verify_isomorphism_max_n"])
            try:
                records, stats = make_split(rows, groups, target, opts, protocol, holdout)
            except ValueError as exc:
                metadata["protocols"][protocol] = dict(status="insufficient_data", reason=str(exc))
                continue
            splits.extend(records)
            parts = np.array([record["split"] for record in records])
            train_mask, val_mask = parts == "train", parts == "validation"
            split_id = records[0]["split_id"]
            best = best_fitted = None
            with threadpool_limits(limits=1):
                for name, features, estimator in _target_options(matrix, opts):
                    model_id = f"{protocol}_{name}"
                    if estimator is not None:
                        estimator.fit(_input(matrix.loc[train_mask], features), true[train_mask])
                    raw = np.atleast_1d(_raw(estimator, features, matrix, upper, target))
                    projected = _project(raw, upper, target)
                    base = dict(model_id=model_id, split_id=split_id, target=target)
                    for i, row in enumerate(rows):
                        predictions.append(dict(base, graph_id=row["graph_id"], y_true=int(true[i]),
                                                y_pred_raw=float(raw[i]), y_pred=int(projected[i]),
                                                lb=_lower(target), ub=int(upper[i]),
                                                absolute_error=int(abs(true[i] - projected[i])), split=parts[i]))
                    scores.extend(_grouped_metrics(base, rows, parts, true, raw, projected, upper, target))
                    for part in ("validation", "test"):
                        mask = parts == part
                        for variant, pred in (("raw", raw), ("projected", projected)):
                            confusion.extend(confusion_rows(dict(base, split=part, variant=variant), true[mask], pred[mask]))
                    check = _metrics(true[val_mask], projected[val_mask], upper[val_mask], target)
                    rank = (check["mae"], -check["macro_f1"], model_id)
                    if best is None or rank < best[0]:
                        best = rank, features, estimator
                    if features and (best_fitted is None or rank < best_fitted[0]):
                        best_fitted = rank, features, estimator
                fitted_rank, fitted_features, fitted_estimator = best_fitted
                if opts["permutation_repeats"]:
                    result = permutation_importance(
                        fitted_estimator, matrix.loc[val_mask, fitted_features], true[val_mask], scoring="neg_mean_absolute_error",
                        n_repeats=opts["permutation_repeats"], random_state=opts["seed"], n_jobs=1,
                    )
                    importance.extend(dict(model_id=fitted_rank[2], feature=field, method="validation_permutation_neg_mae",
                                           importance=float(avg), importance_std=float(std), n_repeats=opts["permutation_repeats"])
                                      for field, avg, std in zip(fitted_features, result.importances_mean, result.importances_std))
            rank, features, estimator = best
            common = dict(target=target, split_id=split_id, feature_profile=profile, feature_master_seed=master_seed,
                          dataset_version=metadata["dataset_version"])
            bundle = dict(model_id=rank[2], estimator=estimator, features=features, **common)
            _save_model(output / f"best_{protocol}", bundle)
            if rank != fitted_rank:
                _save_model(output / f"best_learned_{protocol}",
                            dict(model_id=fitted_rank[2], estimator=fitted_estimator, features=fitted_features, **common))
            selected[protocol] = bundle
            metadata["protocols"][protocol] = dict(status="trained", split_id=split_id, model_id=rank[2],
                                                  best_learned_model_id=fitted_rank[2], **stats)
    else:
        metadata["protocols"] = {name: dict(status="insufficient_data", reason="No usable exact labels")
                                 for name in opts["protocols"]}
    for name, fields, records in (
        ("ml_splits", SPLIT_FIELDS, splits), ("ml_predictions", PREDICTION_FIELDS, predictions),
        ("ml_metrics", METRIC_FIELDS, scores), ("feature_importance", IMPORTANCE_FIELDS, importance),
        ("confusion_matrix", CONFUSION_FIELDS, confusion),
    ):
        write_rows(output / f"{name}.csv", fields, records)
    manifest.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    (output / "training.log").write_text("\n".join(f"{key} {json.dumps(value)}"
                                                     for key, value in metadata["protocols"].items()) + "\n", encoding="utf-8")
    if not selected:
        reasons = "; ".join(detail["reason"] for detail in metadata["protocols"].values())
        raise ValueError(f"No ML model trained: {reasons}. See {manifest}")
    best_protocol = "iid" if "iid" in selected else next(iter(selected))
    _save_model(output / "best", selected[best_protocol])
    _plot_metrics(output, scores, confusion, selected)
    return metadata


def _save_model(destination, bundle):
    destination.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, destination / "pipeline.joblib")
    (destination / "model.json").write_text(
        json.dumps({key: value for key, value in bundle.items() if key != "estimator"}, indent=2), encoding="utf-8",
    )


def _plot_metrics(output, scores, confusion, selected):
    figure, axes = plt.subplots(1, len(selected), figsize=(6 * len(selected), 5), squeeze=False)
    for axis, (protocol, model) in zip(axes[0], selected.items()):
        test = [row for row in scores if row["split_id"] == model["split_id"] and row["split"] == "test"
                and row["grouping"] == "all" and row["metric"] == "mae" and row["variant"] == "projected"]
        axis.barh([row["model_id"].removeprefix(protocol + "_") for row in test], [row["value"] for row in test])
        axis.set(xlabel="Mean absolute error in cops", title=f"{protocol.upper()} test")
    save_figure(figure, output, "test_mae")
    figure, axes = plt.subplots(1, len(selected), figsize=(4.5 * len(selected), 4), squeeze=False)
    for axis, (protocol, model) in zip(axes[0], selected.items()):
        test = [row for row in confusion if row["model_id"] == model["model_id"]
                and row["split"] == "test" and row["variant"] == "projected"]
        labels = sorted({row["y_true"] for row in test} | {row["y_pred"] for row in test})
        counts = {(row["y_true"], row["y_pred"]): row["count"] for row in test}
        matrix = [[counts.get((a, b), 0) for b in labels] for a in labels]
        peak = max(counts.values())
        axis.imshow(matrix, cmap="Blues", vmin=0, vmax=peak)
        for i, a in enumerate(labels):
            for j, b in enumerate(labels):
                count = counts[a, b]
                axis.text(j, i, count, color="white" if count > peak * 0.6 else "black",
                          ha="center", va="center")
        axis.set(xticks=range(len(labels)), xticklabels=labels, yticks=range(len(labels)), yticklabels=labels,
                 xlabel="Predicted count", ylabel="Exact count", title=f"{protocol.upper()} test")
    save_figure(figure, output, "confusion_matrix")


def predict(model, graph_inputs, output, simulation_data=None):
    model_path = Path(model)
    bundle = joblib.load(model_path / "pipeline.joblib" if model_path.is_dir() else model_path)
    if "target_spec" in bundle:
        from copsrobbers.ml.extended import predict_extended

        return predict_extended(bundle, graph_inputs, output, simulation_data)
    sources, rows = [], []
    for source, graph in read_import(graph_inputs):
        key = graph_id(graph)
        sources.append((source, key))
        value = extract(Board(graph), bundle["feature_profile"], seed(bundle["feature_master_seed"], "features", key))
        rows.append(value)
    require(bool(rows), "No graphs to predict")
    target = bundle["target"]
    upper = _upper(rows, target)
    matrix = _matrix(rows)
    with threadpool_limits(limits=1):
        raw = _raw(bundle["estimator"], bundle["features"], matrix, upper, target)
    discrete = _project(raw, upper, target)
    records = [dict(model_id=bundle["model_id"], graph_id=key, source=source, target=target,
                    y_pred_raw=float(raw[i]), y_pred=int(discrete[i]), lb=_lower(target), ub=int(upper[i]))
               for i, (source, key) in enumerate(sources)]
    write_rows(output, ("model_id", "graph_id", "source", "target", "y_pred_raw", "y_pred", "lb", "ub"), records)
    return len(records)
