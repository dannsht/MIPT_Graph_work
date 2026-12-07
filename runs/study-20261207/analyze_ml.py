"""Use held-out predictions for evaluation and validation-only explanations."""

import argparse
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from copsrobbers.datasets.export import GRAPH_FIELDS
from copsrobbers.datasets.validate import load_table
from copsrobbers.ml.extended_data import CLASSIFICATION, DEGREES, SIZE, _features, _labels, task_name
from copsrobbers.ml.extended_scores import project
from copsrobbers.ml.models import matrix, predict_classical

from analyze_study import DATA, adjust, effect, load, rng, save, wilson
from corpus import ROOT


NAMES = ("size_density", "degree", "structural", "expansion", "coverage", "expensive")


def feature_group(field):
    if field in SIZE:
        return "size_density"
    if field in DEGREES or field.startswith("degree_"):
        return "degree"
    prefix = field.split("__", 1)[0]
    return prefix if prefix in NAMES else "structural"


def model_rank(rows):
    return rows.sort_values(["validation_mae", "validation_macro_f1", "model_id"], ascending=[True, False, True]).iloc[0]


def audit_splits(directory, cohort, manifest):
    splits = load(directory, "ml_splits")
    assert splits.groupby(["protocol", "group_id"]).split.nunique().max() == 1
    data = splits.merge(cohort, on="graph_id", validate="many_to_one")
    # Verify the requested exclusions even when a test group legitimately contains several families.
    for protocol, field, key in [("ood_size", "n", "n"), ("ood_family", "graph_family", "families")]:
        excluded = manifest["config"]["ood"][key]
        assert data[(data.protocol == protocol) & (data.split != "test") & data[field].isin(excluded)].empty
    return splits, data


def paired_error(rows, first, second, key):
    paired = rows[rows.model_id.isin([first, second])].pivot(index="graph_id", columns="model_id", values="absolute_error")
    errors = rows[["graph_id", "group_id"]].drop_duplicates().set_index("graph_id")
    pairs = paired.join(errors, validate="one_to_one").dropna(subset=[first, second])
    means = pairs.groupby("group_id")[[first, second]].mean()
    return dict(test_graphs=len(pairs), mae=means[first].mean(), comparator_mae=means[second].mean(),
                **effect(means[first] - means[second], key, paired=True))


def validate_models(name):
    directory = ROOT / name
    cohort = load(ROOT / ("baseline" if name == "ml" else "ml-expensive-data"), "cohorts")
    manifest = json.loads((directory / "training_manifest.json").read_text(encoding="utf-8"))
    splits, partition = audit_splits(directory, cohort, manifest)
    audit = partition.groupby(["protocol", "split", "cohort"]).agg(
        graphs=("graph_id", "size"), independence_groups=("group_id_x", "nunique"))
    save(f"{name}_split_audit", audit.reset_index())
    ablation = load(directory, "ablation_results")
    trained = ablation[ablation.status == "trained"]
    fields = ["task_id", "target", "model_id", "split_id", "graph_id", "y_true", "y_pred", "absolute_error", "split"]
    predictions = load(directory, "ml_predictions", usecols=fields)
    predictions = predictions[predictions.split == "test"].merge(
        splits[["graph_id", "split_id", "group_id"]], on=["graph_id", "split_id"], validate="many_to_one"
    ).merge(cohort[["graph_id", "cohort"]], on="graph_id", validate="many_to_one")
    native_scores = load(directory, "ml_metrics")
    scores = native_scores[(native_scores.split == "test") & (native_scores.variant == "projected") &
                           (native_scores.grouping == "all")]
    scores = scores.pivot(index=["task_id", "model_id", "split_id"], columns="metric", values="value")
    results, class_detail, contrasts, selected = [], [], [], {}
    for (task, protocol), options in trained.groupby(["task_id", "protocol"]):
        test = predictions[(predictions.task_id == task) & (predictions.split_id == options.split_id.iloc[0])]
        dummy = f"{protocol}_dummy_all"
        degree = f"{protocol}_degree_baseline_degree"
        choices = {
            "dummy": options[options.model_id == dummy],
            "degree": options[options.model_id == degree],
            "tabular": options[(options.backend == "tabular") & ~options.model_id.isin([dummy, degree])],
            "gnn": options[options.backend == "gnn"],
        }
        for model_type, candidates in choices.items():
            if candidates.empty:
                continue
            row = model_rank(candidates)
            model = row.model_id
            selected[task, protocol, model_type] = model
            actual = test[test.model_id == model]
            for stratum, part in [("all", test), *test.groupby("cohort")]:
                if model == dummy:
                    errors = part[part.model_id == dummy].groupby("group_id").absolute_error.mean()
                    result = dict(test_graphs=int((part.model_id == dummy).sum()), mae=errors.mean(),
                                  comparator_mae=errors.mean(), **effect(np.zeros(len(errors)), "dummy"))
                else:
                    result = paired_error(part, model, dummy, (name, task, protocol, model_type, stratum))
                native = scores.loc[(task, model, row.split_id)] if stratum == "all" else {}
                results.append(dict(task_id=task, target=row.target, protocol=protocol, cohort=stratum,
                                    model_type=model_type, model_id=model, device=row.device,
                                    validation_mae=row.validation_mae, macro_f1=native.get("macro_f1"),
                                    balanced_accuracy=native.get("balanced_accuracy"), **result))
            if row.target in CLASSIFICATION:
                for (stratum, label), count in actual.groupby(["cohort", "y_true"]):
                    count = count.sort_values("graph_id").drop_duplicates("group_id")
                    correct = int((count.y_pred == label).sum())
                    rate, lo, hi = wilson(correct, len(count))
                    class_detail.append(dict(task_id=task, protocol=protocol, model_type=model_type, model_id=model,
                                             cohort=stratum, label=label, n_groups=len(count), n_correct=correct,
                                             recall=rate, ci_low=lo, ci_high=hi))
        levels = ("size_density", "degree", "structural", "expansion", "coverage", "all")
        for previous, current in zip(levels, levels[1:]):
            first, second = f"{protocol}_lightgbm_{current}", f"{protocol}_lightgbm_{previous}"
            if {first, second} <= set(options.model_id):
                contrasts.append(dict(task_id=task, protocol=protocol, added=current, previous=previous,
                                      **paired_error(test, first, second, (name, task, protocol, "ablation", current))))
    save(f"{name}_class_recall", class_detail)
    adjust(results, f"{name}_test_vs_dummy")
    adjust(contrasts, f"{name}_ablation_effects")
    return manifest, selected


def explain(name, manifest):
    directory = ROOT / name
    split = load(directory, "ml_splits")
    importance = load(directory, "feature_importance")
    importance = importance[importance.model_id.str.endswith("_lightgbm_all")]
    importance["feature_group"] = importance.feature.map(feature_group)
    summary = importance.groupby(["task_id", "model_id", "split_id", "feature_group"]).importance.sum().reset_index()
    summary["shap_share"] = summary.importance / summary.groupby(["task_id", "model_id"]).importance.transform("sum")
    save(f"{name}_shap_groups", summary)

    data = load(directory, "ml_dataset")
    records = []
    for (task, model, split_id), values in importance.groupby(["task_id", "model_id", "split_id"]):
        selected = split[(split.split_id == split_id) & (split.split == "validation")]
        validation = data[data.task_id == task].merge(selected[["graph_id", "group_id"]], on="graph_id",
                                                       validate="one_to_one")
        validation = validation.sort_values("graph_id").drop_duplicates("group_id")
        bundle = joblib.load(directory / "checkpoints" / task / f"{model}.joblib")["bundle"]
        fields = bundle["features"]
        columns = validation.reindex(columns=fields).to_dict("records")
        x = bundle["preprocessing"].transform(matrix(columns, fields))
        estimator = bundle["estimator"]
        truth = validation.y_true.to_numpy()

        def loss(inputs):
            prediction = estimator.predict(inputs)
            if bundle["classification"]:
                prediction = bundle["classes"][np.asarray(prediction, dtype=int)]
            return np.abs(truth - prediction)

        ordinary = loss(x)
        tests = [(group, "group", [i for i, field in enumerate(fields) if feature_group(field) == group])
                 for group in NAMES]
        largest = values.sort_values("importance", ascending=False).feature.iloc[:6]
        tests.extend((field, "individual", [fields.index(field)]) for field in largest)
        for feature, level, indices in tests:
            if not indices:
                continue
            random = rng(name, task, model, feature, level)
            differences = []
            for _ in range(10):
                shuffled = x.copy()
                shuffled[:, indices] = x[random.permutation(len(x))][:, indices]
                differences.append(loss(shuffled) - ordinary)
            records.append(dict(task_id=task, model_id=model, split_id=split_id, feature=feature, level=level,
                                n_features=len(indices), repeats=10,
                                **effect(np.mean(differences, axis=0), (name, task, model, feature))))
    save(f"{name}_permutation_importance", records)


def external(manifest, selected):
    graphs = load_table(DATA, "graph_dataset", GRAPH_FIELDS)
    exact = load_table(DATA, "exact_results")
    episodes = load_table(DATA, "episodes")
    values = _features(DATA, graphs)
    graph_rows = {row["graph_id"]: row for row in graphs}
    cohorts = load(DATA, "cohorts")
    historical = cohorts[~cohorts.source.str.startswith("study/")]
    novel = cohorts[cohorts.source.str.startswith("study/") & ~cohorts.group_id.isin(historical.group_id)]
    trial = novel.sort_values("graph_id").drop_duplicates("group_id")
    predictions = []
    for target in manifest["config"]["targets"]:
        task = task_name(target)
        labels = _labels(target, graphs, exact, episodes)
        for model_type in ("dummy", "degree", "tabular"):
            model = selected.get((task, "iid", model_type))
            if not model:
                continue
            bundle = joblib.load(ROOT / "ml" / "checkpoints" / task / f"{model}.joblib")["bundle"]
            for cohort, group in trial.groupby("cohort"):
                keys = [key for key in group.graph_id if key in labels and labels[key][0] is not None]
                if not keys:
                    continue
                truth = np.asarray([labels[key][0] for key in keys])
                raw, _ = predict_classical(bundle, [values[key] for key in keys])
                predicted = project(raw, target, [graph_rows[key] for key in keys])
                for graph, observed, estimated in zip(keys, truth, predicted):
                    predictions.append(dict(task_id=task, graph_id=graph, cohort=cohort, model_type=model_type,
                                            model_id=model, y_true=observed, y_pred=estimated,
                                            absolute_error=abs(observed-estimated)))
    frame = save("ml_new_graph_predictions", predictions)
    results = []
    for context, rows in frame.groupby(["task_id", "cohort"]):
        error = rows.pivot(index="graph_id", columns="model_type", values="absolute_error")
        for model in ("degree", "tabular"):
            results.append(dict(task_id=context[0], cohort=context[1], model_type=model,
                                mae=error[model].mean(), dummy_mae=error.dummy.mean(),
                                **effect(error[model] - error.dummy, ("external", context, model), paired=True)))
    adjust(results, "ml_new_graph_vs_dummy")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", message="X does not have valid feature names")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("ml", "ml-expensive"))
    variant = parser.parse_args().variant
    for label in (variant,) if variant else ("ml", "ml-expensive"):
        manifest, selected = validate_models(label)
        explain(label, manifest)
        if label == "ml":
            external(manifest, selected)
