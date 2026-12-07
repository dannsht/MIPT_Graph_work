"""Independent target estimators with optional native boosting backends."""

from importlib import import_module

import numpy as np
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

MODEL_NAMES = {"dummy", "degree_baseline", "logistic", "decision_tree", "random_forest", "hist_gradient", "catboost",
               "lightgbm", "xgboost"}
OPTIONAL = {"catboost", "lightgbm", "xgboost"}


class ModelUnavailable(ValueError):
    pass


def _plugin(name, classification, options):
    try:
        package = import_module(name)
    except (ImportError, OSError) as exc:
        raise ModelUnavailable(f"{name} optional dependency is unavailable: {exc}") from exc
    iterations, seed = options["boosting_iterations"], options["seed"]
    if name == "catboost":
        factory = package.CatBoostClassifier if classification else package.CatBoostRegressor
        return factory(iterations=iterations, random_seed=seed, verbose=False, thread_count=1, allow_writing_files=False)
    if name == "lightgbm":
        factory = package.LGBMClassifier if classification else package.LGBMRegressor
        return factory(n_estimators=iterations, random_state=seed, verbosity=-1, n_jobs=1, min_child_samples=5)
    factory = package.XGBClassifier if classification else package.XGBRegressor
    return factory(n_estimators=iterations, random_state=seed, n_jobs=1, tree_method="hist")


def _factory(name, classification, options):
    seed = options["seed"]
    if name in OPTIONAL:
        return _plugin(name, classification, options)
    if name == "dummy":
        return DummyClassifier(strategy="prior") if classification else DummyRegressor(strategy="mean")
    if name == "logistic" and not classification:
        raise ModelUnavailable("Logistic regression is available for classification targets")
    if name in {"degree_baseline", "logistic"}:
        return LogisticRegression(max_iter=1000, random_state=seed, class_weight="balanced") if classification else Ridge()
    if name == "decision_tree":
        tree = DecisionTreeClassifier if classification else DecisionTreeRegressor
        return tree(max_depth=8, random_state=seed, min_samples_leaf=2)
    if name == "random_forest":
        forest = RandomForestClassifier if classification else RandomForestRegressor
        return forest(n_estimators=options["tree_count"], random_state=seed, n_jobs=1, min_samples_leaf=2)
    boosting = HistGradientBoostingClassifier if classification else HistGradientBoostingRegressor
    return boosting(max_iter=options["boosting_iterations"], min_samples_leaf=5, random_state=seed)


def matrix(rows, columns):
    if not columns:
        return np.zeros((len(rows), 1), dtype=float)
    return np.asarray([[row.get(column, np.nan) for column in columns] for row in rows], dtype=float)


def fit_classical(model, features, train_rows, truth, classification, options):
    classes = np.unique(truth).astype(int) if classification else None
    output = np.searchsorted(classes, truth) if classification else truth
    estimator = _factory(model, classification, options)
    preprocessing = [SimpleImputer(strategy="median", keep_empty_features=True)]
    if model in {"degree_baseline", "logistic"}:
        preprocessing.append(StandardScaler())
    pipeline = make_pipeline(*preprocessing)
    x = pipeline.fit_transform(matrix(train_rows, features))
    estimator.fit(x, output)
    return dict(backend="tabular", model_name=model, estimator=estimator, features=features, classes=classes,
                preprocessing=pipeline, classification=classification)


def predict_classical(bundle, rows):
    matrix_values = bundle["preprocessing"].transform(matrix(rows, bundle["features"]))
    model = bundle["estimator"]
    if bundle["classification"]:
        probabilities = model.predict_proba(matrix_values)
        raw = bundle["classes"][np.asarray(model.predict(matrix_values), dtype=int).reshape(-1)]
        return raw, probabilities
    return np.asarray(model.predict(matrix_values)).reshape(-1), None


def native_shap(bundle, rows):
    name = bundle["model_name"]
    if name not in OPTIONAL or not bundle["features"]:
        return None
    x = bundle["preprocessing"].transform(matrix(rows, bundle["features"]))
    estimator = bundle["estimator"]
    if name == "catboost":
        from catboost import Pool

        values = estimator.get_feature_importance(Pool(x), type="ShapValues")
    elif name == "lightgbm":
        values = estimator.predict(x, pred_contrib=True)
    else:
        from xgboost import DMatrix

        values = estimator.get_booster().predict(DMatrix(x), pred_contribs=True)
    width = len(bundle["features"]) + 1
    contributions = np.asarray(values).reshape(len(x), -1, width)[:, :, :-1]
    return np.abs(contributions).mean(axis=(0, 1))
