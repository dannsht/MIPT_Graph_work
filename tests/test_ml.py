import shutil
from collections import Counter

import networkx as nx
import pytest
import yaml

from copsrobbers.datasets.export import GRAPH_FIELDS
from copsrobbers.datasets.schema import FIELDS
from copsrobbers.datasets.validate import load_table
from copsrobbers.datasets.writer import write_rows
from copsrobbers.experiments.config import DEFAULTS
from copsrobbers.game.rules import Board
from copsrobbers.graphs.features import extract
from copsrobbers.graphs.storage import edge_pairs, identify, normalize, read_graph_tables
from copsrobbers.ml.split import graph_groups, make_split
from copsrobbers.ml.train import DEFAULT_ML, SPLIT_FIELDS, predict, train
from copsrobbers.solvers.domination import greedy_set
from copsrobbers.solvers.reference import solve


@pytest.fixture(scope="module")
def small_exact_dataset(tmp_path_factory):
    root = tmp_path_factory.mktemp("ml_data")
    graphs, dataset, edges, samples = [], [], [], []
    counts = Counter()
    profile = DEFAULTS["features"]
    for original in nx.graph_atlas_g():
        if not 4 <= len(original) <= 6 or not nx.is_connected(original):
            continue
        board = Board(original)
        if solve(board, 1, "lazy").is_k_copwin:
            value = 1
        else:
            value = 2 if solve(board, 2, "lazy").is_k_copwin else None
        if value is None or counts[value] >= 12:
            continue
        counts[value] += 1
        identity = identify(board.graph)
        key = identity["graph_id"]
        graphs.append(dict(identity, schema_version="1"))
        row = dict(identity, c_L=value, c_L_status="exact", feature_status="completed")
        row.update(extract(board, profile, 11))
        row["assortativity"] = None
        dataset.append(row)
        edges.extend(dict(graph_id=key, source=u, target=v) for u, v in edge_pairs(board.graph))
        samples.append(dict(graph_id=key, graph_family="atlas", n_requested=len(board.graph), sample_status="accepted"))
        if counts == {1: 12, 2: 12}:
            break
    assert counts == {1: 12, 2: 12}
    for name, fields, records in (("graphs", FIELDS["graphs"], graphs), ("edges", FIELDS["edges"], edges),
                                  ("graph_dataset", GRAPH_FIELDS, dataset), ("graph_samples", FIELDS["graph_samples"], samples)):
        write_rows(root / f"{name}.csv", fields, records)
    (root / "config.yaml").write_text(yaml.safe_dump({"features": profile, "master_seed": 42}), encoding="utf-8")
    return root


def save_ml_config(tmp_path, **params):
    path = tmp_path / "ml.yaml"
    options = dict(protocols=["iid"], min_train_groups=6, min_eval_groups=2, tree_count=10, boosting_iterations=10,
                   permutation_repeats=1)
    options.update(params)
    path.write_text(yaml.safe_dump({**DEFAULT_ML, **options}), encoding="utf-8")
    return path


def test_isomorphic_labels_share_a_group():
    first = normalize(nx.path_graph(6))
    second = normalize(nx.relabel_nodes(first, {0: 2, 1: 1, 2: 3, 3: 0, 4: 5, 5: 4}))
    different = nx.star_graph(5)
    rows = [identify(graph, canonical_max_n=0) for graph in (first, second, different)]
    assert rows[0]["graph_id"] != rows[1]["graph_id"]
    graphs = {row["graph_id"]: graph for row, graph in zip(rows, (first, second, different))}
    groups = graph_groups(rows, graphs, 10)
    assert groups[rows[0]["graph_id"]] == groups[rows[1]["graph_id"]]
    assert groups[rows[0]["graph_id"]] != groups[rows[2]["graph_id"]]


def test_ood_moves_entire_held_out_group():
    rows = [dict(graph_id=f"graph-{i}", c_L=i % 2 + 1) for i in range(20)]
    groups = {row["graph_id"]: i for i, row in enumerate(rows)}
    groups["graph-1"] = groups["graph-3"]
    options = dict(DEFAULT_ML, min_train_groups=5, min_eval_groups=2)
    split, _ = make_split(rows, groups, "c_L", options, "ood", {"graph-1", "graph-8"})
    assert {row["graph_id"] for row in split if row["split"] == "test"} == {"graph-1", "graph-3", "graph-8"}


def test_ood_includes_unusable_isomorphic_holdout(small_exact_dataset, tmp_path):
    data = tmp_path / "data"
    shutil.copytree(small_exact_dataset, data)
    tables = {name: load_table(data, name, fields) for name, fields in (
        ("graphs", FIELDS["graphs"]), ("graph_dataset", GRAPH_FIELDS),
        ("edges", FIELDS["edges"]), ("graph_samples", FIELDS["graph_samples"]),
    )}
    original_id, original = next((key, graph) for key, graph in read_graph_tables(data) if not nx.is_regular(graph))
    low, high = min(original, key=original.degree), max(original, key=original.degree)
    clone = normalize(nx.relabel_nodes(original, {low: high, high: low}))
    assert identify(clone)["graph_id"] != original_id
    labels = {row["graph_id"]: row["c_L"] for row in tables["graph_dataset"]}
    holdout = next(row for row in tables["graph_samples"] if labels[row["graph_id"]] != labels[original_id])
    holdout["graph_family"] = "external"
    for graph in (clone, nx.cycle_graph(7)):
        meta = identify(graph, canonical_max_n=0)
        key = meta["graph_id"]
        tables["graphs"].append(dict(meta, schema_version="1"))
        tables["graph_dataset"].append(dict(meta, feature_status="timeout"))
        tables["edges"].extend(dict(graph_id=key, source=u, target=v) for u, v in edge_pairs(graph))
        tables["graph_samples"].append(dict(graph_id=key, graph_family="external", sample_status="accepted"))
    for name, rows in tables.items():
        write_rows(data / f"{name}.csv", GRAPH_FIELDS if name == "graph_dataset" else FIELDS[name], rows)

    config = save_ml_config(tmp_path, protocols=["ood"], ood={"families": ["external"]})
    output = tmp_path / "models"
    result = train(data, config, output)
    split = load_table(output, "ml_splits", SPLIT_FIELDS)
    assert {row["graph_id"] for row in split if row["split"] == "test"} == {original_id, holdout["graph_id"]}
    assert result["n_eligible"] == 24 and result["protocols"]["ood"]["ood_groups"] == 2


def test_ml_split_no_leakage_and_new_graphs(small_exact_dataset, tmp_path, monkeypatch):
    output = tmp_path / "models"
    manifest = train(small_exact_dataset, save_ml_config(tmp_path), output)
    assert manifest["n_eligible"] == 24
    assert manifest["protocols"]["iid"]["status"] == "trained"
    splits = load_table(output, "ml_splits", SPLIT_FIELDS)
    parts = {row["graph_id"]: row["split"] for row in splits}
    records = load_table(output, "ml_predictions")
    model_ids = {row["model_id"] for row in records}
    assert len(model_ids) == 11
    for name in model_ids:
        assert {row["graph_id"]: row["split"] for row in records if row["model_id"] == name} == parts
    import joblib

    artifact = "best_learned_iid" if (output / "best_learned_iid").exists() else "best"
    pipeline = joblib.load(output / artifact / "pipeline.joblib")
    forbidden = {"c", "c_L", "gamma", "graph_id", "wall_s", "feature_seed", "gap_lazy", "feature_status"}
    assert pipeline["features"] and not set(pipeline["features"]) & forbidden
    new = tmp_path / "future.g6"
    nx.write_graph6(nx.cycle_graph(7), new, header=False)

    def forbid_solver(*args, **kwargs):
        raise AssertionError("Inference may not use exact search")

    monkeypatch.setattr("copsrobbers.solvers.reference.solve", forbid_solver)
    predictions = tmp_path / "predictions.csv"
    assert predict(output / "best", new, predictions) == 1
    assert predictions.stat().st_size > 120


def test_minimum_data_guard_keeps_report(small_exact_dataset, tmp_path):
    output = tmp_path / "rejected"
    with pytest.raises(ValueError, match="Too few independent groups"):
        train(small_exact_dataset, save_ml_config(tmp_path, min_eval_groups=99), output)
    assert (output / "training_manifest.json").is_file()
    assert not (output / "best").exists()
