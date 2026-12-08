import csv
import json
import shutil
import subprocess
import sys
from pathlib import Path

import networkx as nx
import pytest
import yaml

from copsrobbers.analysis.statistics import summarize_strategies
from copsrobbers.analysis.summary import _capture_by_grid, _capture_by_structure
from copsrobbers.datasets.validate import load_table, validate
from copsrobbers.experiments.checkpoint import Checkpoint, utc_now
from copsrobbers.experiments.config import load_config
from copsrobbers.graphs.generate import generate_sample
from copsrobbers.graphs.storage import graph_id, read_graph_tables, read_import

ROOT = Path(__file__).resolve().parents[1]


def command(*args, expected=0):
    result = subprocess.run([sys.executable, "-m", "copsrobbers", *map(str, args)], cwd=ROOT,
                            encoding="utf-8", capture_output=True, timeout=100)
    assert result.returncode == expected, result.stdout + result.stderr
    return json.loads(result.stdout) if not expected else result.stderr


def write_config(tmp, cfg):
    path = tmp / "config.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return path


@pytest.fixture(scope="module")
def smoke(tmp_path_factory):
    run = tmp_path_factory.mktemp("smoke")
    result = command("experiment", "--config", ROOT / "configs/smoke.yaml", "--run-dir", run)
    assert result["incomplete_tasks"] == 0
    return run


def test_smoke_export_analysis_and_replay(smoke, tmp_path):
    data = validate(smoke / "csv")
    assert len(data["graphs"]) == 7
    assert sum(row["n_vertices"] == 1 for row in data["graphs"]) == 1
    assert any(len(g) == 1 and g.number_of_edges() == 0 for _, g in read_graph_tables(smoke / "data"))
    assert {row["placement_scope"] for row in data["policy_verification"]} == {"all", "fixed"}
    assert {row["mode"] for row in data["episodes"]} == {"ordinary", "lazy"}
    assert len(data["episodes"]) == 224
    completed_attempts = {row["task_id"]: row for row in data["attempts"] if row["status"] == "completed"}
    assert all(row["wall_s"] == completed_attempts[row["episode_id"]]["wall_s"] for row in data["episodes"])
    assert (smoke / "report" / "capture_minimum_k.svg").stat().st_size > 1000
    assert (smoke / "report" / "capture_same_k.png").stat().st_size > 1000
    episode = next(row for row in data["episodes"] if row["plies_executed"] > 0)
    result = command("replay", "--run-dir", smoke, "--episode-id", episode["episode_id"])
    assert result["plies"] == episode["plies_executed"]
    exported = tmp_path / "csv export"
    assert command("export", "--run-dir", smoke, "--output", exported)["strategy_dataset"] == 224
    assert command("analyze", "--data-dir", exported, "--output", tmp_path / "report")["capture_by_grid"] > 0


def test_resume_recovers_running_task_and_does_not_duplicate(smoke):
    before = validate(smoke / "csv")
    proven = next(row for row in before["exact_results"] if row["objective"] == "capture_time")
    episode = next(row for row in before["episodes"] if row["plies_executed"] > 0)
    store = Checkpoint(smoke)
    try:
        with store.db:
            forced = store.get("tasks", proven["task_id"])
            forced.update(status="running", attempt_count=forced["attempt_count"] + 1)
            interrupted = store.get("tasks", episode["episode_id"])
            interrupted.update(status="running")
            assert interrupted["attempt_count"] == 1
            for task in (forced, interrupted):
                store.put("tasks", task)
                store.put("attempts", dict(task_id=task["task_id"], attempt_id=task["attempt_count"],
                                           started_at_utc=utc_now(), status="running"))
            store.delete("episodes", episode["episode_id"])
            store.delete_episode_moves(episode["episode_id"])
    finally:
        store.close()
    command("experiment", "--config", ROOT / "configs/smoke.yaml", "--run-dir", smoke, "--resume")
    after = validate(smoke / "csv")
    for table in set(before) - {"tasks", "attempts", "runs"}:
        assert len(after[table]) == len(before[table])
    for task, expected in ((proven["task_id"], {1: "completed", 2: "interrupted"}),
                           (episode["episode_id"], {1: "interrupted", 2: "completed"})):
        attempts = [row for row in after["attempts"] if row["task_id"] == task]
        assert {row["attempt_id"]: row["status"] for row in attempts} == expected
        assert next(row["status"] for row in after["tasks"] if row["task_id"] == task) == "completed"
    assert next(row for row in after["exact_results"] if row["task_id"] == proven["task_id"]) == proven


@pytest.mark.parametrize("status", ["state_limit", "timeout", "memory_limit"])
def test_technical_limit_does_not_create_false_label(tmp_path, status):
    config = write_config(tmp_path, {
        "graphs": {"references": [{"family": "cycle", "size": 4}]},
        "exact": {"max_k": 1, "common_k": [1], "max_states": 1 if status == "state_limit" else 200_000,
                  "timeout_s": 0.000001 if status == "timeout" else 10,
                  "memory_limit_bytes": 1 if status == "memory_limit" else 536_870_912},
        "resources": {"workers": 1},
    })
    run = tmp_path / "run"
    command("generate", "--config", config, "--run-dir", run)
    command("features", "--run-dir", run)
    command("solve", "--run-dir", run)
    data = validate(run / "csv")
    limits = [row for row in data["exact_results"] if row["status"] == status]
    assert limits
    assert all(row["is_k_copwin"] is None and row["capture_time_cop_turns"] is None for row in limits)
    label = data["graph_labels"][0]
    assert label["c"] is None and label["c_L"] is None
    assert data["features"][0]["feature_status"] == "completed"


def test_import_graph6_csv_and_distinct_samples(tmp_path):
    graph6 = tmp_path / "cycle.g6"
    nx.write_graph6(nx.cycle_graph(4), graph6, header=False)
    edge_file = tmp_path / "cycle.csv"
    edge_file.write_text("source,target\n0,1\n1,2\n2,3\n3,0\n", encoding="utf-8")
    singleton = tmp_path / "isolated.csv"
    singleton.write_text("source,target\n", encoding="utf-8")
    assert len(next(read_import(singleton, n=1))[1]) == 1
    config = write_config(tmp_path, {
        "graphs": {"imports": [{"path": "cycle.g6"}, {"path": "cycle.csv"}, {"path": "isolated.csv", "n": 1}],
                   "n": [6], "p": [0.0], "max_generation_attempts": 2},
        "resources": {"workers": 1},
    })
    run = tmp_path / "run"
    command("generate", "--config", config, "--run-dir", run)
    data = validate(run / "csv")
    assert len(data["graphs"]) == 2
    assert len(data["graph_samples"]) == 4
    samples = [row for row in data["graph_samples"] if row["graph_id"] == graph_id(nx.cycle_graph(4))]
    assert len(samples) == 2 and samples[0]["sample_id"] != samples[1]["sample_id"]
    failure = next(row for row in data["graph_samples"] if row["sample_status"] == "generation_failed")
    assert failure["graph_id"] is None and failure["attempt_count"] == failure["rejected_count"] == 2


def test_sampling_is_deterministic():
    spec = dict(family="erdos_renyi", n=8, p=0.35)
    first, first_count = generate_sample(spec, 123, 50)
    second, second_count = generate_sample(spec, 123, 50)
    assert graph_id(first) == graph_id(second) and first_count == second_count


def test_duplicate_csv_keys_rejected(smoke, tmp_path):
    dest = tmp_path / "duplicate"
    shutil.copytree(smoke / "csv", dest)
    file = dest / "edges.csv"
    with file.open(newline="", encoding="utf-8") as stream:
        row = list(csv.reader(stream))[1]
    with file.open("a", newline="", encoding="utf-8") as stream:
        csv.writer(stream).writerow(row)
    with pytest.raises(ValueError, match="duplicate"):
        validate(dest)


def test_config_validation(tmp_path):
    config = write_config(tmp_path, {"graphs": {"n": [2], "alphas": [0.9]}})
    with pytest.raises(ValueError, match="exceeds 1"):
        load_config(config)
    config.write_text("master_seed: 1\nmaster_seed: 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate YAML key"):
        load_config(config)


def test_capture_fraction_interval_is_reproducible_across_runs():
    episodes = [
        dict(run_id="first", graph_id=str(graph), sample_id=str(graph), turn_limit=10,
             outcome="captured" if i < captured else "turn_limit",
             capture_time_cop_turns=3 if i < captured else None, wall_s=None,
             cop_decisions=0, robber_decisions=0, cop_moves_total=0)
        for graph, (captured, total) in enumerate([(0, 3), (2, 4), (3, 3), (1, 4), (1, 2)])
        for i in range(total)
    ]
    first, = summarize_strategies(episodes)
    second, = summarize_strategies([{**row, "run_id": "second"} for row in reversed(episodes)])
    assert first["capture_fraction"] == second["capture_fraction"] == 7 / 16
    assert 0 < first["capture_ci_low"] < first["capture_ci_high"] < 1
    assert first["capture_ci_low"] == second["capture_ci_low"]
    assert first["capture_ci_high"] == second["capture_ci_high"]


def test_paired_time_interval_is_independent_of_sample_order():
    samples = [
        dict(graph_id=str(graph), graph_family="erdos_renyi", n_requested=8,
             p_requested=0.5, alpha_requested=None, condition_on_connected=True)
        for graph, total in enumerate([2, 3, 1, 5, 2, 6, 9]) for _ in range(total)
    ]
    comparisons = [
        dict(graph_id=str(graph), comparison_type="same_k", k_ordinary=2, k_lazy=2, delta_cop_turns=delta)
        for graph, delta in enumerate([0, 6, 2, 14, 1, 8, 3])
    ]
    first, = _capture_by_grid(samples, comparisons)
    second, = _capture_by_grid(list(reversed(samples)), list(reversed(comparisons)))
    assert 0 < first["mean_delta_ci_low"] < first["mean_delta_ci_high"]
    assert first == second


def test_feature_timeouts_and_move_limits_preserve_export_and_valid_pairs(tmp_path):
    config = write_config(tmp_path, {
        "graphs": {"references": [{"family": "path", "size": 5}]},
        "features": {"legacy": False, "groups": ["expensive"], "expensive": {"timeout_s": 0.000001}},
        "exact": {"enabled": False},
        "verification": {"enabled": False},
        "simulation": {
            "k": [1, 2], "design": ["paired"], "repeats": 1, "turn_limit": 4,
            "cop_policies": ["greedy_distance"], "robber_policies": ["safe_random"],
            "common_placement": "fixed", "fixed_starts": {1: [2], 2: [2, 2]},
            "robber_start": "fixed", "fixed_robber": 0, "joint_move_limit": 5,
        },
        "resources": {"workers": 1},
    })
    run = tmp_path / "run"
    command("experiment", "--config", config, "--run-dir", run)
    data = validate(run / "data")
    treewidth, = [row for row in data["feature_runtime"] if row["operation"] == "treewidth"]
    assert treewidth["status"] == "timeout"
    assert not data["features_expensive"]

    limited, = [row for row in data["episodes"] if row["outcome"] == "error"]
    assert (limited["mode"], limited["k"], limited["capture_time_cop_turns"]) == ("ordinary", 2, None)
    assert "9 > 5" in limited["error_message"]
    summary, = [row for row in load_table(run / "data", "strategy_summary")
                if row["mode"] == "ordinary" and row["k"] == 2]
    assert summary["n_joint_move_limits"] == summary["n_errors"] == "1"
    assert summary["n_valid"] == "0" and summary["capture_fraction"] is None

    pair, = load_table(run / "report", "paired_episodes")
    assert pair["k"] == 1
    assert pair["ordinary_outcome"] == pair["lazy_outcome"] == "captured"


@pytest.mark.parametrize("limits, status", [
    ({"total_memory_limit_bytes": 8 * 1024**2}, "skipped_budget"),
    ({"max_total_wall_s": 0.000001}, "pending"),
])
def test_generation_plan_retains_skipped_grid_slots(tmp_path, limits, status):
    config = write_config(tmp_path, {
        "graphs": {"n": [4], "p": [1.0], "repeats": 3},
        "resources": {"workers": 1, **limits},
    })
    run = tmp_path / "run"
    result = command("experiment", "--config", config, "--run-dir", run)
    data = validate(run / "csv")
    assert not data["graph_samples"]
    assert len(data["generation_plan"]) == result["incomplete_tasks"] == 3
    assert {row["status"] for row in data["tasks"]} == {status}
    ordinary, lazy = load_table(run / "report", "label_coverage")
    for row in (ordinary, lazy):
        assert int(row["n_requested_samples"]) == int(row[f"n_generation_{status}"]) == 3
        assert int(row["n_accepted"]) == int(row["n_generation_failed"]) == 0
        assert row["coverage_exact"] is None and float(row["coverage_exact_of_requested"]) == 0.0


def test_missing_generation_plan_is_compatible_with_old_exports(smoke, tmp_path):
    run = tmp_path / "old_run"
    shutil.copytree(smoke / "csv", run / "csv")
    (run / "csv" / "generation_plan.csv").unlink()
    for name in ("config.yaml", "environment.json"):
        shutil.copyfile(smoke / name, run / name)
    assert not validate(run / "csv")["generation_plan"]
    assert command("export", "--run-dir", run, "--output", run / "data")["strategy_dataset"] == 224


def test_validator_rejects_forged_domination_certificate(smoke, tmp_path):
    bad = tmp_path / "corrupt"
    shutil.copytree(smoke / "csv", bad)
    table = bad / "exact_results.csv"
    with table.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        fields, rows = reader.fieldnames, list(reader)
    row = next(row for row in rows if row["solver_id"] == "domination_greedy" and row["upper_bound"] == "2")
    row["dominating_set_json"] = "[0,0]"
    with table.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with pytest.raises(ValueError, match="Invalid domination certificate"):
        validate(bad)


def test_structural_summary_separates_sampling_designs_and_counts_unique_graphs():
    samples = [
        dict(graph_id="generated", graph_family="erdos_renyi", n_requested=8,
             p_requested=0.4, alpha_requested=None, condition_on_connected=True),
        dict(graph_id="imported", graph_family="imported", n_requested=8,
             p_requested=None, alpha_requested=None, condition_on_connected=None),
    ]
    common = dict(comparison_type="same_k", k_ordinary=2, k_lazy=2, n_vertices=8, diameter=3, density=0.4)
    comparisons = [dict(common, graph_id="generated", delta_cop_turns=0),
                   dict(common, graph_id="imported", delta_cop_turns=2)]
    generated, imported = _capture_by_structure([*samples, samples[0]], comparisons)
    assert (generated["graph_family"], generated["n_samples"], generated["n_graphs"],
            generated["mean_delta_cop_turns"]) == ("erdos_renyi", 2, 1, 0)
    assert (imported["graph_family"], imported["n_samples"], imported["n_graphs"],
            imported["mean_delta_cop_turns"]) == ("imported", 1, 1, 2)
