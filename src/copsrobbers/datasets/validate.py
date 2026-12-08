"""Check public CSV schemas, joins and outcome/time invariants."""

import json
from collections import Counter, defaultdict
from pathlib import Path

import networkx as nx

from copsrobbers.datasets.schema import EPISODE_OUTCOMES, FIELDS, KEYS, OPTIONAL_TABLES, TASK_STATUSES, VERSION
from copsrobbers.game.dynamics import DYNAMICS_BOOLS, DYNAMICS_FLOATS, DYNAMICS_INTS
from copsrobbers.game.rules import Board
from copsrobbers.game.state import Phase, State
from copsrobbers.graphs.feature_registry import FEATURE_FIELDS, INVARIANTS, value_type
from copsrobbers.graphs.storage import from_edges, graph_id
from copsrobbers.solvers.bounds import label_for

BOOL = {"is_connected", "condition_on_connected", "is_k_copwin", "guaranteed_win", "captured"} | DYNAMICS_BOOLS
INT = set("""
    n_vertices n_edges n_requested master_seed graph_seed replicate_id attempt_count rejected_count
    degree_min degree_max triangle_count diameter radius degeneracy articulation_count bridge_count component_count
    domination_greedy_ub feature_peak_rss_bytes diameter_estimate distance_sample_size feature_seed k
    capture_time_cop_turns capture_time_plies optimal_witness_cop_moves states_estimated states_processed
    edges_processed memory_estimate_bytes peak_rss_bytes memory_limit_bytes domination_value lower_bound upper_bound
    c c_lb c_ub c_L c_L_lb c_L_ub gamma gamma_lb gamma_ub gap_lazy capture_ordinary_min_k capture_lazy_min_k
    capture_time_gap_min_k placements_checked robber_starts_checked worst_capture_cop_turns worst_capture_plies
    optimal_comparable_turns repeat_id placement_seed cop_seed robber_seed simulation_seed initial_robber turn_limit
    plies_executed cop_turns_executed cop_moves_total robber_moves_total cop_decisions robber_decisions ply
    robber_before robber_after ram_bytes workers attempt_count attempt_id k_ordinary k_lazy
    ordinary_cop_turns lazy_cop_turns delta_cop_turns optimal_cop_turns
    y_true y_pred lb ub absolute_error
""".split()) | DYNAMICS_INTS
FLOAT = set("""
    density p_requested alpha_requested degree_mean degree_std degree_q25 degree_q50 degree_q75 degree_gini degree_cv
    clustering_mean transitivity assortativity mean_shortest_path core_mean mean_shortest_path_estimate ratio_lazy
    capture_time_ratio_min_k ratio_lazy_ordinary y_pred_raw
""".split()) | DYNAMICS_FLOATS


def typed_cell(table, key, value):
    if value == "":
        return None
    kind = value_type(table, key) if table in FEATURE_FIELDS else None
    if kind == "bool" or (kind is None and key in BOOL):
        if value not in {"true", "false"}:
            raise ValueError(f"{key} must be true or false: {value}")
        return value == "true"
    if kind == "int" or (kind is None and (key in INT or key.endswith("_bytes")
                                          or (table == "edges" and key in {"source", "target"}))):
        return int(value)
    if kind == "float" or (kind is None and (key in FLOAT or key.endswith("_s"))):
        from math import isfinite

        number = float(value)
        if not isfinite(number):
            raise ValueError(f"{key} must be finite or empty")
        return number
    if key.endswith("_json"):
        json.loads(value)
    return value


def load_table(directory, name, fields=None):
    import csv

    path = Path(directory) / f"{name}.csv"
    with path.open(encoding="utf-8-sig", newline="") as stream:
        raw = csv.DictReader(stream)
        expected = fields if fields is not None else FIELDS.get(name)
        actual = tuple(raw.fieldnames or ())
        early_dynamics = name == "episode_dynamics" and actual == FIELDS[name][:-1]
        if expected is not None and actual != tuple(expected) and not early_dynamics:
            raise ValueError(f"Unexpected columns in {path}")
        rows = []
        for line_num, row in enumerate(raw, 2):
            if None in row or None in row.values():
                raise ValueError(f"{path}:{line_num} has a missing or surplus cell")
            try:
                extended_ml = name in {"ml_dataset", "ml_predictions"} and "task_id" in row
                typed = {key: ((float(value) if value else None) if extended_ml and key in {"y_true", "y_pred", "absolute_error"}
                               else typed_cell(name, key, value)) for key, value in row.items()}
                if early_dynamics:
                    typed["steps_saved"] = None
                rows.append(typed)
            except ValueError as exc:
                raise ValueError(f"{path}:{line_num}: {exc}") from exc
        return rows


def unique(rows, *columns):
    result = {}
    for row in rows:
        key = tuple(row[column] for column in columns)
        if any(value is None for value in key) or key in result:
            raise ValueError(f"Missing or duplicate {columns}: {key}")
        result[key] = row
    return result


def demand(predicate, message):
    if not predicate:
        raise ValueError(message)


def validate(directory):
    directory = Path(directory)
    data = {name: [] if name in OPTIONAL_TABLES and not (directory / f"{name}.csv").exists()
            else load_table(directory, name) for name in FIELDS}
    indexes = {name: unique(rows, *KEYS[name]) for name, rows in data.items()}
    demand(len(indexes["runs"]) == 1, "Expected one run_id in a dataset")
    graphs, tasks = indexes["graphs"], indexes["tasks"]
    for name, rows in data.items():
        for row in rows:
            if "schema_version" in row:
                demand(row["schema_version"] == VERSION, f"{name}: incompatible schema version")
            if "graph_id" in row and row["graph_id"] is not None:
                demand((row["graph_id"],) in graphs, f"{name}: unknown graph_id")
            if "run_id" in row:
                demand((row["run_id"],) in indexes["runs"], f"{name}: unknown run_id")
    for row in data["graph_samples"]:
        demand(row["sample_status"] in {"accepted", "generation_failed"}, "Invalid sample status")
        demand((row["graph_id"] is not None) == (row["sample_status"] == "accepted"),
               "Only accepted samples can reference a graph")
    unique(data["generation_plan"], "sample_id")
    for row in data["generation_plan"]:
        task = tasks.get((row["task_id"],))
        demand(task is None or task["task_type"] == "generate", "Generation plan references a non-generation task")
    for table in ("features", "tasks", "attempts", "exact_results", "policy_verification"):
        for row in data[table]:
            demand(row.get("status", row.get("feature_status")) in TASK_STATUSES, f"{table}: invalid status")
    for table, field in (("exact_results", "task_id"), ("attempts", "task_id"),
                         ("policy_verification", "verification_id"), ("episodes", "episode_id")):
        for row in data[table]:
            demand((row[field],) in tasks, f"{table}: row with no corresponding task")
    _validate_features(data, indexes)
    for row in data["policy_verification"]:
        demand((row["guaranteed_win"] is not None) == (row["status"] == "completed"),
               "Only completed verification can store a guarantee")
        if row["guaranteed_win"]:
            demand(row["worst_capture_cop_turns"] == (row["worst_capture_plies"] + 1) // 2,
                   "Incorrect verified capture time")
    starts_by_pair = {}
    for row in data["episodes"]:
        sample = indexes["graph_samples"].get((row["sample_id"],))
        demand(sample is not None and sample["graph_id"] == row["graph_id"], "Episode belongs to another graph/sample")
        demand(row["outcome"] in EPISODE_OUTCOMES and row["task_status"] in TASK_STATUSES, "Invalid episode status")
        demand((row["capture_time_cop_turns"] is not None) == (row["outcome"] == "captured"),
               "Only captured episodes have capture time")
        if row["outcome"] == "captured":
            demand(row["capture_time_cop_turns"] == row["cop_turns_executed"] <= row["turn_limit"],
                   "Inconsistent episode capture time")
        if row["pair_id"]:
            signature = tuple(row[key] for key in ("run_id", "graph_id", "sample_id", "k", "initial_cops_json",
                                                   "initial_robber", "repeat_id", "design", "turn_limit"))
            demand(starts_by_pair.setdefault(row["pair_id"], signature) == signature, "Pair mixes unequal starts")
    for row in data["exact_results"]:
        if row["objective"] == "domination":
            demand(row["mode"] == "none" and row["k"] is None and row["is_k_copwin"] is None,
                   "Domination must have mode=none and empty k/win")
            if row["status"] == "completed":
                demand((row["domination_value"] is not None) == (row["lower_bound"] == row["upper_bound"]),
                       "Invalid domination proof interval")
            continue
        demand(row["mode"] in {"ordinary", "lazy"} and row["k"] >= 1, "Invalid game mode or k")
        demand((row["is_k_copwin"] is not None) == (row["status"] == "completed"),
               "Only completed problems can contain game labels")
        expected = ("copwin" if row["is_k_copwin"] else "not_copwin") if row["status"] == "completed" else None
        demand(row["result_status"] == expected, "Exact result status disagrees with the proof")
        if row["objective"] == "capture_time" and row["is_k_copwin"]:
            demand(row["capture_time_cop_turns"] == (row["capture_time_plies"] + 1) // 2, "Incorrect time unit")
        else:
            demand(row["capture_time_cop_turns"] is None and row["capture_time_plies"] is None,
                   "Missing capture must have empty time")
    _validate_labels(data)
    _validate_dynamics(data, indexes)
    _validate_graphs_and_moves(data, indexes)
    return data


def _validate_labels(data):
    grouped = defaultdict(list)
    graph_sizes = {row["graph_id"]: row["n_vertices"] for row in data["graphs"]}
    for row in data["exact_results"]:
        grouped[row["graph_id"]].append(row)
    for row in data["graph_labels"]:
        key = row["graph_id"]
        expected = label_for(row["run_id"], key, graph_sizes[key], grouped[key])
        demand(all(row[field] == expected.get(field) for field in FIELDS["graph_labels"]),
               f"Graph labels disagree with completed proofs for {key}")
        for label in ("c", "c_L", "gamma"):
            status, lower, upper = [row[f"{label}_{part}"] for part in ("status", "lb", "ub")]
            demand(status in {"exact", "bounded", "unknown"} and 1 <= lower <= upper, "Invalid label bounds")
            demand((row[label] == lower == upper) if status == "exact" else row[label] is None,
                   "Only exact labels can store a value")
        if row["c"] is not None and row["c_L"] is not None:
            demand(row["c"] <= row["c_L"] and row["gap_lazy"] == row["c_L"] - row["c"], "Invalid lazy gap")
        if row["gamma"] is not None and row["c_L"] is not None:
            demand(row["c_L"] <= row["gamma"], "Invalid domination upper bound")
    for rows in grouped.values():
        outcomes = {}
        times = {}
        for row in rows:
            key = row["mode"], row["k"]
            if row["mode"] == "none" or row["status"] != "completed":
                continue
            demand(outcomes.setdefault(key, row["is_k_copwin"]) == row["is_k_copwin"], "Exact solvers disagree")
            time = row["capture_time_cop_turns"]
            if time is not None:
                demand(times.setdefault(key, time) == time, "Exact capture backends disagree")
        for (mode, k), time in times.items():
            if mode == "lazy":
                demand(outcomes.get(("ordinary", k)) is not False and times.get(("ordinary", k), time) <= time,
                       "Ordinary play cannot take longer at equal k")
        for mode in ("ordinary", "lazy"):
            wins = [value for (m, _), value in sorted(outcomes.items()) if m == mode]
            sequence = [value for (m, _), value in sorted(times.items()) if m == mode]
            demand(wins == sorted(wins) and sequence == sorted(sequence, reverse=True), "Exact results violate monotonicity")


def _validate_features(data, indexes):
    runtime = indexes["feature_runtime"]
    result_statuses = {"exact", "estimated", "bounded", "heuristic", "numeric", "partial", "computed"}
    for row in data["feature_runtime"]:
        task = indexes["tasks"].get((row["task_id"],))
        demand(task is not None and task["task_type"] == "feature_group" and task["graph_id"] == row["graph_id"],
               "Feature runtime has no corresponding feature group task")
        demand(row["status"] in TASK_STATUSES | result_statuses, "Invalid feature status")
        lower, upper = row["lower_bound"], row["upper_bound"]
        demand(lower is None or upper is None or lower <= upper, "Invalid feature bound interval")
        if row["operation"] in INVARIANTS and row["status"] in result_statuses | {"completed"}:
            key = row["graph_id"], row["feature_version"], row["operation"]
            demand(key in indexes["features_expensive"], "Feature status has no corresponding invariant row")
    for row in data["features_expensive"]:
        name = row["feature_name"]
        proof = runtime.get((row["graph_id"], row["feature_version"], name))
        demand(name in INVARIANTS and proof is not None, "Missing invariant method and status")
        if proof["status"] == "exact":
            if name == "graphlets_4":
                demand(row["value_json"] is not None and row["estimate"] is None, "Invalid graphlet census")
            else:
                demand(row["exact_value"] is not None and row["exact_value"] == proof["lower_bound"] == proof["upper_bound"]
                       and row["estimate"] is None, "Exact invariant disagrees with its certified bounds")
        else:
            demand(row["exact_value"] is None and row["value_json"] is None, "Unproved invariant stores an exact value")
    for row in data["node_features"]:
        n = indexes["graphs"][row["graph_id"],]["n_vertices"]
        demand(0 <= row["vertex"] < n, "Node feature vertex is outside the graph")


def _validate_dynamics(data, indexes):
    episodes = indexes["episodes"]
    trace_sizes = Counter(row["episode_id"] for row in data["episode_steps"])
    for row in data["episode_dynamics"]:
        episode = episodes.get((row["episode_id"],))
        demand(episode is not None and episode["task_status"] == "completed", "Dynamics has no completed episode")
        demand(row["observations"] == episode["plies_executed"] + 1 and 0 <= row["repeated_states"] < row["observations"],
               "Invalid dynamics observation count")
        has_trace = bool(trace_sizes) if row["steps_saved"] is None else row["steps_saved"]
        demand(trace_sizes[row["episode_id"]] == (row["observations"] if has_trace else 0), "Missing or unexpected episode steps")
        expected = {"captured": (True, "event", episode["cop_turns_executed"]),
                    "turn_limit": (False, "administrative", episode["cop_turns_executed"]),
                    "proven_policy_cycle": (False, "proven_cycle", episode["turn_limit"])}
        actual = row["event_observed"], row["censoring_status"], row["followup_cop_turns"]
        demand(actual == expected.get(episode["outcome"], (None, "invalid", None)), "Inconsistent episode censoring")
    for row in data["episode_context"]:
        episode = episodes.get((row["episode_id"],))
        demand(episode is not None, "Missing episode for experiment context")
        if row["mode_min_k"] is not None:
            demand(row["cop_count_excess"] == episode["k"] - row["mode_min_k"], "Invalid count above minimum k")


def _validate_graphs_and_moves(data, indexes):
    episodes = indexes["episodes"]
    edges = defaultdict(list)
    for row in data["edges"]:
        demand(row["source"] < row["target"], "Expected source < target")
        edges[row["graph_id"]].append((row["source"], row["target"]))
    traces = defaultdict(lambda: defaultdict(list))
    for row in data["moves"]:
        episode = episodes.get((row["episode_id"],))
        demand(episode is not None, "Move has no episode")
        traces[episode["graph_id"]][row["episode_id"]].append(row)
    steps = defaultdict(lambda: defaultdict(list))
    for row in data["episode_steps"]:
        episode = episodes.get((row["episode_id"],))
        demand(episode is not None and (row["episode_id"],) in indexes["episode_dynamics"], "Step has no dynamics episode")
        steps[episode["graph_id"]][row["episode_id"]].append(row)
    domination = defaultdict(list)
    for row in data["exact_results"]:
        if row["objective"] == "domination" and row["status"] == "completed":
            domination[row["graph_id"]].append(row)
    for meta in data["graphs"]:
        key = meta["graph_id"]
        graph = from_edges(meta["n_vertices"], edges[key], require_connected=False)
        demand(graph_id(graph) == key and graph.number_of_edges() == meta["n_edges"]
               and meta["is_connected"] == nx.is_connected(graph), "Graph id, edge count or connectivity mismatch")
        for row in domination[key]:
            _validate_domination(graph, row)
        if key in traces or key in steps:
            board = Board(graph)
            for episode_id, moves in traces[key].items():
                check_trace(board, episodes[episode_id,], moves)
            for episode_id, rows in steps[key].items():
                _check_steps(board, episodes[episode_id,], indexes["episode_dynamics"][episode_id,], rows)


def _check_steps(board, episode, dynamics, rows):
    state = State(tuple(json.loads(episode["initial_cops_json"])), episode["initial_robber"])
    board.validate(state)
    demand(len(rows) == dynamics["observations"], "Step log differs from dynamics observation count")
    visits = defaultdict(int)
    cop_turns = 0
    for index, row in enumerate(sorted(rows, key=lambda row: row["state_index"])):
        demand(row["state_index"] == index, "Step log skips states")
        if index:
            cop_turns += state.phase == Phase.COP
            demand(row["action_phase"] == state.phase.name and row["chosen_action_json"] is not None,
                   "Step action uses the wrong phase")
            state = board.advance(state, json.loads(row["chosen_action_json"]), episode["mode"])
        else:
            demand(row["action_phase"] is None and row["chosen_action_json"] is None, "Initial state has an action")
        demand(row["state_phase"] == state.phase.name and row["state_captured"] == state.captured
               and tuple(json.loads(row["cops_json"])) == state.cops and row["robber_vertex"] == state.robber
               and row["round_index"] == cop_turns, "Step positions disagree with legal transitions")
        controlled = board.coverage(state.cops)
        safe_moves = (sum(vertex not in controlled for vertex in board.closed[state.robber])
                      if state.phase == Phase.ROBBER and not state.captured else None)
        demand(row["safe_robber_moves"] == safe_moves and row["uncontrolled_vertices"] == board.n - len(controlled),
               "Step reports incorrect safe moves or control coverage")
        demand(row["prior_visits"] == visits[state] and row["state_seen_previously"] == bool(visits[state]),
               "Incorrect repeated-state count")
        visits[state] += 1
    demand(state.captured == (episode["outcome"] == "captured") and cop_turns == episode["cop_turns_executed"],
           "Final logged state disagrees with episode result")


def _validate_domination(graph, row):
    message = f"Invalid domination certificate for {row['task_id']}"
    demand(row["dominating_set_json"] is not None, message)
    vertices = json.loads(row["dominating_set_json"])
    lower, upper = row["lower_bound"], row["upper_bound"]
    demand(lower is not None and upper is not None and 1 <= lower <= upper <= len(graph), message)
    demand(isinstance(vertices, list) and len(vertices) == upper
           and all(type(vertex) is int and vertex in graph for vertex in vertices), message)
    chosen = set(vertices)
    demand(len(chosen) == upper and all(v in chosen or any(neighbor in chosen for neighbor in graph[v])
                                      for v in graph), message)


def check_trace(board, episode, trace):
    start = State(tuple(json.loads(episode["initial_cops_json"])), episode["initial_robber"])
    board.validate(start)
    state = start
    total_moves = cop_turn_count = 0
    for ply, row in enumerate(sorted(trace, key=lambda move: move["ply"]), 1):
        demand(row["ply"] == ply and row["phase"] == state.phase.name
               and tuple(json.loads(row["cops_before_json"])) == state.cops and row["robber_before"] == state.robber,
               "Trace has a discontinuity")
        cops, robber = tuple(json.loads(row["cops_after_json"])), row["robber_after"]
        if state.phase == Phase.COP:
            cop_turn_count += 1
            total_moves += sum(a != b for a, b in zip(state.cops, cops))
        action = cops if state.phase == Phase.COP else robber
        state = board.advance(state, action, episode["mode"])
        demand((state.cops, state.robber, state.captured) == (cops, robber, row["captured"]),
               "Trace does not match the game transitions")
    demand(len(trace) == episode["plies_executed"] and total_moves == episode["cop_moves_total"]
           and cop_turn_count == episode["cop_turns_executed"], "Trace length differs from episode counters")
    demand(state.captured == (episode["outcome"] == "captured"), "Trace ends with a different outcome")
