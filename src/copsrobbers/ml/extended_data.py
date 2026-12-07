"""Proof-only labels, static feature inputs, and a shared grouped split for ML tasks."""

from collections import Counter, defaultdict
from math import isfinite
from pathlib import Path
from statistics import fmean
from time import perf_counter

from copsrobbers.analysis.statistics import GAME_OUTCOMES
from copsrobbers.datasets.export import GRAPH_FIELDS
from copsrobbers.datasets.validate import load_table, unique
from copsrobbers.experiments.budget import Limit
from copsrobbers.game.rules import Board
from copsrobbers.graphs.feature_registry import FEATURE_GROUP_TABLES, INVARIANTS
from copsrobbers.graphs.features import STRUCTURAL, extract
from copsrobbers.graphs.storage import read_graph_tables
from copsrobbers.identity import digest, seed
from copsrobbers.ml.split import _partition_counts, graph_groups, ood_ids

ABLATIONS = ("size_density", "degree", "structural", "expansion", "coverage", "expensive", "all")
SIZE = ("n_vertices", "density")
DEGREES = ("n_edges", "degree_min", "degree_max", "degree_mean", "degree_std", "degree_q25", "degree_q50", "degree_q75",
           "degree_gini", "degree_cv")
CLASSIFICATION = {"c", "c_L", "gamma", "gap_lazy", "capture_win"}
STRATEGY_TARGETS = {"capture_probability", "strategy_efficiency"}
EXACT_TARGETS = CLASSIFICATION | {"ratio_lazy", "capture_time"}
EPISODE_CONTEXT = {"mode": "mode", "k": "k", "cop_policy": "cop_policy_id", "robber_policy": "robber_policy_id",
                   "design": "design", "placement": "placement_policy_id", "turn_limit": "turn_limit"}
BASE_FIELDS = ("task_id", "graph_id", "target", "mode", "k", "cop_policy", "robber_policy", "design", "placement", "turn_limit",
               "metric", "y_true", "label_source", "n_observations", "n_captured")
SPLIT_FIELDS = ("split_id", "graph_id", "group_id", "split", "protocol", "seed")


def optional_table(directory, table):
    return load_table(directory, table) if (Path(directory) / f"{table}.csv").is_file() else []


def task_name(target):
    if len(target) == 1:
        return target["name"]
    return f"{target['name']}_{target['mode']}_k{target['k']}_{digest(target)[:8]}"


def _label(row, field):
    return row[field] if row.get(f"{field}_status") == "exact" else None


def _labels(target, rows, exact, episodes):
    name = target["name"]
    if name in {"capture_time", "capture_win"}:
        labels = {}
        for row in exact:
            if (row["mode"], row["k"], row["status"]) != (target["mode"], target["k"], "completed"):
                continue
            if name == "capture_win" and row["objective"] in {"win", "capture_time"}:
                labels[row["graph_id"]] = (int(row["is_k_copwin"]), "exact_game", 1, None)
            if name == "capture_time" and row["objective"] == "capture_time" and row["is_k_copwin"]:
                labels[row["graph_id"]] = (row["capture_time_cop_turns"], "exact_winning_capture_time", 1, None)
        return labels
    if name in STRATEGY_TARGETS:
        by_graph = defaultdict(list)
        for row in episodes:
            if _matching_episode(target, row):
                by_graph[row["graph_id"]].append(row["capture_time_cop_turns"])
        labels = {}
        for graph, times in by_graph.items():
            captured = [time for time in times if time is not None]
            if name == "capture_probability":
                outcome = len(captured) / len(times)
            elif target["metric"] == "restricted_mean_capture_time":
                horizon = target["turn_limit"]
                outcome = fmean(horizon if time is None else time for time in times)
            else:
                if not captured:
                    continue
                outcome = fmean(captured)
            labels[graph] = (outcome, "observed_strategy_horizon", len(times), len(captured))
        return labels
    labels = {}
    for row in rows:
        if name in {"gap_lazy", "ratio_lazy"}:
            ordinary, lazy = _label(row, "c"), _label(row, "c_L")
            if ordinary is None or lazy is None:
                continue
            value = lazy - ordinary if name == "gap_lazy" else lazy / ordinary
        else:
            value = _label(row, name)
        if value is not None:
            labels[row["graph_id"]] = (value, "exact_graph_labels", 1, None)
    return labels


def _matching_episode(target, row):
    return row["outcome"] in GAME_OUTCOMES and all(row[column] == target[field] for field, column in EPISODE_CONTEXT.items())


def probe_values(episodes, probe):
    grouped = defaultdict(list)
    for row in episodes:
        if _matching_episode(probe, row):
            grouped[row["graph_id"]].append(row)
    results, runtime = {}, {}
    for graph, rows in grouped.items():
        if len(rows) < probe["min_observations"]:
            continue
        captured = [row["capture_time_cop_turns"] for row in rows if row["outcome"] == "captured"]
        horizon = probe["turn_limit"]
        results[graph] = dict(simulation__capture_fraction=len(captured) / len(rows),
                              simulation__restricted_mean_capture_turns=(sum(captured) + (len(rows) - len(captured)) * horizon) / len(rows),
                              simulation__mean_cop_moves=fmean(row["cop_moves_total"] for row in rows),
                              simulation__mean_robber_moves=fmean(row["robber_moves_total"] for row in rows))
        measured = [row["wall_s"] for row in rows if row["wall_s"] is not None]
        if measured:
            runtime[graph] = sum(measured)
    return results, runtime


def _scalar(value):
    return isinstance(value, (int, float)) and isfinite(value)


def feature_values(table, row):
    if table == "features_basic":
        aliases = {"degree_median": "degree_q50"}
        return {aliases.get(key, key): value for key, value in row.items() if _scalar(value)}
    if table == "features_structural":
        summary_prefixes = ("eccentricity", "degree_centrality", "closeness", "betweenness", "eigenvector_centrality",
                            "pagerank", "local_efficiency", "local_clustering", "biconnected_size", "community_size", "conductance")
        return {f"structural__{key}": value for key, value in row.items() if _scalar(value)
                and not (key.endswith("_seed") or key in {"distance_sample_size", "unreachable_pair_count"})
                and (not key.startswith(tuple(f"{prefix}_" for prefix in summary_prefixes))
                     or key.endswith(("_min", "_max", "_mean", "_median", "_std")))}
    if table == "features_expansion":
        prefix = f"expansion__r{row['radius']}"
        keys = ("ball_size_min", "ball_size_max", "ball_size_mean", "ball_size_std", "ball_size_q25", "ball_size_q75",
                "bfs_layer_mean", "bfs_layer_std", "growth_mean", "ball_cv")
    elif table == "features_expansion_cover":
        prefix = f"expansion__cover{row['cover_percent']}"
        keys = ("cover_radius_mean", "cover_radius_std", "cover_radius_max")
    elif table == "features_coverage":
        prefix = f"coverage__{row['pair_type']}"
        keys = ("common_neighbors_mean", "closed_intersection_mean", "closed_jaccard_mean", "closed_jaccard_std",
                "closed_union_mean", "closed_union_max", "redundant_fraction_mean")
    elif table == "features_coverage_k":
        prefix, keys = f"coverage__k{row['k']}", ("covered_fraction", "marginal_fraction")
    elif table == "features_coverage_vertices":
        prefix = "coverage__vertices"
        keys = ("dominated_fraction", "open_twin_count", "closed_twin_count", "best_two_coverage_fraction")
    elif table == "features_expensive":
        name = row["feature_name"]
        if name not in INVARIANTS or name.startswith("domination_"):
            return {}
        prefix, keys = f"expensive__{name}", ("exact_value", "estimate")
    else:
        return {}
    return {f"{prefix}__{key}": row[key] for key in keys if _scalar(row.get(key))}


def _features(data, graphs):
    result = {}
    structural_legacy = set(STRUCTURAL) - {"domination_greedy_ub", "distance_sample_size"}
    for row in graphs:
        result[row["graph_id"]] = {key: value for key, value in row.items() if key in structural_legacy and _scalar(value)}
    for tables in FEATURE_GROUP_TABLES.values():
        for table in tables:
            records = optional_table(data, table)
            versions = defaultdict(set)
            for row in records:
                key = row["graph_id"]
                if key not in result:
                    raise ValueError(f"Unknown graph_id in {table}")
                versions[key].add(row["feature_version"])
                result[key].update(feature_values(table, row))
            if any(len(group) > 1 for group in versions.values()):
                raise ValueError(f"Multiple feature versions in {table}")
    return result


def ablation_columns(columns, level):
    if level == "with_simulation":
        return list(columns)
    depth = ABLATIONS.index(level)
    if depth == 0:
        return [column for column in SIZE if column in columns]
    if depth == 1:
        return [column for column in columns if column in SIZE or column in DEGREES or column.startswith("degree_")]
    groups = {"expansion": 3, "coverage": 4, "expensive": 5}
    return [column for column in columns if not column.startswith("simulation__")
            and depth >= groups.get(column.split("__", 1)[0], 0)]


def _shared_splits(rows, groups, samples, options, targets):
    protocols, split_rows = {}, []
    all_groups = set(groups.values())
    for protocol in options["protocols"]:
        rules = options["ood"]
        if protocol == "ood_size":
            rules = {**rules, "families": [], "p_ranges": [], "alpha_ranges": []}
        if protocol == "ood_family":
            rules = {**rules, "n": [], "p_ranges": [], "alpha_ranges": []}
        holdout = (set() if protocol == "iid" else {groups[key] for key in ood_ids(samples, rules) if key in groups})
        names = ("train", "validation", "test") if protocol == "iid" else ("train", "validation")
        forced_train = set()
        if options["rare_class_policy"] == "train_only":
            for targets_rows in targets.values():
                if not targets_rows or targets_rows[0]["target"] not in CLASSIFICATION:
                    continue
                class_groups = defaultdict(set)
                for row in targets_rows:
                    group = groups[row["graph_id"]]
                    if group not in holdout:
                        class_groups[row["y_true"]].add(group)
                for members in class_groups.values():
                    if len(members) < options["min_class_groups"]:
                        forced_train.update(members)
        candidates = sorted(all_groups - holdout - forced_train,
                            key=lambda group: seed(options["seed"], "shared_ml_split", protocol, group))
        if len(candidates) < len(names) or (protocol != "iid" and not holdout):
            protocols[protocol] = {"status": "insufficient_data", "reason": "Too few independent graph groups in split"}
            continue
        ratios = options["fractions"][:len(names)]
        sizes = _partition_counts(len(candidates), [ratio / sum(ratios) for ratio in ratios])
        graph_assignment = dict.fromkeys(holdout, "test")
        graph_assignment.update(dict.fromkeys(forced_train, "train"))
        start = 0
        for part, size in zip(names, sizes):
            graph_assignment.update(dict.fromkeys(candidates[start:start + size], part))
            start += size
        split_id = digest("shared_ml_split", protocol, options["seed"], sorted(graph_assignment.items()))
        records = [dict(split_id=split_id, graph_id=row["graph_id"], group_id=groups[row["graph_id"]],
                        split=graph_assignment[groups[row["graph_id"]]], protocol=protocol, seed=options["seed"])
                   for row in rows]
        protocols[protocol] = {"status": "prepared", "split_id": split_id, "records": records,
                               "group_counts": dict(Counter(graph_assignment.values())), "rare_train_groups": len(forced_train)}
        split_rows.extend(records)
    return protocols, split_rows


def prepare(data, options):
    rows = load_table(data, "graph_dataset", GRAPH_FIELDS)
    unique(rows, "graph_id")
    samples = load_table(data, "graph_samples")
    exact = load_table(data, "exact_results")
    episodes = load_table(data, "episodes")
    values = _features(data, rows)
    probe, probe_times = probe_values(episodes, options["probe"]) if options["probe"] else ({}, {})
    for graph, fields in probe.items():
        values[graph].update(fields)
    max_n = options["verify_isomorphism_max_n"]
    graphs = {key: graph for key, graph in read_graph_tables(data)
              if len(graph) <= max_n or options["gnn"]["architectures"]}
    if options["gnn"]["architectures"]:
        node_index = defaultdict(dict)
        seen_versions = defaultdict(set)
        for row in optional_table(data, "node_features"):
            key = row["graph_id"]
            seen_versions[key].add(row["feature_version"])
            node_index[key][row["vertex"]] = row
        for key, layout in node_index.items():
            graph = graphs.get(key)
            if graph is not None and len(seen_versions[key]) == 1 and set(layout) == set(graph):
                graph.graph["extended_ml_node_features"] = [layout[vertex] for vertex in range(len(graph))]
    groups = graph_groups(rows, graphs, max_n)
    indexed, dataset = {}, []
    for target in options["targets"]:
        labels = _labels(target, rows, exact, episodes)
        task = task_name(target)
        task_rows = []
        for graph, (value, source, count, captured) in labels.items():
            if value is None or count < target.get("min_observations", 1):
                continue
            row = dict(task_id=task, graph_id=graph, target=target["name"], y_true=value, label_source=source,
                       n_observations=count, n_captured=captured,
                       **{field: target.get(field) for field in BASE_FIELDS[3:11]})
            task_rows.append(row)
            dataset.append({**row, **values[graph]})
        indexed[task] = task_rows
    protocols, split_rows = _shared_splits(rows, groups, samples, options, indexed)
    columns = sorted({column for row in values.values() for column in row})
    group_times = defaultdict(dict)
    for row in optional_table(data, "feature_runtime"):
        if row["operation"] == row["group_name"] or (row["group_name"] == "expensive" and row["peak_rss_bytes"] is not None):
            if row["wall_s"] is not None:
                groups_for_graph = group_times[row["graph_id"]]
                group = row["group_name"]
                groups_for_graph[group] = groups_for_graph.get(group, 0) + row["wall_s"]
    for row in rows:
        if row["feature_wall_s"] is not None:
            group_times[row["graph_id"]]["legacy"] = row["feature_wall_s"]
    for graph, duration in probe_times.items():
        group_times[graph]["probe"] = duration
    return dict(graph_rows=rows, graphs=graphs, groups=groups, values=values, columns=columns, dataset=dataset,
                targets=indexed, protocols=protocols, splits=split_rows, group_times=group_times)


def infer_features(graph, feature_seed, profile, columns):
    from copsrobbers.graphs.feature_work import materialize
    from copsrobbers.graphs.structural import basics

    board = Board(graph, distance_cache=0, require_connected=False)
    n, m = board.n, board.graph.number_of_edges()
    values = dict(n_vertices=n, n_edges=m, density=2 * m / (n * (n - 1)) if n > 1 else 0)
    if any(field.startswith(("degree_", "core_")) for field in columns):
        values.update(feature_values("features_basic", basics(board)))
    legacy = {key for key in STRUCTURAL if key not in values and key in columns}
    if profile.get("legacy", True) and legacy:
        deadline = perf_counter() + profile.get("timeout_s", 30)

        def check_legacy():
            if perf_counter() > deadline:
                raise Limit("timeout", "Legacy feature deadline exceeded")

        try:
            measured = extract(board, profile, feature_seed, check_legacy)
        except Limit:
            pass
        else:
            values.update({key: value for key, value in measured.items() if key in columns and value is not None})
    for group in ("structural", "expansion", "coverage", "expensive"):
        if group not in profile.get("groups", []) or not any(field.startswith(f"{group}__") for field in columns):
            continue
        config = profile[group]
        operations = (group,)
        if group == "expensive":
            requested = {column.split("__", 2)[1] for column in columns if column.startswith("expensive__")}
            operations = tuple(operation for operation, names in EXPENSIVE_COLUMNS.items() if names & requested)
        for operation in operations:
            deadline = perf_counter() + config["timeout_s"]

            def check():
                if perf_counter() > deadline:
                    raise Limit("timeout", "Feature deadline exceeded")

            try:
                tables = materialize(board, dict(group=group, operation=operation, group_config=config,
                                                row=dict(graph_id="inference", feature_version="2"),
                                                feature_seed=feature_seed), check)
            except Limit:
                continue
            for table, records in tables.items():
                for row in records:
                    values.update(feature_values(table, row))
    return {column: values.get(column) for column in columns}


EXPENSIVE_COLUMNS = {
    "clique": {"clique_number", "maximal_clique_size"},
    "independence": {"independence_number", "vertex_cover_number"},
    "treewidth": {"treewidth"},
    "colouring": {"chromatic_number", "clique_cover_number"},
    "cycle_counts": {name for name in INVARIANTS if name.startswith(("cycles_", "induced_cycles_"))},
    "graphlets": {"graphlets_4"},
}
