"""Worker entry point for independently checkpointed feature groups."""

from time import perf_counter

from threadpoolctl import threadpool_limits

from copsrobbers.experiments.budget import Limit
from copsrobbers.graphs import invariants, structural
from copsrobbers.graphs.coverage import zone_coverage
from copsrobbers.graphs.expansion import neighborhood_expansion

STRUCTURAL = {
    "distances": (structural.distances, "breadth-first search"),
    "centrality": (structural.centralities, "NetworkX small-graph centrality and local clustering"),
    "topology": (structural.topology, "graph traversal, exact topology and flow cut algorithms"),
    "spectral": (structural.spectral, "dense symmetric or sparse ARPACK eigensolver"),
    "communities": (structural.communities, "seeded Louvain and balanced BFS level separators"),
}


def _structural(board, config, feature_seed, check):
    values, runtime = {}, []
    deadline = perf_counter() + config["timeout_s"] * 0.8
    for operation, (function, method) in STRUCTURAL.items():
        started = perf_counter()

        def part_check():
            check()
            if perf_counter() >= deadline:
                raise Limit("timeout", "Structural group exceeded its cooperative deadline")

        try:
            part_check()
            part, status, message = function(board, config, feature_seed, part_check)
        except Limit as exc:
            if exc.status != "timeout":
                raise
            part, status, message = {}, exc.status, str(exc)
        values.update(part)
        runtime.append(dict(operation=operation, method=method, status=status,
                            wall_s=perf_counter() - started, error_message=message))
    return {"features_structural": [values]}, runtime


def materialize(board, args, check):
    group, operation, config = args["group"], args["operation"], args["group_config"]
    row, feature_seed = args["row"], args["feature_seed"]
    runtime = []
    method, status = operation, "exact"
    if group == "basic":
        method = "degree moments, empirical histogram and core peeling"
        values = {"features_basic": [structural.basics(board)]}
    elif group == "nodes":
        method = "adjacency, core peeling and triangle intersections"
        values = {"node_features": structural.nodes(board)}
    elif group == "structural":
        with threadpool_limits(limits=1):
            values, runtime = _structural(board, config, feature_seed, check)
        status = "computed" if all(item["status"] in {"exact", "numeric"} for item in runtime) else "partial"
    elif group == "expansion":
        expansion, reach, exact = neighborhood_expansion(board, config, feature_seed, check)
        method = "exhaustive BFS" if exact else "seeded source BFS"
        status = "exact" if exact else "estimated"
        values = {"features_expansion": expansion, "features_expansion_cover": reach}
    elif group == "coverage":
        pair, greedy, vertices = zone_coverage(board, config, feature_seed, check)
        method = "closed-neighbourhood intersections, pair sampling and greedy marginal control"
        status = "exact" if all(row["pair_sampling_method"] == "census" for row in pair) else "estimated"
        values = {"features_coverage": pair, "features_coverage_k": greedy, "features_coverage_vertices": [vertices]}
    else:
        features, runtime = invariants.describe(board, config, operation, check)
        method, status = "invariant-specific certificates and exact search", "computed"
        values = {"features_expensive": features}
    result = {name: [{key: row[key] for key in ("graph_id", "feature_version")} | fields for fields in rows]
              for name, rows in values.items()}
    result["feature_runtime"] = [dict(row, method=method, status=status), *(dict(row, **item) for item in runtime)]
    return result
