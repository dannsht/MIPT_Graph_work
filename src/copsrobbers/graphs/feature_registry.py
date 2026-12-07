"""Published feature definitions and schemas shared by extraction and ML."""

from collections import Counter

import numpy as np

from copsrobbers.identity import json_text

GROUP_VERSION = "2"
STATISTICS = {
    "min": "Minimum", "max": "Maximum", "mean": "Arithmetic mean", "median": "Median",
    "std": "Population standard deviation", "q10": "10th percentile", "q25": "25th percentile",
    "q75": "75th percentile", "q90": "90th percentile",
}
GRAPH_KEYS = ("graph_id", "feature_version")
OPERATIONS = {
    "basic": ("basic",), "structural": ("distances", "centrality", "topology", "spectral", "communities"),
    "expansion": ("expansion",), "coverage": ("coverage",), "expensive": (
        "clique", "independence", "domination", "treewidth", "colouring", "cycle_counts", "graphlets",
    ),
}
BASE = {
    "n_vertices": "Number of vertices",
    "n_edges": "Number of undirected edges",
    "density": "Edge count divided by the number of unordered vertex pairs (zero for a singleton)",
    "degree_variance": "Population variance of the vertex degree",
    "degree_skewness": "Standardized third central moment of vertex degree, undefined at zero variance",
    "degree_excess_kurtosis": "Standardized fourth central moment of vertex degree minus three, undefined at zero variance",
    "degree_entropy_bits": "Shannon entropy of the empirical distribution of vertex degrees in bits",
    "degree_min_fraction": "Fraction of vertices attaining the minimum degree",
    "degree_max_fraction": "Fraction of vertices attaining the maximum degree",
    "leaf_count": "Number of degree-one vertices",
    "assortativity": "Pearson correlation of endpoint degrees across edges, undefined at zero variance",
    "degeneracy": "Largest core number",
    "max_core_size": "Number of vertices in the highest nonempty k-core",
    "core_distribution_json": "Histogram mapping core numbers to counts of vertices",
    "component_count": "Number of connected components",
}
DISTANCES = {
    "diameter": "Largest shortest-path distance in the whole graph, available only for connected exhaustive runs",
    "radius": "Smallest eccentricity in the whole graph, available only for connected exhaustive runs",
    "mean_shortest_path": "Mean distance among ordered distinct pairs in a connected graph, exhaustive only",
    "diameter_lower_bound": "Maximum finite distance observed from the supplied source set",
    "mean_shortest_path_estimate": "Average distance from sampled sources to other vertices of a connected graph",
    "distance_sample_size": "Number of BFS source vertices",
    "distance_sample_seed": "Seed controlling BFS source sampling",
    "shortest_path_distribution_json": "Histogram of finite ordered distinct-pair distances from the sampled sources",
    "unreachable_pair_count": "Ordered source-to-target pairs having no path",
    "global_efficiency": "Mean inverse distance between distinct vertices, including zero contribution from unreachable pairs",
}
TOPOLOGY = {
    "is_planar": "Whether the graph can be embedded in the plane",
    "is_bipartite": "Whether the graph has a two-colouring",
    "is_chordal": "Whether every cycle of length greater than three has a chord",
    "vertex_connectivity": "Minimum cardinality of a disconnecting vertex set in the usual NetworkX convention",
    "edge_connectivity": "Minimum cardinality of a disconnecting edge set",
    "bridge_count": "Number of edges whose deletion increases the component count",
    "articulation_count": "Number of vertices whose deletion increases the component count",
    "biconnected_component_count": "Number of nontrivial biconnected vertex blocks, including bridges",
    "biconnected_sizes_json": "Histogram mapping biconnected block sizes to block counts",
    "girth": "Length of the shortest cycle, undefined in a forest",
    "cyclomatic_number": "Number of edges minus vertices plus connected components",
    "cycle_vertex_fraction": "Fraction of vertices incident to an edge that is part of a cycle",
    "triangle_count": "Number of undirected triangles",
    "transitivity": "Fraction of length-two wedges closed by an edge",
}
SPECTRAL = {
    "adjacency_spectral_radius": "Maximum absolute adjacency eigenvalue",
    "adjacency_eigen_max": "Largest adjacency eigenvalue in algebraic order",
    "adjacency_eigen_min": "Smallest adjacency eigenvalue in algebraic order",
    "adjacency_spectral_gap": "Difference between the two largest adjacency eigenvalues",
    "algebraic_connectivity": "Second smallest combinatorial Laplacian eigenvalue (zero for a disconnected graph)",
    "normalized_laplacian_gap": "Second smallest eigenvalue of the normalized Laplacian",
    "normalized_laplacian_max": "Largest normalized Laplacian eigenvalue",
    "spectral_bipartivity": "Exp of the log sum even spectral moments minus log Estrada index, evaluated through cosh",
    "spectral_entropy": "Shannon entropy in nats of the nonnegative normalized Laplacian eigenvalues divided by their sum",
}
COMMUNITIES = {
    "community_count": "Number of detected communities",
    "community_modularity": "Newman–Girvan modularity of the detected partition",
    "community_largest_fraction": "Fraction of vertices in the largest detected community",
    "intercommunity_edge_fraction": "Fraction of edges joining vertices in different detected communities",
    "community_seed": "Seed controlling Louvain community search",
    "separator_size_estimate": "Size of the candidate balanced separator with smallest separator size",
    "separator_largest_component": "Number of vertices in the largest remaining connected component after the separator",
}
EXPANSION = {
    "normalized_ball_mean": "Mean closed-ball size divided by the graph order",
    "normalized_ball_std": "Population standard deviation of closed-ball size divided by the graph order",
    "growth_mean": "Mean of (|B_r|-|B_{r-1}|)/|B_{r-1}|",
    "growth_std": "Population standard deviation of relative expansion from the previous radius",
    "ball_ratio_mean": "Mean ratio |B_r|/|B_{r-1}|",
    "ball_ratio_std": "Population standard deviation of |B_r|/|B_{r-1}|",
    "ball_cv": "Population standard deviation divided by the mean closed-ball size over sampled roots",
}
COVERAGE = {
    "common_neighbors": "Number of common open neighbours",
    "closed_intersection": "Number of vertices in both closed neighbourhoods",
    "closed_jaccard": "Closed-neighbourhood intersection divided by the union",
    "closed_union": "Number of vertices in at least one of the two closed neighbourhoods",
    "redundant_fraction": "Repeated coverage divided by the sum of the two closed-neighbourhood sizes",
    "pair_coverage_fraction": "Closed-neighbourhood union divided by graph order",
}
NODE = {
    "degree": "Number of open neighbours of the vertex",
    "core_number": "Largest k for which the vertex belongs to the k-core",
    "local_clustering": "Fraction of pairs of neighbours that are adjacent",
    "degree_centrality": "Degree divided by the maximum possible degree, zero for a singleton",
}
INVARIANTS = {
    "clique_number": "Maximum size of a clique",
    "maximal_clique_size": "Size of a maximal clique produced by the deterministic degree-first algorithm",
    "independence_number": "Maximum size of an independent set",
    "vertex_cover_number": "Minimum size of a vertex set meeting every edge",
    "clique_cover_number": "Minimum number of cliques partitioning all vertices",
    "domination_number": "Minimum size of a vertex set whose closed neighbourhoods cover the graph",
    "domination_greedy_size": "Size of a dominating set from deterministic greedy coverage",
    "treewidth": "Minimum, over all tree decompositions, of the largest bag size minus one",
    "chromatic_number": "Minimum number of colours needed for a proper colouring",
    **{f"cycles_{length}": f"Number of undirected simple cycles of length {length}" for length in (4, 5, 6)},
    **{f"induced_cycles_{length}": f"Number of chordless cycles of length {length}" for length in (3, 4, 5, 6)},
    "graphlets_4": "Histogram of all induced four-vertex subgraphs indexed by sorted degree sequence",
}


def stat_fields(prefix):
    return tuple(f"{prefix}_{key}" for key in STATISTICS)


def stats(values, prefix):
    if not len(values):
        return {}
    array = np.asarray(values, dtype=float)
    q10, q25, median, q75, q90 = (float(value) for value in np.quantile(array, (.1, .25, .5, .75, .9)))
    return dict(zip(stat_fields(prefix), (float(array.min()), float(array.max()), float(array.mean()), median,
                                          float(array.std()), q10, q25, q75, q90)))


def histogram(values):
    return json_text(dict(Counter(values)))


CENTRALITIES = {
    "degree_centrality": "Degree divided by graph order minus one, or zero for a singleton",
    "closeness": "Wasserman–Faust closeness centrality",
    "betweenness": "Normalized undirected shortest-path betweenness centrality",
    "eigenvector_centrality": "Unit L2 Perron eigenvector centrality on a connected graph",
    "pagerank": "PageRank probability at damping factor 0.85",
    "local_efficiency": "Global efficiency within the induced open neighbourhood",
    "local_clustering": "Fraction of pairs of neighbours that are adjacent",
}
FEATURE_GROUP_TABLES = {
    "basic": ("features_basic",), "structural": ("features_structural",),
    "expansion": ("features_expansion", "features_expansion_cover"),
    "coverage": ("features_coverage", "features_coverage_k", "features_coverage_vertices"),
    "expensive": ("features_expensive",),
}
FEATURE_FIELDS = {
    "features_basic": (*GRAPH_KEYS, *BASE, *stat_fields("degree"), *stat_fields("core")),
    "features_structural": (*GRAPH_KEYS, *DISTANCES, *stat_fields("eccentricity"), *TOPOLOGY, *SPECTRAL, *COMMUNITIES,
                            *(field for metric in CENTRALITIES for field in stat_fields(metric)),
                            *stat_fields("biconnected_size"), *stat_fields("community_size"), *stat_fields("conductance")),
    "features_expansion": (*GRAPH_KEYS, "radius", "sample_size", "sample_seed", *stat_fields("ball_size"),
                           *stat_fields("bfs_layer"), *EXPANSION),
    "features_expansion_cover": (*GRAPH_KEYS, "cover_percent", "sample_size", "sample_seed", "reach_count",
                                 *stat_fields("cover_radius")),
    "features_coverage": (*GRAPH_KEYS, "pair_type", "pairs_used", "pairs_total", "pair_sampling_method", "sample_seed",
                          *(field for metric in COVERAGE for field in stat_fields(metric))),
    "features_coverage_k": (*GRAPH_KEYS, "k", "covered_vertices", "covered_fraction", "marginal_vertices",
                            "marginal_fraction"),
    "features_coverage_vertices": (*GRAPH_KEYS, "dominated_fraction", "open_twin_count", "closed_twin_count",
                                   "best_two_coverage_vertices", "best_two_coverage_fraction", "best_two_status"),
    "features_expensive": (*GRAPH_KEYS, "feature_name", "exact_value", "estimate", "value_json"),
    "feature_runtime": (*GRAPH_KEYS, "operation", "group_name", "task_id", "method", "status", "lower_bound",
                        "upper_bound", "wall_s", "peak_rss_bytes", "error_message"),
    "feature_registry": ("table_name", "feature_name", "definition", "method", "result_type", "cost_level"),
    "node_features": (*GRAPH_KEYS, "vertex", *NODE),
}
FEATURE_KEYS = {table: GRAPH_KEYS for table in FEATURE_FIELDS}
FEATURE_KEYS.update({
    "features_expansion": (*GRAPH_KEYS, "radius"), "features_expansion_cover": (*GRAPH_KEYS, "cover_percent"),
    "features_coverage": (*GRAPH_KEYS, "pair_type"), "features_coverage_k": (*GRAPH_KEYS, "k"),
    "features_expensive": (*GRAPH_KEYS, "feature_name"), "feature_runtime": (*GRAPH_KEYS, "operation"),
    "feature_registry": ("table_name", "feature_name"), "node_features": (*GRAPH_KEYS, "vertex"),
})
INTEGER_FEAT = set("""
    n_vertices n_edges leaf_count degeneracy max_core_size component_count diameter radius diameter_lower_bound
    distance_sample_size distance_sample_seed unreachable_pair_count vertex_connectivity edge_connectivity bridge_count
    articulation_count biconnected_component_count girth cyclomatic_number triangle_count community_count community_seed
    separator_size_estimate separator_largest_component sample_size sample_seed cover_percent reach_count pairs_used
    pairs_total k covered_vertices marginal_vertices open_twin_count closed_twin_count best_two_coverage_vertices
    exact_value estimate vertex degree core_number
""".split())
BOOL_FEAT = {"is_planar", "is_bipartite", "is_chordal"}
TEXT_FEAT = set("""
    graph_id feature_version pair_type pair_sampling_method best_two_status feature_name operation group_name task_id
    method status error_message table_name definition result_type cost_level
""".split())


def value_type(table, name):
    if name in TEXT_FEAT:
        return "text"
    if name in BOOL_FEAT:
        return "bool"
    if name.endswith("_json"):
        return "json"
    if name in INTEGER_FEAT or name.endswith("_bytes") or name in {"lower_bound", "upper_bound"}:
        return "int"
    return "float"


def _summary_definitions(prefix, definition):
    return {f"{prefix}_{key}": f"{description} of {definition.lower()}" for key, description in STATISTICS.items()}


def registry(groups, node_features=False):
    feature_rows = []

    def add(table, definitions, method, cost):
        feature_rows.extend(dict(table_name=table, feature_name=feature, definition=definition,
                                 method=method, result_type=value_type(table, feature), cost_level=cost)
                            for feature, definition in definitions.items())

    if "basic" in groups:
        add("features_basic", BASE | _summary_definitions("degree", "Vertex degree")
            | _summary_definitions("core", "Vertex core number"), "Degree, edge moments and core peeling", "basic")
    if "structural" in groups:
        add("features_structural", DISTANCES | _summary_definitions("eccentricity", "Vertex eccentricity"),
            "BFS from all vertices or a seeded sample", "structural")
        add("features_structural", TOPOLOGY | _summary_definitions("biconnected_size", "Biconnected block size"),
            "NetworkX graph algorithms and edge triangle enumeration", "structural")
        add("features_structural", SPECTRAL, "Symmetric eigensolver on adjacency or Laplacian matrix", "structural")
        add("features_structural", COMMUNITIES | _summary_definitions("community_size", "Community size")
            | _summary_definitions("conductance", "Community conductance"), "Louvain and BFS level separators", "structural")
        for metric, definition in CENTRALITIES.items():
            add("features_structural", _summary_definitions(metric, definition), "NetworkX centrality", "structural")
    if "expansion" in groups:
        add("features_expansion", EXPANSION | _summary_definitions("ball_size", "Closed radius-r BFS ball size")
            | _summary_definitions("bfs_layer", "Number of vertices at distance r"), "BFS from all or seeded roots", "game-oriented")
        add("features_expansion_cover", {"reach_count": "Number of sources reaching the target fraction"}
            | _summary_definitions("cover_radius", "First radius reaching the requested graph fraction"),
            "BFS with integer threshold ceiling and inclusive distance zero", "game-oriented")
    if "coverage" in groups:
        add("features_coverage", {name: formula for metric, definition in COVERAGE.items()
                                  for name, formula in _summary_definitions(metric, definition).items()},
            "Exact or sampled pairs, separated by pair type", "game-oriented")
        add("features_coverage_k", {"covered_vertices": "Size of the union of closed neighbourhoods of greedy k centres",
                                    "covered_fraction": "Greedy coverage count over graph order",
                                    "marginal_vertices": "Newly covered vertices contributed by the kth centre",
                                    "marginal_fraction": "Newly covered vertices contributed by the kth centre over graph order"},
            "Greedy marginal coverage with vertex ID tie-break", "game-oriented")
        add("features_coverage_vertices", {
            "dominated_fraction": "Fraction of vertices whose closed neighbourhood is contained in another's (including ties)",
            "open_twin_count": "Number of vertices with at least one equal open neighbourhood",
            "closed_twin_count": "Number of vertices with at least one equal closed neighbourhood",
            "best_two_coverage_vertices": "Largest union of two distinct closed neighbourhoods examined",
            "best_two_coverage_fraction": "Largest examined two-centre union divided by graph order",
        }, "Closed-neighbourhood containment, signature counts and pair unions", "game-oriented")
    if "expensive" in groups:
        for feature, definition in INVARIANTS.items():
            result_type = "json" if feature == "graphlets_4" else "int"
            feature_rows.append(dict(table_name="features_expensive", feature_name=feature, definition=definition,
                                     method="Method and proof status in feature_runtime", result_type=result_type,
                                     cost_level="expensive"))
    if node_features:
        add("node_features", NODE, "Adjacency, core peeling and triangle intersections", "structural")
    return feature_rows
