"""Sparse structural measures and bounded all-pairs computations."""

import math
import random
from collections import Counter

import networkx as nx
import numpy as np

from copsrobbers.graphs.feature_registry import histogram, stats
from copsrobbers.identity import json_text


def basics(board):
    graph, n = board.graph, board.n
    degrees = np.asarray([len(neighbors) for neighbors in board.open], dtype=float)
    frequencies = np.asarray(list(Counter(degrees).values()), dtype=float) / n
    mean, std = float(degrees.mean()), float(degrees.std())
    moment3 = moment4 = None
    if std:
        normalized = (degrees - mean) / std
        moment3 = float(np.mean(normalized ** 3))
        moment4 = float(np.mean(normalized ** 4) - 3)
    m = graph.number_of_edges()
    assortativity = None
    if m:
        endpoint_mean = float(np.sum(degrees ** 2) / (2 * m))
        endpoint_var = float(np.sum(degrees ** 3) / (2 * m) - endpoint_mean ** 2)
        if endpoint_var > 1e-12:
            endpoint_cross = math.fsum(degrees[u] * degrees[v] for u, v in graph.edges) / m
            assortativity = (endpoint_cross - endpoint_mean ** 2) / endpoint_var
    core = list(nx.core_number(graph).values())
    return dict(n_vertices=n, n_edges=m, density=nx.density(graph), degree_variance=std ** 2,
                degree_skewness=moment3, degree_excess_kurtosis=moment4,
                degree_entropy_bits=-float(np.sum(frequencies * np.log2(frequencies))),
                degree_min_fraction=float(np.mean(degrees == degrees.min())),
                degree_max_fraction=float(np.mean(degrees == degrees.max())),
                leaf_count=int(np.sum(degrees == 1)), assortativity=assortativity,
                degeneracy=max(core), max_core_size=core.count(max(core)), core_distribution_json=histogram(core),
                component_count=nx.number_connected_components(graph), **stats(degrees, "degree"), **stats(core, "core"))


def nodes(board):
    graph, n = board.graph, board.n
    core, clustering = nx.core_number(graph), nx.clustering(graph)
    return [dict(vertex=vertex, degree=len(board.open[vertex]), core_number=core[vertex],
                 local_clustering=clustering[vertex], degree_centrality=len(board.open[vertex]) / max(1, n - 1))
            for vertex in board.vertices]


def distances(board, config, feature_seed, check):
    connected = nx.is_connected(board.graph)
    n = board.n
    count = n if n <= config["distance_max_n"] else min(n, config["distance_samples"])
    if not count:
        return {}, "skipped_budget", "No distance sources configured above distance_max_n"
    exhaustive = count == n
    roots = board.vertices if exhaustive else random.Random(feature_seed).sample(board.vertices, count)
    eccentricities = []
    frequency = Counter()
    for root in roots:
        check()
        lengths = board.distances(root).values()
        eccentricities.append(max(lengths))
        frequency.update(distance for distance in lengths if distance)
    potential_pairs = count * (n - 1)
    found_pairs = sum(frequency.values())
    efficiency = sum(num / length for length, num in frequency.items()) / max(1, potential_pairs)
    row = dict(distance_sample_size=count, distance_sample_seed=feature_seed,
               shortest_path_distribution_json=json_text(dict(frequency)), unreachable_pair_count=potential_pairs - found_pairs,
               global_efficiency=efficiency)
    if not connected:
        return row, "partial", "Whole-graph diameter, radius, mean distance and eccentricity are undefined when disconnected"
    average = sum(length * num for length, num in frequency.items()) / max(1, potential_pairs)
    row.update(stats(eccentricities, "eccentricity"))
    if exhaustive:
        row.update(diameter=max(eccentricities), radius=min(eccentricities), mean_shortest_path=average)
    else:
        row.update(diameter_lower_bound=max(eccentricities), mean_shortest_path_estimate=average)
    return row, "exact" if exhaustive else "estimated", None


def centralities(board, config, feature_seed, check):
    graph, n = board.graph, board.n
    row = stats([len(path) / max(1, n - 1) for path in board.open], "degree_centrality")
    row.update(stats(list(nx.clustering(graph).values()), "local_clustering"))
    skipped = []
    if n <= config["centrality_max_n"]:
        for name, function in (("closeness", nx.closeness_centrality), ("betweenness", nx.betweenness_centrality),
                               ("eigenvector_centrality", nx.eigenvector_centrality), ("pagerank", nx.pagerank)):
            check()
            if name == "eigenvector_centrality" and not nx.is_connected(graph):
                skipped.append("eigenvector centrality on disconnected graph")
                continue
            try:
                values = function(graph)
            except nx.PowerIterationFailedConvergence:
                skipped.append(f"{name} did not converge")
            else:
                row.update(stats(list(values.values()), name))
    else:
        skipped.append("closeness, betweenness, eigenvector centrality and PageRank exceed centrality_max_n")
    if n <= config["local_efficiency_max_n"]:
        efficiencies = []
        for vertex in graph:
            check()
            efficiencies.append(nx.global_efficiency(graph.subgraph(board.open[vertex])))
        row.update(stats(efficiencies, "local_efficiency"))
    else:
        skipped.append("local efficiency exceeds local_efficiency_max_n")
    return row, "partial" if skipped else "numeric", "; ".join(skipped) or None


def topology(board, config, feature_seed, check):
    graph, n = board.graph, board.n
    bridges = {tuple(sorted(edge)) for edge in nx.bridges(graph)}
    blocks = [len(component) for component in nx.biconnected_components(graph)]
    cycle_vertices = {v for u, w in graph.edges if tuple(sorted((u, w))) not in bridges for v in (u, w)}
    cyclomatic = graph.number_of_edges() - n + nx.number_connected_components(graph)
    row = dict(is_bipartite=nx.is_bipartite(graph), bridge_count=len(bridges),
               articulation_count=sum(1 for _ in nx.articulation_points(graph)), biconnected_component_count=len(blocks),
               biconnected_sizes_json=histogram(blocks), cyclomatic_number=cyclomatic,
               cycle_vertex_fraction=len(cycle_vertices) / n, **stats(blocks, "biconnected_size"))
    skipped, triangle_pairs, wedges = [], 0, 0
    neighbors = tuple(map(set, board.open))
    for u, adjacent in enumerate(neighbors):
        if u % 64 == 0:
            check()
        wedges += len(adjacent) * (len(adjacent) - 1)
        triangle_pairs += sum(len(adjacent & neighbors[v]) for v in adjacent)
    row.update(triangle_count=triangle_pairs // 6, transitivity=triangle_pairs / wedges if wedges else 0)
    if n <= config["topology_max_n"]:
        check()
        row.update(is_planar=nx.check_planarity(graph)[0], is_chordal=nx.is_chordal(graph))
    else:
        skipped.append("planarity and chordality exceed topology_max_n")
    if n <= config["connectivity_max_n"]:
        check()
        row.update(vertex_connectivity=nx.node_connectivity(graph), edge_connectivity=nx.edge_connectivity(graph))
    else:
        skipped.append("vertex and edge connectivity exceed connectivity_max_n")
    if cyclomatic:
        if n <= config["girth_max_n"]:
            check()
            row["girth"] = nx.girth(graph)
        else:
            skipped.append("girth exceeds girth_max_n")
    return row, "partial" if skipped else "exact", "; ".join(skipped) or None


def spectral(board, config, feature_seed, check):
    from scipy.special import logsumexp
    from scipy.sparse.linalg import ArpackError, eigsh

    graph, n = board.graph, board.n
    if not graph.number_of_edges():
        row = dict(adjacency_spectral_radius=0.0, adjacency_eigen_max=0.0, adjacency_eigen_min=0.0,
                   normalized_laplacian_max=0.0, spectral_bipartivity=1.0)
        if n > 1:
            row.update(adjacency_spectral_gap=0.0, algebraic_connectivity=0.0, normalized_laplacian_gap=0.0)
        return row, "exact", None
    adjacency = nx.to_scipy_sparse_array(graph, dtype=float)
    laplacian = nx.laplacian_matrix(graph).astype(float)
    normalized = nx.normalized_laplacian_matrix(graph).astype(float)
    if n <= max(2, config["spectral_dense_max_n"]):
        values = np.linalg.eigvalsh(adjacency.toarray())
        check()
        laplace = np.linalg.eigvalsh(laplacian.toarray())
        norm = np.maximum(0, np.linalg.eigvalsh(normalized.toarray()))
        log_even = np.logaddexp(values, -values) - math.log(2)
        entropy = None
        if norm.sum():
            positive = (norm / norm.sum())[norm > 0]
            entropy = -float(np.sum(positive * np.log(positive)))
        row = dict(adjacency_spectral_radius=float(max(abs(values))), adjacency_eigen_max=float(values[-1]),
                   adjacency_eigen_min=float(values[0]), normalized_laplacian_max=float(norm[-1]),
                   spectral_bipartivity=math.exp(float(logsumexp(log_even) - logsumexp(values))),
                   spectral_entropy=entropy)
        if n > 1:
            row.update(adjacency_spectral_gap=float(values[-1] - values[-2]),
                       algebraic_connectivity=max(0.0, float(laplace[1])) if nx.is_connected(graph) else 0.0,
                       normalized_laplacian_gap=float(norm[1]))
        return row, "numeric", None
    start = np.random.default_rng(feature_seed).standard_normal(n)

    def eigen(matrix, count, which):
        check()
        return np.sort(eigsh(matrix, k=count, which=which, v0=start, return_eigenvectors=False, tol=1e-7))

    try:
        low = eigen(adjacency, 1, "SA")[0]
        ends = eigen(adjacency, 2, "LA")
        algebraic = eigen(laplacian, 2, "SA")[1] if nx.is_connected(graph) else 0.0
        span_low = eigen(normalized, 2, "SA")[1]
        span_high = eigen(normalized, 1, "LA")[0]
    except ArpackError as exc:
        return {}, "error", f"Sparse eigensolver failed: {exc}"
    return dict(adjacency_spectral_radius=float(max(abs(low), abs(ends[1]))), adjacency_eigen_max=float(ends[1]),
                adjacency_eigen_min=float(low), adjacency_spectral_gap=float(ends[1] - ends[0]),
                algebraic_connectivity=max(0.0, float(algebraic)), normalized_laplacian_gap=max(0.0, float(span_low)),
                normalized_laplacian_max=float(span_high)), "partial", "Full-spectrum entropy and bipartivity exceed spectral_dense_max_n"


def _separator(graph, check):
    components = sorted(nx.connected_components(graph), key=lambda group: (-len(group), min(group)))
    largest = components[0]
    limit = 2 * len(graph) // 3
    if len(largest) <= limit:
        return 0, len(largest)
    root = min(largest)
    first = nx.single_source_shortest_path_length(graph, root)
    tip = max(first, key=lambda vertex: (first[vertex], -vertex))
    candidates = []
    for distances in (first, nx.single_source_shortest_path_length(graph, tip)):
        check()
        levels = Counter(distances.values())
        left = 0
        for level in sorted(levels):
            right = len(largest) - left - levels[level]
            if max(left, right) <= limit:
                candidates.append((levels[level], level, distances))
            left += levels[level]
    size, level, found = min(candidates, key=lambda row: row[:2])
    residue = graph.subgraph(vertex for vertex in graph if found.get(vertex) != level)
    return size, max(map(len, nx.connected_components(residue)), default=0)


def communities(board, config, feature_seed, check):
    graph, n = board.graph, board.n
    m = graph.number_of_edges()
    groups = nx.community.louvain_communities(graph, seed=feature_seed) if m else [{vertex} for vertex in graph]
    index = {vertex: i for i, group in enumerate(groups) for vertex in group}
    cut, degree_sum = [0] * len(groups), [0] * len(groups)
    check()
    for u, v in graph.edges:
        first, second = index[u], index[v]
        degree_sum[first] += 1
        degree_sum[second] += 1
        if first != second:
            cut[first] += 1
            cut[second] += 1
    conductance = []
    for crossing, volume in zip(cut, degree_sum):
        denominator = min(volume, 2 * m - volume)
        if denominator:
            conductance.append(crossing / denominator)
    sizes = [len(group) for group in groups]
    separator, largest = _separator(graph, check)
    return dict(community_count=len(groups), community_modularity=nx.community.modularity(graph, groups) if m else None,
                community_largest_fraction=max(sizes) / n, intercommunity_edge_fraction=sum(cut) / (2 * m) if m else None,
                community_seed=feature_seed, separator_size_estimate=separator, separator_largest_component=largest,
                **stats(sizes, "community_size"), **stats(conductance, "conductance")), "estimated", None
