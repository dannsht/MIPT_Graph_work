"""Sparse structural features, with separate columns for estimates."""

import math
import random
from statistics import fmean

import networkx as nx
import numpy as np

from copsrobbers.solvers.domination import greedy_set

FEATURE_VERSION = "1"
STRUCTURAL = (
    "n_vertices", "n_edges", "density", "degree_min", "degree_max", "degree_mean",
    "degree_std", "degree_q25", "degree_q50", "degree_q75", "degree_gini", "degree_cv",
    "clustering_mean", "transitivity", "triangle_count", "assortativity", "diameter",
    "radius", "mean_shortest_path", "degeneracy", "core_mean", "articulation_count",
    "bridge_count", "component_count", "domination_greedy_ub", "diameter_estimate",
    "mean_shortest_path_estimate", "distance_sample_size",
)


def extract(board, profile, feature_seed, check=lambda: None):
    graph, n = board.graph, board.n
    degrees = np.array(sorted(dict(graph.degree).values()), dtype=float)
    mean = float(degrees.mean())
    std = float(degrees.std())
    quantiles = np.quantile(degrees, (0.25, 0.5, 0.75))
    core = nx.core_number(graph)
    clustering = []
    # Intersect local adjacency sets. Each triangle contributes two
    # ordered neighbor pairs at each of its three vertices.
    neighbors = tuple(set(row) for row in board.open)
    triangle_pairs = wedges = 0
    for vertex, row in enumerate(neighbors):
        if vertex % 64 == 0:
            check()
        degree = len(row)
        pairs = sum(len(row & neighbors[other]) for other in row)
        possible = degree * (degree - 1)
        clustering.append(pairs / possible if possible else 0)
        triangle_pairs += pairs
        wedges += possible
    m = graph.number_of_edges()
    edge_degree_mean = float(np.sum(degrees ** 2) / (2 * m)) if m else 0.0
    edge_degree_var = float(np.sum(degrees ** 3) / (2 * m) - edge_degree_mean ** 2) if m else 0.0
    cross = fmean(graph.degree[u] * graph.degree[v] for u, v in graph.edges) if m else 0.0
    assortativity = (cross - edge_degree_mean ** 2) / edge_degree_var if edge_degree_var > 1e-12 else None
    features = dict(
        n_vertices=n, n_edges=m, density=nx.density(graph), degree_min=int(degrees[0]),
        degree_max=int(degrees[-1]), degree_mean=mean, degree_std=std,
        degree_q25=float(quantiles[0]), degree_q50=float(quantiles[1]), degree_q75=float(quantiles[2]),
        degree_gini=float(np.dot((2 * np.arange(1, n + 1) - n - 1), degrees) / (n * n * mean)) if mean else 0,
        degree_cv=std / mean if mean else 0, clustering_mean=fmean(clustering),
        transitivity=triangle_pairs / wedges if wedges else 0,
        triangle_count=triangle_pairs // 6 if profile["triangles"] else None,
        assortativity=assortativity, degeneracy=max(core.values()), core_mean=fmean(core.values()),
        articulation_count=sum(1 for _ in nx.articulation_points(graph)),
        bridge_count=sum(1 for _ in nx.bridges(graph)), component_count=nx.number_connected_components(graph),
        domination_greedy_ub=len(greedy_set(board)), feature_seed=feature_seed,
    )
    check()
    if features["component_count"] != 1:
        return features
    if n <= profile["exact_distances_max_n"]:
        diameter, radius, average = _distance_stats(board, board.vertices, check)
        features.update(diameter=diameter, radius=radius, mean_shortest_path=average)
    elif profile["distance_samples"]:
        vertices = random.Random(feature_seed).sample(board.vertices, min(n, profile["distance_samples"]))
        diameter, _, average = _distance_stats(board, vertices, check)
        features.update(diameter_estimate=diameter, mean_shortest_path_estimate=average,
                        distance_sample_size=len(vertices))
    return features


def _distance_stats(board, vertices, check):
    largest, smallest, total = 0, math.inf, 0
    for vertex in vertices:
        check()
        distances = board.distances(vertex).values()
        eccentricity = max(distances)
        largest, smallest = max(largest, eccentricity), min(smallest, eccentricity)
        total += sum(distances)
    return largest, smallest, total / (len(vertices) * max(1, board.n - 1))
