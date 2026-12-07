"""Neighbourhood overlap by pair type and greedy control of a graph."""

import random
from bisect import bisect_right
from collections import Counter
from itertools import combinations
from math import ceil, comb

from copsrobbers.graphs.feature_registry import COVERAGE, stats
from copsrobbers.identity import seed
from copsrobbers.solvers.domination import greedy_set


def _distance_two(adjacency, vertex):
    direct = adjacency[vertex]
    farther = set().union(*(adjacency[neighbor] for neighbor in direct))
    return farther - direct - {vertex}


def _census(board, adjacent, pair_type, check):
    for vertex in board.vertices:
        check()
        targets = adjacent[vertex]
        if pair_type == "distance2":
            targets = _distance_two(adjacent, vertex)
        for target in sorted(targets):
            if vertex < target:
                yield vertex, target


def _random_pairs(n, count, rng):
    starts = [vertex * (2 * n - vertex - 1) // 2 for vertex in range(n)]
    for index in sorted(rng.sample(range(comb(n, 2)), count)):
        vertex = bisect_right(starts, index) - 1
        yield vertex, vertex + 1 + index - starts[vertex]


def _edge_sample(board, count, rng, check):
    ranks = iter(sorted(rng.sample(range(board.graph.number_of_edges()), count)))
    target_rank = next(ranks, None)
    for rank, (u, v) in enumerate(_census(board, board.open, "adjacent", check)):
        if rank == target_rank:
            yield u, v
            target_rank = next(ranks, None)
            if target_rank is None:
                return


def _two_hop_sample(board, adjacency, count, rng, check):
    roots = rng.sample(board.vertices, min(board.n, count, 256))
    fraction = ceil(count / len(roots))
    selected = set()
    for root in roots:
        check()
        targets = sorted(_distance_two(adjacency, root))
        for target in rng.sample(targets, min(len(targets), fraction)):
            selected.add((min(root, target), max(root, target)))
    return sorted(rng.sample(sorted(selected), min(count, len(selected))))


def _pair_statistics(pairs, adjacency, closed, n, check):
    values = {name: [] for name in COVERAGE}
    for index, (u, v) in enumerate(pairs):
        if index % 256 == 0:
            check()
        overlap = len(closed[u] & closed[v])
        total = len(closed[u]) + len(closed[v])
        union = total - overlap
        for samples, value in zip(values.values(), (len(adjacency[u] & adjacency[v]), overlap, overlap / union,
                                                   union, overlap / total, union / n)):
            samples.append(value)
    features = {key: value for name, samples in values.items() for key, value in stats(samples, name).items()}
    return features, len(values["closed_union"]), max(values["closed_union"], default=0)


def zone_coverage(board, config, feature_seed, check):
    n, m = board.n, board.graph.number_of_edges()
    adjacency = tuple(map(set, board.open))
    closed = tuple(map(set, board.closed))
    exhaustive = n <= config["pair_exact_max_n"]
    limit = config["pair_samples"]
    pair_rows, best_two = [], 0
    for pair_type, total in (("adjacent", m), ("distance2", None), ("random", comb(n, 2))):
        pair_seed = seed(feature_seed, "coverage_pairs", pair_type)
        rng = random.Random(pair_seed)
        method = "census"
        if pair_type == "random":
            if exhaustive or total <= limit:
                pairs = combinations(board.vertices, 2)
            else:
                method = "uniform_pair_sample"
                pairs = _random_pairs(n, limit, rng)
        elif pair_type == "adjacent" and not exhaustive and m > limit:
            method = "uniform_edge_sample"
            pairs = _edge_sample(board, limit, rng, check)
        elif pair_type == "distance2" and not exhaustive:
            method = "sampled_roots_and_distance_two_targets"
            pairs = _two_hop_sample(board, adjacency, limit, rng, check)
        else:
            pairs = _census(board, adjacency, pair_type, check)
        features, used, maximum = _pair_statistics(pairs, adjacency, closed, n, check)
        best_two = max(best_two, maximum)
        if method == "census":
            total = used
        pair_rows.append(dict(pair_type=pair_type, pairs_used=used, pairs_total=total,
                              pair_sampling_method=method, sample_seed=pair_seed, **features))

    placement = greedy_set(board) if config["k"] or not exhaustive else ()
    if placement:
        best_two = max(best_two, len(set().union(*(closed[v] for v in placement[:2]))))
    if n == 1:
        best_two = 1
    exact_best = n == 1 or best_two == n or pair_rows[-1]["pair_sampling_method"] == "census"
    dominated = 0
    for vertex, neighbors in enumerate(adjacency):
        if vertex % 64 == 0:
            check()
        own = closed[vertex]
        dominated += any(len(own) <= len(closed[other]) and own <= closed[other] for other in neighbors)

    def twin_count(neighborhoods):
        return sum(count for count in Counter(neighborhoods).values() if count > 1)

    vertex_row = dict(dominated_fraction=dominated / n, open_twin_count=twin_count(board.open),
                      closed_twin_count=twin_count(board.closed), best_two_coverage_vertices=best_two,
                      best_two_coverage_fraction=best_two / n, best_two_status="exact" if exact_best else "bounded")
    coverage = set()
    placements = 0
    k_rows = []
    for k in sorted(config["k"]):
        marginal = 0
        while placements < min(k, len(placement)):
            before = len(coverage)
            coverage.update(closed[placement[placements]])
            placements += 1
            if placements == k:
                marginal = len(coverage) - before
        k_rows.append(dict(k=k, covered_vertices=len(coverage), covered_fraction=len(coverage) / n,
                           marginal_vertices=marginal, marginal_fraction=marginal / n))
    return pair_rows, k_rows, vertex_row
