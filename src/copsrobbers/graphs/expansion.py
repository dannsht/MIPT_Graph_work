"""Inclusive BFS balls and reach radii from reproducible roots."""

import random
from collections import Counter
from math import ceil

from copsrobbers.graphs.feature_registry import stats


def neighborhood_expansion(board, config, feature_seed, check):
    n = board.n
    count = min(n, config["sample_size"] or n)
    roots = (board.vertices if count == n else sorted(random.Random(feature_seed).sample(board.vertices, count)))
    radii, thresholds = sorted(config["radii"]), sorted(config["cover_percent"])
    layers = {radius: [] for radius in radii}
    balls = {radius: [] for radius in radii}
    ratios = {radius: [] for radius in radii}
    covers = {percent: [] for percent in thresholds}
    targets = {percent: ceil(n * percent / 100) for percent in thresholds}
    search_radius = max(radii, default=0)
    for root in roots:
        check()
        if thresholds:
            distances = board.distances(root)
        else:
            import networkx as nx

            distances = nx.single_source_shortest_path_length(board.graph, root, cutoff=search_radius)
        shell = Counter(distances.values())
        ball, next_target = 0, 0
        for radius in range(max(search_radius, max(shell)) + 1):
            previous = ball
            ball += shell[radius]
            if radius in balls:
                balls[radius].append(ball)
                layers[radius].append(shell[radius])
                ratios[radius].append(ball / previous)
            while next_target < len(thresholds) and ball >= targets[thresholds[next_target]]:
                covers[thresholds[next_target]].append(radius)
                next_target += 1
    expansion, reach = [], []
    for radius in radii:
        ratio = stats(ratios[radius], "ratio")
        sizes = stats(balls[radius], "ball_size")
        mean, std = sizes["ball_size_mean"], sizes["ball_size_std"]
        expansion.append(dict(radius=radius, sample_size=count, sample_seed=feature_seed, **sizes,
                              **stats(layers[radius], "bfs_layer"), normalized_ball_mean=mean / n,
                              normalized_ball_std=std / n, growth_mean=ratio["ratio_mean"] - 1,
                              growth_std=ratio["ratio_std"], ball_ratio_mean=ratio["ratio_mean"],
                              ball_ratio_std=ratio["ratio_std"], ball_cv=std / mean))
    for percent in thresholds:
        reach.append(dict(cover_percent=percent, sample_size=count, sample_seed=feature_seed,
                          reach_count=len(covers[percent]), **stats(covers[percent], "cover_radius")))
    return expansion, reach, count == n
