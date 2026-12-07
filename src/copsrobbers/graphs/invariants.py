"""Exact small-graph invariants and separately recorded constructive bounds."""

from collections import Counter
from itertools import combinations
from time import perf_counter

import networkx as nx

from copsrobbers.experiments.budget import Limit
from copsrobbers.identity import json_text
from copsrobbers.solvers.domination import bounds as domination_bounds
from copsrobbers.solvers.domination import exact_set


def _record(name, method, lower=None, upper=None, *, status=None, estimate=None, value_json=None, message=None):
    proved = lower is not None and lower == upper
    status = status or ("exact" if proved else "bounded")
    result = dict(feature_name=name, exact_value=lower if status == "exact" and proved else None,
                  estimate=estimate if status != "exact" else None, value_json=value_json)
    runtime = dict(operation=name, method=method, status=status, lower_bound=lower, upper_bound=upper,
                   error_message=message)
    return result, runtime


def _maximal_clique(graph):
    candidates = set(graph)
    chosen = []
    while candidates:
        first = max(candidates, key=lambda vertex: (graph.degree[vertex], -vertex))
        chosen.append(first)
        candidates.intersection_update(graph[first])
    return chosen


def _independent_set(graph):
    excluded = set()
    chosen = []
    for vertex, _ in sorted(graph.degree, key=lambda item: (item[1], item[0])):
        if vertex not in excluded:
            chosen.append(vertex)
            excluded.update(graph[vertex])
    return chosen


def _clique_partition_upper(graph):
    remaining = set(graph)
    count = 0
    for vertex in graph:
        if vertex not in remaining:
            continue
        remaining.remove(vertex)
        count += 1
        candidates = set(graph[vertex]) & remaining
        while candidates:
            first = min(candidates)
            remaining.remove(first)
            candidates.intersection_update(graph[first])
    return count


def _largest_clique(graph, lower, check):
    for clique in nx.find_cliques(graph):
        check()
        lower = max(lower, len(clique))
    return lower


def _colour_feasible(graph, limit, check):
    colours = {}
    degree = dict(graph.degree)

    def extend(used):
        check()
        if len(colours) == len(graph):
            return True
        blocked = {vertex: {colours[neighbor] for neighbor in graph[vertex] if neighbor in colours}
                   for vertex in graph if vertex not in colours}
        vertex = max(blocked, key=lambda node: (len(blocked[node]), degree[node], -node))
        for colour in range(min(used + 1, limit)):
            if colour not in blocked[vertex]:
                colours[vertex] = colour
                if extend(max(used, colour + 1)):
                    return True
                del colours[vertex]
        return False

    return extend(0)


def _colour_number(graph, lower, upper, check):
    while lower < upper:
        if _colour_feasible(graph, lower, check):
            return lower
        lower += 1
    return upper


def _try_exact(compute, lower, upper, enabled, check):
    if lower == upper:
        return lower, upper, "coincident bounds", None
    if enabled:
        try:
            check()
            answer = compute()
            return answer, answer, "exact search", None
        except Limit as exc:
            if exc.status != "timeout":
                raise
            return lower, upper, "constructive bounds", str(exc)
    return lower, upper, "constructive bounds", "Graph exceeds exact_max_n"


def _clique(board, config, check):
    graph = board.graph
    witness = len(_maximal_clique(graph))
    upper = 1 + max(nx.core_number(graph).values())
    lower, upper, method, message = _try_exact(lambda: _largest_clique(graph, witness, check), witness, upper,
                                               board.n <= config["exact_max_n"], check)
    return [_record("maximal_clique_size", "degree-first maximal clique", status="heuristic", estimate=witness),
            _record("clique_number", f"{method}: maximal clique enumeration or core upper bound", lower, upper,
                    estimate=lower, message=message)]


def _independence(board, config, check):
    graph, n = board.graph, board.n
    witness = len(_independent_set(graph))
    upper = n - len(nx.maximal_matching(graph))
    lower, upper, method, message = _try_exact(lambda: _largest_clique(nx.complement(graph), witness, check),
                                               witness, upper, n <= config["exact_max_n"], check)
    return [_record("independence_number", f"{method}: complement cliques or independent set and matching",
                    lower, upper, estimate=lower, message=message),
            _record("vertex_cover_number", f"{method}: graph order minus independence number", n - upper, n - lower,
                    estimate=n - lower, message=message)]


def _domination(board, config, check):
    lower, chosen = domination_bounds(board)
    witness = len(chosen)
    lower, upper, method, message = _try_exact(lambda: len(exact_set(board, lower, chosen, check)), lower, witness,
                                               board.n <= config["exact_max_n"], check)
    return [_record("domination_greedy_size", "greedy maximum marginal coverage", status="heuristic", estimate=witness),
            _record("domination_number", f"{method}: bitset enumeration or greedy cover and ball size bound",
                    lower, upper, estimate=upper, message=message)]


def _treewidth(board, config, check):
    graph, n = board.graph, board.n
    lower = max(nx.core_number(graph).values())
    upper = max(map(len, nx.connected_components(graph))) - 1
    method = "degeneracy and largest component bound"
    if lower < upper and n <= config["treewidth_max_n"]:
        check()
        if n <= config["exact_max_n"] and nx.is_chordal(graph):
            lower = upper = max(map(len, nx.chordal_graph_cliques(graph))) - 1
            method = "largest chordal clique"
        else:
            upper = nx.approximation.treewidth_min_fill_in(graph)[0]
            method = "degeneracy and minimum-fill tree decomposition"
    return [_record("treewidth", method, lower, upper, estimate=upper)]


def _colouring(board, config, check):
    graph, n = board.graph, board.n
    enabled = n <= config["exact_max_n"]
    lower = len(_maximal_clique(graph))
    upper = max(nx.coloring.greedy_color(graph, strategy="largest_first").values()) + 1
    lo, hi, method, message = _try_exact(lambda: _colour_number(graph, lower, upper, check), lower, upper, enabled, check)
    proper = _record("chromatic_number", f"{method}: DSATUR or clique and greedy colouring", lo, hi,
                     estimate=hi, message=message)
    lower, upper = len(_independent_set(graph)), _clique_partition_upper(graph)
    lo, hi, method, message = _try_exact(lambda: _colour_number(nx.complement(graph), lower, upper, check),
                                         lower, upper, enabled, check)
    cover = _record("clique_cover_number", f"{method}: complement colouring or constructive clique partition", lo, hi,
                    estimate=hi, message=message)
    return [proper, cover]


def _cycles(board, config, check):
    lengths = (4, 5, 6)
    induced = config["induced_lengths"]
    counts = {f"cycles_{size}": 0 for size in lengths} | {f"induced_cycles_{size}": 0 for size in induced}
    method = "unique undirected simple cycles with induced edge count"
    if board.n > config["cycle_max_n"]:
        return [_record(name, method, status="skipped_budget", message="Graph exceeds cycle_max_n") for name in counts]
    try:
        for cycle in nx.simple_cycles(board.graph, length_bound=max((*lengths, *induced))):
            check()
            size = len(cycle)
            if size in lengths:
                counts[f"cycles_{size}"] += 1
            if size in induced and sum(board.graph.has_edge(u, v) for u, v in combinations(cycle, 2)) == size:
                counts[f"induced_cycles_{size}"] += 1
    except Limit as exc:
        if exc.status != "timeout":
            raise
        return [_record(name, method, lower=count, status="bounded", message=str(exc)) for name, count in counts.items()]
    return [_record(name, method, count, count) for name, count in counts.items()]


def _graphlets(board, config, check):
    method, name = "induced four-vertex enumeration by degree sequence", "graphlets_4"
    if board.n > config["graphlet_max_n"]:
        return [_record(name, method, status="skipped_budget", message="Graph exceeds graphlet_max_n")]
    counts = Counter()
    for index, vertices in enumerate(combinations(board.vertices, 4)):
        if index % 256 == 0:
            check()
        degrees = [0, 0, 0, 0]
        for i, j in combinations(range(4), 2):
            if board.graph.has_edge(vertices[i], vertices[j]):
                degrees[i] += 1
                degrees[j] += 1
        counts["".join(map(str, sorted(degrees)))] += 1
    return [_record(name, method, status="exact", value_json=json_text(dict(counts)))]


OPERATIONS = {"clique": _clique, "independence": _independence, "domination": _domination, "treewidth": _treewidth,
              "colouring": _colouring, "cycle_counts": _cycles, "graphlets": _graphlets}


def describe(board, config, operation, check):
    started = perf_counter()
    deadline = started + 0.8 * config["timeout_s"]

    def cooperative_limit():
        check()
        if perf_counter() >= deadline:
            raise Limit("timeout", "Exact search exceeded its cooperative deadline")

    pairs = OPERATIONS[operation](board, config, cooperative_limit)
    elapsed = perf_counter() - started
    return [feature for feature, _ in pairs], [dict(runtime, wall_s=elapsed) for _, runtime in pairs]
