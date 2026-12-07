"""Shared definitions of legal moves and sparse graph access."""

from collections import Counter
from functools import cached_property, lru_cache
from itertools import product
from math import prod

import networkx as nx

from copsrobbers.game.state import Mode, Phase, State
from copsrobbers.graphs.storage import normalize


class Board:
    def __init__(self, graph, distance_cache=16, *, require_connected=True):
        self.graph = normalize(graph, require_connected=require_connected)
        self.n = len(self.graph)
        self.vertices = range(self.n)
        self.open = tuple(tuple(sorted(self.graph[v])) for v in self.vertices)
        self.closed = tuple(tuple(sorted((*self.open[v], v))) for v in self.vertices)
        self.distances = lru_cache(maxsize=distance_cache)(self._distances)

    def _distances(self, vertex):
        return nx.single_source_shortest_path_length(self.graph, vertex)

    def coverage(self, cops):
        return set().union(*(self.closed[cop] for cop in cops))

    @cached_property
    def separator_vertices(self):
        distances = self.distances(0)
        sizes = Counter(distances.values())
        left, candidates = 0, []
        for level, count in sorted(sizes.items()):
            right = self.n - left - count
            if max(left, right) <= 2 * self.n // 3:
                candidates.append((count, max(left, right), level))
            left += count
        _, _, best = min(candidates)
        return tuple(sorted((vertex for vertex, level in distances.items() if level == best),
                            key=lambda vertex: (-len(self.open[vertex]), vertex)))

    def cop_moves(self, cops, mode):
        if mode == Mode.ORDINARY:
            yield from product(*(self.closed[cop] for cop in cops))
            return
        if mode != Mode.LAZY:
            raise ValueError(f"Unknown mode: {mode}")
        yield cops
        for i, cop in enumerate(cops):
            for dest in self.open[cop]:
                yield (*cops[:i], dest, *cops[i + 1:])

    def move_count(self, cops, mode):
        if mode == Mode.LAZY:
            return 1 + sum(len(self.open[cop]) for cop in cops)
        return prod(len(self.closed[cop]) for cop in cops)

    def successors(self, state, mode):
        if state.captured:
            return
        if state.phase == Phase.COP:
            for cops in self.cop_moves(state.cops, mode):
                yield State(cops, state.robber, Phase.ROBBER)
        else:
            for robber in self.closed[state.robber]:
                yield State(state.cops, robber, Phase.COP)

    def validate(self, state):
        if (not state.cops or state.robber not in self.vertices
                or any(cop not in self.vertices for cop in state.cops)
                or not isinstance(state.phase, Phase)):
            raise ValueError(f"Invalid state: {state}")

    def legal_cops(self, cops, move, mode):
        return (mode in (Mode.ORDINARY, Mode.LAZY) and len(cops) == len(move)
                and all(new in self.closed[old] for old, new in zip(cops, move))
                and (mode == Mode.ORDINARY or sum(a != b for a, b in zip(cops, move)) <= 1))

    def advance(self, state, action, mode):
        if state.captured:
            raise ValueError("A captured state has no outgoing moves")
        if state.phase == Phase.COP:
            cops = tuple(action)
            if not self.legal_cops(state.cops, cops, mode):
                raise ValueError(f"Illegal {mode} cop move: {state.cops} -> {cops}")
            return State(cops, state.robber, Phase.ROBBER)
        if action not in self.closed[state.robber]:
            raise ValueError(f"Illegal robber move: {state.robber} -> {action}")
        return State(state.cops, action, Phase.COP)
