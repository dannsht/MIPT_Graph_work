from dataclasses import dataclass

from copsrobbers.game.dynamics import safe_component

ROBBER_POLICIES = {"random_legal", "safe_random", "max_min_distance", "max_escape_options", "optimal_adversary"}
EXTENDED_ROBBER_POLICIES = {"safe_neighbor", "neighborhood_safety", "escape_space", "fixed_policy_adversary"}
ROBBER_POLICIES |= EXTENDED_ROBBER_POLICIES


@dataclass(frozen=True)
class RobberPolicy:
    name: str
    solution: object = None

    @property
    def deterministic(self):
        return self.name not in {"random_legal", "safe_random"}

    def choose_move(self, graph, cops, robber, mode, rng):
        board = graph
        legal = board.closed[robber]
        if self.name == "random_legal":
            return rng.choice(legal)
        if self.name in {"optimal_adversary", "fixed_policy_adversary"}:
            if self.solution is None:
                raise ValueError("Exact ranks are unavailable for the optimal adversary")
            return self.solution.choose_robber(cops, robber)
        coverage = board.coverage(cops)
        safe = tuple(v for v in legal if v not in coverage)
        if self.name == "safe_random":
            return rng.choice(safe or legal)
        available = safe or tuple(v for v in legal if v not in cops) or legal
        if self.name == "safe_neighbor":
            return min(available)
        distances = [board.distances(cop) for cop in set(cops)]
        if self.name == "max_min_distance":
            return min(available, key=lambda v: (-min(d[v] for d in distances), v))
        if self.name == "max_escape_options":
            return min(available, key=lambda v: (-sum(w not in coverage for w in board.closed[v]),
                                                  -min(d[v] for d in distances), v))
        if self.name == "neighborhood_safety":
            def score(vertex):
                first = [v for v in board.closed[vertex] if v not in coverage]
                second = {w for v in first for w in board.closed[v] if w not in coverage}
                return -len(second), -len(first), -min(d[vertex] for d in distances), vertex

            return min(available, key=score)
        if self.name == "escape_space":
            component_sizes = {}
            for vertex in available:
                if vertex not in component_sizes:
                    component = safe_component(board, vertex, coverage)
                    if component:
                        component_sizes.update(dict.fromkeys(component, len(component)))
            return min(available, key=lambda v: (-component_sizes.get(v, 0), -min(d[v] for d in distances), v))
        raise ValueError(f"Unknown robber policy: {self.name}")
