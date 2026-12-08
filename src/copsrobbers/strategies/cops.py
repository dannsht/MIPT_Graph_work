"""Cop movement policies. The coordinate variants have distinct public IDs."""

from dataclasses import dataclass

from copsrobbers.game.state import Mode
from copsrobbers.strategies.advanced import bounded_move, limited_minimax, matching_score, separator_score

DETERMINISTIC = {"greedy_distance", "greedy_coverage", "safe_space", "guard_chase", "optimal"}
DETERMINISTIC |= {f"{name}_coordinate" for name in DETERMINISTIC - {"optimal"}}
EXTENDED_COP_POLICIES = {"greedy_domination", "separator", "matching_based_pursuit", "limited_minimax"}
DETERMINISTIC |= EXTENDED_COP_POLICIES
COP_POLICIES = DETERMINISTIC | {"random_legal", "random_capture_first"}
POLICY_VERSION = "2"
JOINT_MOVE_LIMIT_ERROR = "Joint move limit exceeded for "


@dataclass(frozen=True)
class CopPolicy:
    name: str
    joint_move_limit: int = 100_000
    guard_vertex: int | None = None
    solution: object = None
    minimax_depth: int = 3
    minimax_nodes: int = 2000
    matching_targets: int = 8

    @property
    def deterministic(self):
        return self.name in DETERMINISTIC

    def choose_move(self, graph, cops, robber, mode, rng):
        board = graph
        # A single cop uses the same move ordering and budget in both modes.
        if mode == Mode.LAZY and len(cops) == 1:
            mode = Mode.ORDINARY
        if self.name != "random_legal":
            # The lexicographically smallest single-coordinate capture
            # is sufficient in either mode and keeps the other cops in place.
            captures = (cops[:i] + (robber,) + cops[i + 1:] for i, cop in enumerate(cops)
                        if robber in board.closed[cop])
            capture = min(captures, default=None)
            if capture is not None:
                return capture
        if self.name in {"random_legal", "random_capture_first"}:
            if mode == Mode.ORDINARY:
                return tuple(rng.choice(board.closed[cop]) for cop in cops)
            index = rng.randrange(board.move_count(cops, mode))
            return next(move for i, move in enumerate(board.cop_moves(cops, mode)) if i == index)
        if self.name == "optimal":
            if self.solution is None:
                raise ValueError("Exact ranks are unavailable for optimal cops")
            return self.solution.choose_cops(cops, robber)
        score = self._score(board, cops, robber)
        if self.name == "limited_minimax":
            return limited_minimax(board, cops, robber, mode, self.joint_move_limit, self.minimax_depth,
                                   self.minimax_nodes, score)
        if self.name in EXTENDED_COP_POLICIES:
            return bounded_move(board, cops, mode, self.joint_move_limit, score)
        if self.name.endswith("_coordinate") and mode == Mode.ORDINARY:
            move = cops
            for i, cop in enumerate(cops):
                candidates = (move[:i] + (v,) + move[i + 1:] for v in board.closed[cop])
                move = min(candidates, key=score)
            return move
        move_count = board.move_count(cops, mode)
        if move_count > self.joint_move_limit:
            raise ValueError(f"{JOINT_MOVE_LIMIT_ERROR}{self.name} ({move_count} > {self.joint_move_limit})")
        return min(board.cop_moves(cops, mode), key=score)

    def _score(self, board, cops, robber):
        name = self.name.removesuffix("_coordinate")
        distance = board.distances(robber)

        def distance_score(positions):
            distances = tuple(distance[v] for v in positions)
            return min(distances), sum(distances)

        if name in {"greedy_distance", "limited_minimax"} or (name == "guard_chase" and len(cops) == 1):
            return lambda move: (*distance_score(move), move)
        if name in {"greedy_coverage", "greedy_domination"}:
            return lambda move: (-len(board.coverage(move)), *distance_score(move), move)
        if name == "separator":
            return separator_score(board, cops, robber, distance_score)
        if name == "matching_based_pursuit":
            return matching_score(board, robber, self.matching_targets, distance_score)
        if name == "safe_space":
            def score(move):
                coverage = board.coverage(move)
                return (sum(v not in coverage for v in board.closed[robber]),
                        *distance_score(move), -len(coverage), move)

            return score
        if name == "guard_chase":
            anchor = self.guard_vertex
            if anchor is None:
                anchor = min(board.vertices, key=lambda v: (-len(board.open[v]), v))
            guard_distance = board.distances(anchor)
            return lambda move: (guard_distance[move[0]], *distance_score(move[1:]), move)
        raise ValueError(f"Unknown cop policy: {self.name}")
