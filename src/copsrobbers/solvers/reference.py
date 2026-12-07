"""Two-phase retrograde analysis with ordered cops and explicit ply ranks."""

from array import array
from collections import deque
from dataclasses import dataclass
from itertools import product
from math import inf

from copsrobbers.game.state import Mode, Phase, State, cop_turns

SOLVER_ID = "reference"
SOLVER_VERSION = "2"


def state_count(n, k):
    return 2 * n ** (k + 1)


def pack(cops, n):
    position = 0
    for cop in cops:
        position = position * n + cop
    return position


def unpack(position, n, k):
    cops = [0] * k
    for i in range(k - 1, -1, -1):
        position, cops[i] = divmod(position, n)
    return tuple(cops)


def _lazy_predecessors(board, cops, robber, base, strides):
    captures = cops.count(robber)
    if captures > 1:
        return
    if not captures:
        yield base
    for cop, stride in zip(cops, strides):
        if captures and cop != robber:
            continue
        for previous in board.open[cop]:
            if previous != robber:
                yield base + (previous - cop) * stride


@dataclass
class Solution:
    board: object
    mode: Mode
    k: int
    ranks: array
    optimal_start: tuple[int, ...] | None
    optimal_plies: int | None
    states_processed: int
    edges_processed: int

    @property
    def is_k_copwin(self):
        return self.optimal_start is not None

    @property
    def capture_time_cop_turns(self):
        return cop_turns(self.optimal_plies) if self.optimal_plies is not None else None

    def rank(self, state):
        n = self.board.n
        index = 2 * (pack(state.cops, n) * n + state.robber) + state.phase
        value = self.ranks[index]
        return value if value >= 0 else inf

    def worst_plies(self, cops):
        return max(self.rank(State(cops, robber)) for robber in self.board.vertices)

    def choose_cops(self, cops, robber):
        state = State(cops, robber)
        successor = min(self.board.successors(state, self.mode),
                        key=lambda candidate: (self.rank(candidate), candidate.cops))
        return successor.cops

    def choose_robber(self, cops, robber):
        state = State(cops, robber, Phase.ROBBER)
        successor = min(self.board.successors(state, self.mode),
                        key=lambda candidate: (-self.rank(candidate), candidate.robber))
        return successor.robber


def solve(board, k, mode, check=lambda: None):
    if k < 1:
        raise ValueError("k must be positive")
    mode = Mode(mode)
    n = board.n
    positions = n ** (k + 1)
    check()
    ranks = array("q", [-1]) * (positions * 2)
    remaining = array("I", map(len, board.closed)) * (positions // n)
    queue = deque()
    strides = tuple(2 * n ** power for power in range(k, 0, -1))
    joint_moves = mode == Mode.ORDINARY and k > 1

    # Each tuple is represented by its base-n index. All rank-zero
    # states are seeded before any rank-one state can be queued.
    for ordinal, cops in enumerate(product(board.vertices, repeat=k)):
        if ordinal % 256 == 0:
            check()
        offset = ordinal * n
        for robber in sorted(set(cops)):
            index = 2 * (offset + robber)
            ranks[index] = ranks[index + 1] = 0
            queue.extend((index, index + 1))

    processed = edges = 0
    while queue:
        index = queue.popleft()
        processed += 1
        if processed % 256 == 0:
            check()
        position, phase = divmod(index, 2)
        ordinal, robber = divmod(position, n)
        next_rank = ranks[index] + 1
        if phase == Phase.COP:
            for prior_robber in board.closed[robber]:
                prior = ordinal * n + prior_robber
                predecessor = 2 * prior + Phase.ROBBER
                if ranks[predecessor] >= 0:
                    continue
                edges += 1
                remaining[prior] -= 1
                if remaining[prior] == 0:
                    ranks[predecessor] = next_rank
                    queue.append(predecessor)
        else:
            cops = unpack(ordinal, n, k)
            if joint_moves:
                # Exclude captured predecessor positions before taking the product.
                choices = [tuple(vertex * stride for vertex in board.closed[cop] if vertex != robber)
                           for cop, stride in zip(cops, strides)]
                cop_indices = map(sum, product(*choices))
            else:
                cop_indices = _lazy_predecessors(board, cops, robber, 2 * ordinal * n, strides)
            robber_offset = 2 * robber
            for attempt, cop_index in enumerate(cop_indices):
                if attempt and attempt % 4096 == 0:
                    check()
                predecessor = cop_index + robber_offset
                edges += 1
                if ranks[predecessor] < 0:
                    ranks[predecessor] = next_rank
                    queue.append(predecessor)

    best = None
    start = None
    for ordinal, cops in enumerate(product(board.vertices, repeat=k)):
        if ordinal % 256 == 0:
            check()
        offset = ordinal * n * 2
        values = ranks[offset:offset + 2 * n:2]
        if min(values) >= 0:
            worst = max(values)
            if best is None or worst < best:
                start, best = cops, worst
    return Solution(board, mode, k, ranks, start, best, processed, edges)
