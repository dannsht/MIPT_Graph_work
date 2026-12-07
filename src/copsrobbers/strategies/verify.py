"""Exact verification of a fixed deterministic positional policy."""

from collections import defaultdict, deque
from dataclasses import dataclass
from math import inf

from copsrobbers.game.state import Phase, State


class VerificationStateLimit(Exception):
    """The reachable state graph exceeds the verification budget."""


@dataclass
class Verification:
    start: tuple[int, ...] | None
    worst_plies: int | None
    placements_checked: int
    robber_starts_checked: int
    states_processed: int

    @property
    def guaranteed_win(self):
        return self.start is not None


@dataclass
class FixedPolicyResponse:
    board: object
    ranks: dict
    states_processed: int

    def choose_robber(self, cops, robber):
        return max(self.board.closed[robber], key=lambda target: (self.ranks.get(State(cops, target), inf), -target))


def fixed_policy_response(board, mode, policy, placements, max_states, check=lambda: None):
    if not policy.deterministic:
        raise ValueError("Verification requires a deterministic positional cop policy")
    roots = [State(cops, robber) for cops in placements for robber in board.vertices]
    visited = set(roots)
    reverse = defaultdict(list)
    remaining = {}
    terminal = []
    pending = deque(roots)
    iterations = 0
    while pending:
        if len(visited) > max_states:
            raise VerificationStateLimit("Formal verification state budget exceeded")
        state = pending.popleft()
        iterations += 1
        if iterations % 128 == 0:
            check()
        if state.captured:
            terminal.append(state)
            continue
        if state.phase == Phase.COP:
            move = policy.choose_move(board, state.cops, state.robber, mode, None)
            successors = (board.advance(state, move, mode),)
        else:
            successors = tuple(board.successors(state, mode))
        remaining[state] = len(successors)
        for successor in successors:
            reverse[successor].append(state)
            if successor not in visited:
                visited.add(successor)
                pending.append(successor)

    ranks = dict.fromkeys(terminal, 0)
    pending.extend(terminal)
    while pending:
        state = pending.popleft()
        iterations += 1
        if iterations % 128 == 0:
            check()
        for predecessor in reverse[state]:
            remaining[predecessor] -= 1
            if remaining[predecessor] == 0:
                ranks[predecessor] = ranks[state] + 1
                pending.append(predecessor)

    return FixedPolicyResponse(board, ranks, len(visited))


def verify(board, mode, policy, placements, max_states, check=lambda: None):
    response = fixed_policy_response(board, mode, policy, placements, max_states, check)
    best = (inf, ())
    for cops in placements:
        worst = max(response.ranks.get(State(cops, robber), inf) for robber in board.vertices)
        if worst < inf:
            best = min(best, (worst, cops))
    worst, cops = best
    return Verification(cops or None, worst if cops else None, len(placements), len(placements) * board.n,
                        response.states_processed)
