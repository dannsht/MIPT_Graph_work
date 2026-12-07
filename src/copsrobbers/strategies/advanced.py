"""Deterministic bounded search, separator guarding and matching pursuit."""

from functools import lru_cache
from itertools import islice

from copsrobbers.game.state import Mode, Phase, State


def bounded_move(board, cops, mode, limit, score):
    if mode == Mode.ORDINARY and board.move_count(cops, mode) > limit:
        move = cops
        for i, cop in enumerate(cops):
            move = min((move[:i] + (vertex,) + move[i + 1:] for vertex in board.closed[cop]), key=score)
        return move
    return min(islice(board.cop_moves(cops, mode), limit), key=score)


def separator_score(board, cops, robber, distance_score):
    targets = board.separator_vertices[:len(cops) - 1]
    if not targets:
        return lambda move: (*distance_score(move), move)
    distances = [board.distances(vertex) for vertex in targets]

    def score(move):
        guards = sum(lengths[vertex] for lengths, vertex in zip(distances, move))
        return guards, *distance_score(move[len(distances):]), move

    return score


def matching_score(board, robber, maximum_targets, distance_score):
    from scipy.optimize import linear_sum_assignment

    targets = [robber, *sorted(board.open[robber], key=lambda v: (-len(board.open[v]), v))][:maximum_targets]
    distance = [board.distances(vertex) for vertex in targets]

    def score(move):
        costs = [[lengths[cop] for lengths in distance] for cop in move]
        assigned_rows, assigned_targets = linear_sum_assignment(costs)
        total = sum(costs[row][target] for row, target in zip(assigned_rows, assigned_targets))
        return total, *distance_score(move), move

    return score


class SearchBudget(Exception):
    """The deterministic minimax node limit was reached."""


def limited_minimax(board, cops, robber, mode, joint_limit, max_depth, node_limit, fallback_score):
    fallback = bounded_move(board, cops, mode, joint_limit, fallback_score)
    if board.move_count(cops, mode) > joint_limit:
        return fallback
    remaining = node_limit
    initial = State(cops, robber)

    @lru_cache(maxsize=node_limit)
    def evaluate(state, depth):
        nonlocal remaining
        remaining -= 1
        if remaining < 0:
            raise SearchBudget
        if state.captured:
            return 0, -depth, 0, 0
        if depth == 0:
            controlled = board.coverage(state.cops)
            options = sum(vertex not in controlled for vertex in board.closed[state.robber])
            nearby = min(board.distances(state.robber)[vertex] for vertex in state.cops)
            return 1, options, nearby, -len(controlled)
        if state.phase == Phase.COP and board.move_count(state.cops, mode) > joint_limit:
            raise SearchBudget
        choose = min if state.phase == Phase.COP else max
        return choose(evaluate(child, depth - 1) for child in board.successors(state, mode))

    best = fallback
    for depth in range(1, max_depth + 1):
        try:
            _, best = min((evaluate(state, depth - 1), state.cops) for state in board.successors(initial, mode))
        except SearchBudget:
            break
    return best
