"""Ordinary win-only backend with one substep per ordered cop."""

from array import array
from collections import deque
from itertools import product

SOLVER_ID = "sequential_win"
SOLVER_VERSION = "1"


def state_count(n, k):
    return (k + 1) * n ** (k + 1)


def solve_win(board, k, check=lambda: None):
    n = board.n
    phases = k + 1
    positions = n ** phases
    check()
    winning = bytearray(positions * phases)
    remaining = array("I", [0]) * positions
    queue = deque()
    for ordinal, cops in enumerate(product(board.vertices, repeat=k)):
        if ordinal % 256 == 0:
            check()
        for robber in board.vertices:
            remaining[ordinal * n + robber] = len(board.closed[robber])
        for robber in sorted(set(cops)):
            offset = (ordinal * n + robber) * phases
            for state in range(offset, offset + phases):
                winning[state] = 1
                queue.append(state)
    increments = tuple(n ** (k - phase) for phase in range(k))
    states = edges = 0
    while queue:
        target = queue.popleft()
        states += 1
        if states % 256 == 0:
            check()
        position, phase = divmod(target, phases)
        prior_phase = (phase - 1) % phases
        increment = 1 if prior_phase == k else increments[prior_phase]
        vertex = position // increment % n
        for prior_vertex in board.closed[vertex]:
            prior_position = position + (prior_vertex - vertex) * increment
            predecessor = prior_position * phases + prior_phase
            if winning[predecessor]:
                continue
            edges += 1
            if prior_phase == k:
                remaining[prior_position] -= 1
                if remaining[prior_position]:
                    continue
            winning[predecessor] = 1
            queue.append(predecessor)

    for ordinal, cops in enumerate(product(board.vertices, repeat=k)):
        if ordinal % 256 == 0:
            check()
        offset = ordinal * n * phases
        if all(winning[offset + r * phases] for r in board.vertices):
            return True, cops, states, edges
    return False, None, states, edges
