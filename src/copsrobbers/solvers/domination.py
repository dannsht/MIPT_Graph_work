"""Constructive upper bounds and exact cardinality search using bitsets."""

from itertools import combinations
from math import ceil


def greedy_set(board):
    # Maintain gains incrementally. Each vertex becomes covered at most once.
    from heapq import heapify, heappop, heappush

    gains = [len(neighbors) for neighbors in board.closed]
    queue = [(-gain, vertex) for vertex, gain in enumerate(gains)]
    heapify(queue)
    uncovered = set(board.vertices)
    chosen = []
    while uncovered:
        neg_gain, vertex = heappop(queue)
        if -neg_gain != gains[vertex]:
            continue
        chosen.append(vertex)
        for covered in board.closed[vertex]:
            if covered not in uncovered:
                continue
            uncovered.remove(covered)
            for other in board.closed[covered]:
                gains[other] -= 1
                heappush(queue, (-gains[other], other))
    return tuple(chosen)


def bounds(board):
    return ceil(board.n / max(map(len, board.closed))), greedy_set(board)


def exact_set(board, lower, upper_set, check=lambda: None):
    full = (1 << board.n) - 1
    masks = tuple(sum(1 << v for v in row) for row in board.closed)
    for size in range(lower, len(upper_set)):
        for index, vertices in enumerate(combinations(board.vertices, size)):
            if index % 256 == 0:
                check()
            union = 0
            for vertex in vertices:
                union |= masks[vertex]
            if union == full:
                return vertices
    return upper_set
