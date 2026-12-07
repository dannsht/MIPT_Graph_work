"""Start positions are independent of movement policies."""

from copsrobbers.solvers.domination import greedy_set

PLACEMENTS = {"random", "degree", "greedy_domination", "farthest_first", "optimal", "fixed"}
ROBBER_STARTS = {"safe_random", "farthest", "hardest", "fixed"}


def choose_start(board, k, rng, policy, *, fixed=None, solution=None):
    if policy == "random":
        return tuple(rng.sample(board.vertices, min(k, board.n))) + (0,) * max(0, k - board.n)
    if policy == "fixed":
        if fixed is None or len(fixed) != k or any(cop not in board.vertices for cop in fixed):
            raise ValueError(f"Fixed start {fixed} is invalid for k={k}, n={board.n}")
        return tuple(fixed)
    by_degree = sorted(board.vertices, key=lambda v: (-len(board.open[v]), v))
    if policy == "degree":
        order = by_degree
    elif policy == "greedy_domination":
        primary = greedy_set(board)
        selected = set(primary)
        order = (*primary, *(v for v in by_degree if v not in selected))
    elif policy == "farthest_first":
        first = by_degree[0]
        order = [first]
        closest = dict(board.distances(first))
        while len(order) < min(k, board.n):
            vertex = min((v for v in board.vertices if v not in order), key=lambda v: (-closest[v], v))
            order.append(vertex)
            for other, distance in board.distances(vertex).items():
                closest[other] = min(closest[other], distance)
    elif policy == "optimal":
        if solution is None or solution.optimal_start is None:
            raise ValueError("An optimal winning placement is unavailable")
        return solution.optimal_start
    else:
        raise ValueError(f"Unknown placement: {policy}")
    return tuple(order[:k]) + (order[0],) * max(0, k - len(order))


def choose_robber_start(board, cops, rng, policy, *, fixed=None, solution=None):
    if policy == "fixed":
        if fixed not in board.vertices:
            raise ValueError(f"Invalid fixed robber start: {fixed}")
        return fixed
    available = tuple(v for v in board.vertices if v not in cops) or (0,)
    if policy == "hardest":
        from copsrobbers.game.state import State

        if solution is None:
            raise ValueError("Hardest robber start requires exact ranks")
        return min(available, key=lambda v: (-solution.rank(State(cops, v)), v))
    if policy == "farthest":
        distances = [board.distances(cop) for cop in set(cops)]
        return min(available, key=lambda v: (-min(d[v] for d in distances), v))
    if policy != "safe_random":
        raise ValueError(f"Unknown robber placement: {policy}")
    coverage = board.coverage(cops)
    safe = tuple(v for v in available if v not in coverage)
    return rng.choice(safe or available)
