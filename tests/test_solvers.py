from itertools import combinations, product
from math import inf

import networkx as nx
import pytest

from copsrobbers.game.rules import Board
from copsrobbers.game.state import Phase, State
from copsrobbers.graphs.generate import make_reference
from copsrobbers.solvers.domination import bounds, exact_set
from copsrobbers.solvers.reference import solve
from copsrobbers.solvers.sequential import solve_win


def forward_horizons(graph, k, lazy):
    """Direct finite-horizon iteration using a separately built transition relation."""
    closed = {v: {v, *graph[v]} for v in graph}
    ranks, pending = {}, {}
    for cops in product(graph, repeat=k):
        joint = list(product(*(closed[cop] for cop in cops)))
        if lazy:
            joint = [move for move in joint if sum(old != new for old, new in zip(cops, move)) <= 1]
        for robber in graph:
            a, b = State(cops, robber, Phase.COP), State(cops, robber, Phase.ROBBER)
            if robber in cops:
                ranks[a] = ranks[b] = 0
            else:
                pending[a] = joint  # Converted lazily below to avoid duplicating joint moves per robber.
                pending[b] = [State(cops, dest, Phase.COP) for dest in closed[robber]]
    horizon = 0
    while True:
        added = []
        for state, actions in pending.items():
            if state.phase == Phase.COP:
                win = any(State(cops, state.robber, Phase.ROBBER) in ranks for cops in actions)
            else:
                win = all(successor in ranks for successor in actions)
            if win:
                added.append(state)
        if not added:
            break
        horizon += 1
        for state in added:
            del pending[state]
            ranks[state] = horizon
    best = min(max(ranks.get(State(cops, r), inf) for r in graph) for cops in product(graph, repeat=k))
    return ranks, best


def labelled_connected(max_n):
    for n in range(1, max_n + 1):
        possible = list(combinations(range(n), 2))
        for chosen in product((False, True), repeat=len(possible)):
            graph = nx.empty_graph(n)
            graph.add_edges_from(edge for edge, include in zip(possible, chosen) if include)
            if nx.is_connected(graph):
                yield graph


def test_exhaustive_forward_ranks_up_to_four_vertices():
    assert len(list(labelled_connected(4))) == 44
    for graph in labelled_connected(4):
        board = Board(graph)
        for k in (1, 2, 3):
            ordinary, lazy = [solve(board, k, mode) for mode in ("ordinary", "lazy")]
            assert solve_win(board, k)[0] == ordinary.is_k_copwin
            for result, is_lazy in ((ordinary, False), (lazy, True)):
                ranks, optimum = forward_horizons(graph, k, is_lazy)
                assert result.optimal_plies == (None if optimum == inf else optimum)
                for cops, robber, phase in product(product(graph, repeat=k), graph, Phase):
                    state = State(cops, robber, phase)
                    expected = ranks.get(state, inf)
                    assert result.rank(state) == expected
                    assert result.rank(State(cops[::-1], robber, phase)) == expected
                if k == 1:
                    assert ordinary.ranks == lazy.ranks


@pytest.mark.parametrize(
    "family,params,expected",
    [
        ("singleton", {}, (1, 1, 1)), ("complete", {"size": 6}, (1, 1, 1)),
        ("star", {"size": 5}, (1, 1, 1)), ("path", {"size": 5}, (1, 1, 2)),
        ("cycle", {"size": 4}, (2, 2, 2)), ("cycle", {"size": 8}, (2, 2, 3)),
        ("petersen", {}, (3, 3, 3)), ("rook", {"size": 2}, (2, 2, 2)),
        ("rook", {"size": 3}, (2, 3, 3)),
        ("tree", {"size": 6, "seed_value": 1}, (1, 1, None)),
        ("tree", {"size": 7, "seed_value": 17}, (1, 1, None)),
    ],
)
def test_mathematical_families(family, params, expected):
    board = Board(make_reference(family, **params))
    lo, upper = bounds(board)
    gamma = len(exact_set(board, lo, upper))
    if expected[2] is not None:
        assert gamma == expected[2]
    counts = []
    for mode in ("ordinary", "lazy"):
        counts.append(next(k for k in range(1, gamma + 1) if solve(board, k, mode).is_k_copwin))
    assert tuple(counts) == expected[:2]
    assert 1 <= counts[0] <= counts[1] <= gamma <= board.n


@pytest.mark.parametrize("graph", [nx.petersen_graph(), make_reference("rook", size=3), nx.path_graph(5),
                                  nx.fast_gnp_random_graph(7, 0.6, seed=18),
                                  nx.fast_gnp_random_graph(6, 0.5, seed=30)])
def test_independent_minimax_on_references_and_random_graphs(graph):
    board = Board(graph)
    for k in (1, 2, 3):
        for mode in ("ordinary", "lazy"):
            result = solve(board, k, mode)
            _, best = forward_horizons(graph, k, mode == "lazy")
            assert result.optimal_plies == (None if best == inf else best)
        assert solve_win(board, k)[0] == solve(board, k, "ordinary").is_k_copwin


def test_time_convention_and_monotonicity():
    for mode in ("ordinary", "lazy"):
        assert solve(Board(nx.empty_graph(1)), 1, mode).capture_time_cop_turns == 0
        assert solve(Board(nx.complete_graph(5)), 1, mode).capture_time_cop_turns == 1
        assert solve(Board(nx.path_graph(5)), 1, mode).capture_time_cop_turns == 2
        assert solve(Board(nx.path_graph(3)), 4, mode).capture_time_cop_turns == 0
    board = Board(make_reference("rook", size=3))
    times = {}
    for mode in ("ordinary", "lazy"):
        times[mode] = [solve(board, k, mode).capture_time_cop_turns or inf for k in (1, 2, 3, 4)]
        assert times[mode] == sorted(times[mode], reverse=True)
    assert times["ordinary"] == [inf, 2, 1, 1]
    assert times["lazy"] == [inf, inf, 1, 1]


def test_same_team_can_take_strictly_longer_under_lazy_rules():
    graph = nx.cycle_graph(9)
    board = Board(graph)
    for mode, plies, turns in (("ordinary", 3, 2), ("lazy", 5, 3)):
        _, expected = forward_horizons(graph, 2, mode == "lazy")
        result = solve(board, 2, mode)
        assert result.optimal_plies == expected == plies
        assert result.capture_time_cop_turns == turns


def test_moves_and_optimal_policy_rank_progress():
    board = Board(nx.cycle_graph(4))
    initial = State((0, 0), 2)
    lazy = list(board.successors(initial, "lazy"))
    assert {state.cops for state in lazy} == {(0, 0), (1, 0), (3, 0), (0, 1), (0, 3)}
    assert len(lazy) == 5
    assert State((1, 3), 2, Phase.ROBBER) in board.successors(initial, "ordinary")
    with pytest.raises(ValueError, match="Illegal"):
        board.advance(initial, (1, 3), "lazy")
    trapped = board.advance(State((0, 0), 1, Phase.ROBBER), 0, "lazy")
    assert trapped.captured and list(board.successors(trapped, "lazy")) == []
    for mode in ("ordinary", "lazy"):
        result = solve(board, 2, mode)
        for cops, r, phase in product(product(board.vertices, repeat=2), board.vertices, Phase):
            state = State(cops, r, phase)
            rank = result.rank(state)
            if state.captured:
                continue
            if phase == Phase.ROBBER and rank < inf:
                assert all(result.rank(next_state) < rank for next_state in board.successors(state, mode))
            if phase == Phase.ROBBER and rank == inf:
                assert result.rank(board.advance(state, result.choose_robber(cops, r), mode)) == inf
            if phase == Phase.COP and rank < inf:
                assert result.rank(board.advance(state, result.choose_cops(cops, r), mode)) == rank - 1


def test_relabeling_changes_graph_ids_but_preserves_game():
    graph = nx.path_graph(6)
    permuted = nx.relabel_nodes(graph, {0: 4, 1: 2, 2: 5, 3: 0, 4: 1, 5: 3})
    for k in (1, 2):
        for mode in ("ordinary", "lazy"):
            assert solve(Board(graph), k, mode).optimal_plies == solve(Board(permuted), k, mode).optimal_plies
