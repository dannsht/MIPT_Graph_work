from collections import deque

import networkx as nx
import pytest

from copsrobbers.game.rules import Board
from copsrobbers.game.simulator import simulate
from copsrobbers.game.state import Phase, State
from copsrobbers.strategies.cops import CopPolicy
from copsrobbers.strategies.verify import verify


class Pass:
    deterministic = True

    def choose_move(self, graph, cops, robber, mode, rng):
        return cops


class RobberStay:
    deterministic = True

    def choose_move(self, graph, cops, robber, mode, rng):
        return robber


class RobberSuicide(RobberStay):
    def choose_move(self, graph, cops, robber, mode, rng):
        return cops[0]


def independent_dag(board, mode, cop_policy, start):
    roots = [State(start, vertex) for vertex in board.vertices]
    states = nx.DiGraph()
    queue = deque(roots)
    states.add_nodes_from(roots)
    while queue:
        state = queue.popleft()
        if state.captured:
            continue
        if state.phase == Phase.COP:
            moves = [State(cop_policy.choose_move(board, state.cops, state.robber, mode, None), state.robber, Phase.ROBBER)]
        else:
            moves = [State(state.cops, vertex) for vertex in board.closed[state.robber]]
        for move in moves:
            if move not in states:
                queue.append(move)
            states.add_edge(state, move)
    if not nx.is_directed_acyclic_graph(states):
        return False, None
    return True, nx.dag_longest_path_length(states)


@pytest.mark.parametrize("policy", [Pass(), CopPolicy("greedy_distance"), CopPolicy("safe_space"), CopPolicy("guard_chase")])
@pytest.mark.parametrize("mode", ["ordinary", "lazy"])
def test_formal_with_independent_cycle_check(policy, mode):
    for board, start in ((Board(nx.path_graph(5)), (2,)), (Board(nx.cycle_graph(5)), (0, 1))):
        expected = independent_dag(board, mode, policy, start)
        actual = verify(board, mode, policy, [start], 10_000)
        assert (actual.guaranteed_win, actual.worst_plies) == expected
        assert actual.robber_starts_checked == board.n


def test_censored_stochastic_repeats_and_proven_cycles():
    board = Board(nx.cycle_graph(4))
    result, _ = simulate(board, "lazy", State((0,), 2), Pass(), RobberStay(), 1, 2, 10)
    assert result["outcome"] == "proven_policy_cycle"
    assert result["capture_time_cop_turns"] is None
    robber = RobberStay()
    robber.deterministic = False
    result, _ = simulate(board, "lazy", State((0,), 2), Pass(), robber, 1, 2, 10)
    assert result["outcome"] == "turn_limit"
    assert result["cop_turns_executed"] == 10
    assert result["capture_time_cop_turns"] is None


@pytest.mark.parametrize("policy", ["random_legal", "random_capture_first"])
def test_one_cop_uses_the_same_seeded_moves_in_both_modes(policy):
    board = Board(nx.path_graph(5))
    ordinary, lazy = (
        simulate(board, mode, State((2,), 0), CopPolicy(policy), RobberStay(), 1, 2, 6, True)
        for mode in ("ordinary", "lazy")
    )
    assert ordinary[1]
    fields = ("phase", "cops_after_json", "robber_after", "captured")
    assert [tuple(move[field] for field in fields) for move in ordinary[1]] == [
        tuple(move[field] for field in fields) for move in lazy[1]
    ]
    assert ordinary[0]["outcome"] == lazy[0]["outcome"]
    assert ordinary[0]["capture_time_cop_turns"] == lazy[0]["capture_time_cop_turns"]


def test_capture_on_robber_move_or_placement():
    board = Board(nx.path_graph(2))
    result, trace = simulate(board, "lazy", State((0,), 1), Pass(), RobberSuicide(), 1, 2, 1, True)
    assert (result["outcome"], result["capture_time_cop_turns"], result["plies_executed"], result["cop_moves_total"]) == (
        "captured", 1, 2, 0,
    )
    assert trace[1]["captured"]
    result, trace = simulate(board, "ordinary", State((0,), 0), Pass(), RobberStay(), 1, 2, 1, True)
    assert (result["outcome"], result["capture_time_cop_turns"], trace) == ("captured", 0, [])
