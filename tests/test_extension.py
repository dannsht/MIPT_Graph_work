import json

import networkx as nx
import pytest

from copsrobbers.datasets.validate import _validate_dynamics, _validate_features
from copsrobbers.experiments.config import DEFAULTS
from copsrobbers.game.dynamics import Dynamics, safe_robber_destinations
from copsrobbers.game.rules import Board
from copsrobbers.game.simulator import simulate
from copsrobbers.game.state import Mode, State
from copsrobbers.graphs.coverage import zone_coverage
from copsrobbers.graphs.expansion import neighborhood_expansion
from copsrobbers.graphs.generate import erdos_grid, generate_sample
from copsrobbers.graphs.structural import distances, spectral
from copsrobbers.ml.extended_config import extended_config
from copsrobbers.ml.extended_data import _labels, _shared_splits, ablation_columns, infer_features
from copsrobbers.strategies.verify import fixed_policy_response


def test_path_neighborhoods_and_overlap_have_hand_counted_values():
    board = Board(nx.path_graph(4))
    config = dict(radii=[1, 2], cover_percent=[25, 100], sample_size=0)
    expansion, reach, exact = neighborhood_expansion(board, config, 17, lambda: None)
    assert exact
    assert [row["ball_size_mean"] for row in expansion] == [2.5, 3.5]
    assert expansion[0]["bfs_layer_mean"] == 1.5
    assert [row["cover_radius_mean"] for row in reach] == [0, 2.5]
    cases, greedy, vertices = zone_coverage(board, dict(k=[1, 3], pair_samples=32, pair_exact_max_n=10), 17, lambda: None)
    stats = {row["pair_type"]: row for row in cases}
    assert stats["adjacent"]["closed_intersection_mean"] == 2
    assert stats["distance2"]["closed_jaccard_mean"] == 0.25
    assert vertices["best_two_coverage_vertices"] == 4
    assert vertices["dominated_fraction"] == 0.5
    assert [(row["covered_vertices"], row["marginal_vertices"]) for row in greedy] == [(3, 3), (4, 0)]


def test_unconditional_edgeless_graph_is_preserved_and_distances_are_missing():
    graph, attempts = generate_sample(dict(family="erdos_renyi", n=8, p=0, condition_on_connected=False), 24, 10)
    assert attempts == 1 and graph.number_of_edges() == 0
    with pytest.raises(ValueError, match="connected"):
        Board(graph)
    board = Board(graph, require_connected=False)
    config = dict(DEFAULTS["features"]["structural"], spectral_dense_max_n=2)
    spectrum, spectral_status, _ = spectral(board, config, 24, lambda: None)
    row, distance_status, _ = distances(board, config, 24, lambda: None)
    assert spectral_status == "exact" and spectrum["spectral_bipartivity"] == 1 and spectrum["algebraic_connectivity"] == 0
    assert distance_status == "partial" and "diameter" not in row and "mean_shortest_path" not in row
    assert row["unreachable_pair_count"] == 56
    assert dict((n, p) for n, p, _ in erdos_grid(dict(n=[16], p=[], alphas=[0.5], alpha_mode="erdos_power_v2"))) == {16: .25}


class PassingPolicy:
    deterministic = True

    def choose_move(self, board, cops, robber, mode, rng):
        return cops if rng is None else self.side(cops, robber)


def test_fixed_policy_cycle_and_state_telemetry():
    board = Board(nx.path_graph(4))
    cops, robber = PassingPolicy(), PassingPolicy()
    cops.side = lambda positions, vertex: positions
    robber.side = lambda positions, vertex: vertex
    initial = State((0,), 2)
    response = fixed_policy_response(board, Mode.LAZY, cops, [initial.cops], 100)
    assert initial not in response.ranks
    assert response.choose_robber((0,), 1) != 0
    assert safe_robber_destinations(board, initial) is None
    assert safe_robber_destinations(board, board.advance(initial, initial.cops, Mode.LAZY)) == (2, 3)
    dynamics = Dynamics(board, [1, 2], True)
    outcome, _ = simulate(board, Mode.LAZY, initial, cops, robber, 12, 24, 8, dynamics=dynamics)
    row = dynamics.finish(dict(outcome, turn_limit=8))
    assert outcome["outcome"] == "proven_policy_cycle"
    assert row["event_observed"] is False and row["followup_cop_turns"] == 8
    assert row["observations"] == 3 and row["repeated_states"] == 1
    assert dynamics.steps[1]["safe_robber_moves"] == 2
    assert json.loads(dynamics.steps[1]["chosen_action_json"]) == [0]


def test_exact_time_and_simulation_inputs_do_not_leak_or_coerce_missing_values():
    target = dict(name="capture_time", mode="ordinary", k=2)
    records = [dict(graph_id="good", mode="ordinary", k=2, status="completed", objective="capture_time",
                    is_k_copwin=True, capture_time_cop_turns=3),
               dict(graph_id="losing", mode="ordinary", k=2, status="completed", objective="capture_time",
                    is_k_copwin=False, capture_time_cop_turns=None),
               dict(graph_id="timeout", mode="ordinary", k=2, status="timeout", objective="capture_time",
                    is_k_copwin=None, capture_time_cop_turns=None)]
    assert list(_labels(target, [], records, [])) == ["good"]
    probe = dict(mode="lazy", k=2, cop_policy="safe_space", robber_policy="escape_space", turn_limit=20)
    with pytest.raises(ValueError, match="reuse"):
        extended_config(dict(targets=[dict(probe, name="capture_probability")], probe=probe))
    assert ablation_columns(["n_vertices", "simulation__capture_fraction"], "all") == ["n_vertices"]


def test_holdout_and_isomorphic_groups_share_one_partition():
    ids = list("abcdefghij")
    rows = [dict(graph_id=key, n_requested=n, graph_family="path", p_requested=None, alpha_requested=None)
            for key, n in zip(ids, [12, 8, 8, 8, 8, 8, 8, 8, 8, 8])]
    groups = {key: key for key in ids} | {"b": "a"}
    opts = extended_config(dict(targets=["c_L"], protocols=["iid", "ood_size"], ood={"n": [12]}))
    _, splits = _shared_splits(rows, groups, rows, opts, {})
    for protocol in opts["protocols"]:
        assigned = {row["graph_id"]: row["split"] for row in splits if row["protocol"] == protocol}
        assert assigned["a"] == assigned["b"]
        if protocol == "ood_size":
            assert assigned["a"] == "test"


def test_reverse_optional_foreign_keys_are_checked():
    episode = dict(episode_id="episode", task_status="completed", outcome="captured", plies_executed=1,
                   cop_turns_executed=1, turn_limit=8)
    data = dict(episode_dynamics=[dict(episode_id="episode", observations=2, repeated_states=0, steps_saved=True)],
                episode_steps=[], episode_context=[])
    with pytest.raises(ValueError, match="Missing or unexpected"):
        _validate_dynamics(data, {"episodes": {("episode",): episode}})
    runtime = dict(task_id="work", graph_id="graph", feature_version="2", operation="clique_number", status="exact",
                   lower_bound=3, upper_bound=3)
    with pytest.raises(ValueError, match="no corresponding invariant"):
        _validate_features({"feature_runtime": [runtime]}, {"feature_runtime": {}, "features_expensive": {},
                           "tasks": {("work",): dict(task_type="feature_group", graph_id="graph")}})


def test_sparse_graph_transformer_is_permutation_invariant_and_trainable():
    torch = pytest.importorskip("torch")
    from copsrobbers.ml.gnn_layers import GraphNetwork

    torch.manual_seed(29)
    network = GraphNetwork(2, 8, 2, "transformer", 2, global_dim=1, attention_heads=2)
    edges = torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]])
    features = torch.tensor([[0., 1.], [1., 0.], [1., 2.], [1., 1.]])
    ids = torch.tensor([0, 0, 0, 1])
    global_features = torch.tensor([[1.], [2.]])
    perm = torch.tensor([2, 0, 1, 3])
    first = network(features, edges, ids, 2, global_features)
    second = network(features[perm], torch.argsort(perm)[edges], ids[perm], 2, global_features)
    torch.testing.assert_close(first, second)
    assert not torch.allclose(first, network(features, edges, ids, 2, 2 * global_features))
    first.square().sum().backward()
    assert network.layers[0].qkv.weight.grad.abs().sum() > 0


def test_inference_only_runs_requested_expensive_algorithms(monkeypatch):
    import copsrobbers.graphs.feature_work as worker

    original = worker.materialize
    operations = []

    def instrument(board, args, check):
        operations.append(args["operation"])
        return original(board, args, check)

    monkeypatch.setattr(worker, "materialize", instrument)
    profile = dict(DEFAULTS["features"], legacy=False, groups=["expensive"])
    values = infer_features(nx.path_graph(5), 24, profile, ["expensive__clique_number__exact_value"])
    assert values == {"expensive__clique_number__exact_value": 2}
    assert operations == ["clique"]


def test_joint_head_loss_masks_missing_labels_and_projection_orders_counts():
    torch = pytest.importorskip("torch")
    from copsrobbers.ml.gnn import masked_head_loss
    from copsrobbers.ml.multitask import project_counts

    logits = torch.tensor([[3., 4., 0.], [1., 1., 1.]], requires_grad=True)
    expected = torch.tensor([[2., 0., 0.], [0., 2., 4.]])
    available = torch.tensor([[True, False, False], [False, True, True]])
    loss = masked_head_loss(logits, expected, available)
    assert loss.item() == pytest.approx((0.5 + 0.5 + 2.5) / 3)
    loss.backward()
    assert torch.all(logits.grad[~available] == 0)
    raw = logits.detach().numpy()
    discrete, constrained = project_counts(raw, [6, 4])
    assert discrete.tolist() == [[3, 4, 1], [1, 1, 1]]
    assert constrained.tolist() == [[1, 3, 4], [1, 1, 1]]


def test_fixed_selector_gives_each_graph_equal_weight():
    from copsrobbers.ml.selection import _fixed_policy

    def episode(turns):
        return {"capture_time_cop_turns": turns, "turn_limit": 12}

    ordinary = ("ordinary", 2, "max_min_distance", "paired", "greedy_domination", 12)
    repeats = {
        ("a", ordinary): [{"first": episode(0), "second": episode(4)} for _ in range(3)],
        ("b", ordinary): [{"first": episode(10), "second": episode(0)}],
    }
    assert _fixed_policy(repeats, {ordinary: {"first", "second"}}, {"a": "train", "b": "train"}) == {ordinary: "second"}


def test_selector_counts_pairs_with_only_technical_outcomes():
    from copsrobbers.ml.selection import EPISODE_CONTEXT, PAIRED_FIELDS, _replicates

    context = ("ordinary", 2, "max_min_distance", "paired", "greedy_domination", 12)

    def episode(pair, policy, outcome):
        return dict.fromkeys(PAIRED_FIELDS, 0) | dict(zip(EPISODE_CONTEXT, context), graph_id="a", pair_id=pair,
                                                     cop_policy_id=policy, outcome=outcome)

    rows = [episode("valid", "first", "captured"), episode("valid", "second", "turn_limit"),
            episode("both_failed", "first", "timeout"), episode("both_failed", "second", "error"),
            episode("mixed", "first", "captured"), episode("mixed", "second", "timeout"),
            episode("absent", "first", "captured"), episode(None, "first", "timeout")]
    repeats, incomplete, unpaired_technical = _replicates(rows, {context: {"first", "second"}})
    assert repeats == {("a", context): [{"first": rows[0], "second": rows[1]}]}
    assert incomplete == {context: 3}
    assert unpaired_technical == {context: 1}
