"""Phase-aware state observations and streaming episode aggregates."""

from collections import Counter
from itertools import combinations
from statistics import fmean

from copsrobbers.game.state import Phase
from copsrobbers.identity import json_text

DYNAMICS_FIELDS = {
    "episode_steps": tuple("""
        episode_id state_index round_index state_phase state_captured cops_json robber_vertex action_phase chosen_action_json
        decision_s safe_robber_moves uncontrolled_vertices controlled_fraction safe_component_size
        nearest_cop_distance farthest_cop_distance mean_cop_distance inter_cop_distances_json inter_cop_distance_mean
        inter_cop_distance_min inter_cop_distance_max control_overlap_vertices control_redundant_fraction
        nearby_cops_by_radius_json uncontrolled_change safe_component_change state_seen_previously prior_visits repeated_states
        cop_moves_total cop_passes robber_passes
    """.split()),
    "episode_dynamics": tuple("""
        episode_id dynamics_version dynamics_params_hash observations repeated_states cop_passes robber_passes
        uncontrolled_initial uncontrolled_final safe_component_initial safe_component_final
        uncontrolled_shrink_per_cop_turn safe_component_shrink_per_cop_turn aggregates_json
        event_observed censoring_status followup_cop_turns strategy_setup_s oracle_states_processed peak_rss_bytes steps_saved
    """.split()),
    "episode_context": ("episode_id", "k_protocols_json", "mode_min_k", "cop_count_excess", "density_stratum"),
}
DYNAMICS_KEYS = {"episode_steps": ("episode_id", "state_index"), "episode_dynamics": ("episode_id",),
                 "episode_context": ("episode_id",)}
DYNAMICS_INTS = set("""
    state_index round_index robber_vertex safe_robber_moves uncontrolled_vertices safe_component_size
    nearest_cop_distance farthest_cop_distance inter_cop_distance_min inter_cop_distance_max control_overlap_vertices
    uncontrolled_change safe_component_change prior_visits repeated_states cop_passes robber_passes observations
    uncontrolled_initial uncontrolled_final safe_component_initial safe_component_final followup_cop_turns
    mode_min_k cop_count_excess density_stratum oracle_states_processed
""".split())
DYNAMICS_FLOATS = set("""
    controlled_fraction mean_cop_distance inter_cop_distance_mean control_redundant_fraction
    uncontrolled_shrink_per_cop_turn safe_component_shrink_per_cop_turn
""".split())
DYNAMICS_BOOLS = {"state_captured", "state_seen_previously", "event_observed", "steps_saved"}


def safe_robber_destinations(board, state, coverage=None):
    """At a robber decision, avoid immediate capture and the next possible cop capture."""
    if state.phase != Phase.ROBBER or state.captured:
        return None
    controlled = board.coverage(state.cops) if coverage is None else coverage
    return tuple(vertex for vertex in board.closed[state.robber] if vertex not in controlled)


def safe_component(board, vertex, controlled, check=lambda: None):
    if vertex in controlled:
        return None
    seen = {vertex}
    queue = [vertex]
    processed = 0
    while queue:
        current = queue.pop()
        for neighbor in board.open[current]:
            if neighbor not in seen and neighbor not in controlled:
                seen.add(neighbor)
                queue.append(neighbor)
        processed += 1
        if processed % 512 == 0:
            check()
    return seen


STATE_VALUES = (
    "safe_robber_moves", "uncontrolled_vertices", "controlled_fraction", "safe_component_size",
    "nearest_cop_distance", "farthest_cop_distance", "mean_cop_distance", "inter_cop_distance_mean",
    "inter_cop_distance_min", "inter_cop_distance_max", "control_overlap_vertices", "control_redundant_fraction",
    "uncontrolled_change", "safe_component_change", "decision_s", "cop_moves_total", "cop_passes", "robber_passes",
)


class Dynamics:
    def __init__(self, board, radii, save_steps, check=lambda: None):
        self.board, self.radii, self.save_steps, self.check = board, radii, save_steps, check
        self.seen = Counter()
        self.repeated = self.cop_passes = self.robber_passes = self.observations = 0
        self.steps, self.statistics = [], {}
        self.first = self.last = None
        self.strategy_setup_s = self.oracle_states_processed = None

    def _aggregate(self, metric, value):
        if value is None:
            return
        minimum, maximum, total, count = self.statistics.get(metric, (value, value, 0, 0))
        self.statistics[metric] = min(minimum, value), max(maximum, value), total + value, count + 1

    def observe(self, state, counts, *, previous=None, action=None, decision_s=None):
        board = self.board
        self.check()
        controlled = board.coverage(state.cops)
        multiplicity = Counter(vertex for cop in state.cops for vertex in board.closed[cop])
        pair_distances = [board.distances(first)[second] for first, second in combinations(state.cops, 2)]
        distances = [board.distances(state.robber)[cop] for cop in state.cops]
        safe_moves = safe_robber_destinations(board, state, controlled)
        component = safe_component(board, state.robber, controlled, self.check)
        near = {radius: sum(distance <= radius for distance in distances) for radius in self.radii}
        prior_visits = self.seen[state]
        self.seen[state] += 1
        self.repeated += int(prior_visits > 0)
        if previous is not None:
            self.cop_passes += int(previous.phase == Phase.COP and previous.cops == state.cops)
            self.robber_passes += int(previous.phase == Phase.ROBBER and previous.robber == state.robber)
        uncontrolled = board.n - len(controlled)
        size = len(component) if component is not None else None
        last_size = self.last["safe_component_size"] if self.last else None
        row = dict(
            state_index=counts["plies_executed"], round_index=counts["cop_turns_executed"], state_phase=state.phase.name,
            state_captured=state.captured, cops_json=json_text(state.cops), robber_vertex=state.robber,
            action_phase=previous.phase.name if previous is not None else None,
            chosen_action_json=json_text(action) if previous is not None else None, decision_s=decision_s,
            safe_robber_moves=len(safe_moves) if safe_moves is not None else None, uncontrolled_vertices=uncontrolled,
            controlled_fraction=len(controlled) / board.n, safe_component_size=size,
            nearest_cop_distance=min(distances), farthest_cop_distance=max(distances), mean_cop_distance=fmean(distances),
            inter_cop_distances_json=json_text(pair_distances),
            inter_cop_distance_mean=fmean(pair_distances) if pair_distances else None,
            inter_cop_distance_min=min(pair_distances) if pair_distances else None,
            inter_cop_distance_max=max(pair_distances) if pair_distances else None,
            control_overlap_vertices=sum(count > 1 for count in multiplicity.values()),
            control_redundant_fraction=1 - len(controlled) / sum(multiplicity.values()),
            nearby_cops_by_radius_json=json_text(near),
            uncontrolled_change=uncontrolled - self.last["uncontrolled_vertices"] if self.last else None,
            safe_component_change=size - last_size if size is not None and last_size is not None else None,
            state_seen_previously=prior_visits > 0, prior_visits=prior_visits, repeated_states=self.repeated,
            cop_moves_total=counts["cop_moves_total"], cop_passes=self.cop_passes, robber_passes=self.robber_passes,
        )
        for name in STATE_VALUES:
            self._aggregate(name, row[name])
        for radius, count in near.items():
            self._aggregate(f"cops_within_{radius}", count)
        self.observations += 1
        if self.first is None:
            self.first = row
        self.last = row
        if self.save_steps:
            self.steps.append(row)

    def finish(self, episode):
        capture = episode["outcome"]
        event = capture == "captured"
        censoring = {"captured": "event", "turn_limit": "administrative", "proven_policy_cycle": "proven_cycle"}
        valid = capture in censoring
        turns = episode["cop_turns_executed"]
        first, last = self.first, self.last
        shrinking = {}
        for name, prefix in (("uncontrolled_vertices", "uncontrolled"), ("safe_component_size", "safe_component")):
            start, end = first[name], last[name]
            shrinking.update({f"{prefix}_initial": start, f"{prefix}_final": end,
                              f"{prefix}_shrink_per_cop_turn": (start - end) / turns
                              if turns and start is not None and end is not None else None})
        return dict(
            observations=self.observations, repeated_states=self.repeated, cop_passes=self.cop_passes,
            robber_passes=self.robber_passes, **shrinking, event_observed=event if valid else None,
            censoring_status=censoring.get(capture, "invalid"),
            followup_cop_turns=(episode["turn_limit"] if capture == "proven_policy_cycle" else turns) if valid else None,
            strategy_setup_s=self.strategy_setup_s, oracle_states_processed=self.oracle_states_processed,
            steps_saved=self.save_steps,
            aggregates_json=json_text({key: dict(min=minimum, max=maximum, mean=total / count, observations=count)
                                        for key, (minimum, maximum, total, count) in self.statistics.items()}),
        )
