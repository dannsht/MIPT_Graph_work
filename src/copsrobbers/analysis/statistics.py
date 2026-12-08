"""Graph-clustered estimates and fixed-horizon survival summaries."""

import random
from collections import defaultdict
from statistics import fmean, median

from copsrobbers.identity import seed
from copsrobbers.strategies.cops import JOINT_MOVE_LIMIT_ERROR

BOOTSTRAP_REPEATS = 500
CONFIDENCE_LEVEL = 0.95
STRATEGY_KEYS = (
    "run_id", "graph_family", "n_requested", "p_requested", "alpha_requested", "condition_on_connected",
    "mode", "k", "cop_policy_id", "robber_policy_id", "placement_policy_id", "design",
    "policy_params_hash", "turn_limit",
)
STRATEGY_FIELDS = (
    *STRATEGY_KEYS, "n_episodes", "n_graphs", "n_samples", "n_valid", "n_captured", "n_uncaptured",
    "n_turn_limit", "n_proven_cycles", "n_errors", "n_timeouts", "n_joint_move_limits", "capture_fraction", "capture_ci_low",
    "capture_ci_high", "confidence_level", "bootstrap_repeats", "mean_capture_turns_conditional",
    "median_capture_turns_conditional", "capture_turns_q25_conditional", "capture_turns_q75_conditional",
    "capture_turns_q90_conditional", "restricted_mean_capture_turns", "mean_cop_moves",
    "mean_cop_decision_s", "mean_robber_decision_s", "mean_wall_s", "total_wall_s",
)
GAME_OUTCOMES = {"captured", "turn_limit", "proven_policy_cycle"}


def group_rows(rows, keys):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row.get(key) for key in keys)].append(row)
    return groups


def bootstrap_ratio(clusters, number, repeats=BOOTSTRAP_REPEATS):
    """Percentile interval resampling graphs and retaining their observations."""
    if len(clusters) < 2:
        return None, None
    rng = random.Random(number)
    values = []
    for _ in range(repeats):
        samples = rng.choices(clusters, k=len(clusters))
        numerator = sum(total for total, _ in samples)
        denominator = sum(count for _, count in samples)
        values.append(numerator / denominator)
    values.sort()
    tail = (1 - CONFIDENCE_LEVEL) / 2
    return values[int(tail * (repeats - 1))], values[int((1 - tail) * (repeats - 1))]


def summarize_strategies(rows):
    output = []
    for key, episodes in group_rows(rows, STRATEGY_KEYS).items():
        group = dict(zip(STRATEGY_KEYS, key))
        valid = [row for row in episodes if row["outcome"] in GAME_OUTCOMES]
        captures = sorted(row["capture_time_cop_turns"] for row in valid if row["outcome"] == "captured")
        by_graph = group_rows(valid, ("graph_id",))
        counts = [
            (sum(row["outcome"] == "captured" for row in cluster), len(cluster))
            for _, cluster in sorted(by_graph.items())
        ]
        bootstrap_key = {name: value for name, value in group.items() if name != "run_id"}
        low, high = bootstrap_ratio(counts, seed(0, "capture_fraction", bootstrap_key))
        wall = [row["wall_s"] for row in episodes if row["wall_s"] is not None]
        horizon = group["turn_limit"]
        cop_decisions = sum(row["cop_decisions"] for row in valid)
        robber_decisions = sum(row["robber_decisions"] for row in valid)
        restricted_total = sum(captures) + (len(valid) - len(captures)) * horizon
        output.append(dict(
            **group, n_episodes=len(episodes), n_graphs=len({row["graph_id"] for row in episodes}),
            n_samples=len({row["sample_id"] for row in episodes}), n_valid=len(valid), n_captured=len(captures),
            n_uncaptured=len(valid) - len(captures), n_turn_limit=sum(row["outcome"] == "turn_limit" for row in valid),
            n_proven_cycles=sum(row["outcome"] == "proven_policy_cycle" for row in valid),
            n_errors=len(episodes) - len(valid), n_timeouts=sum(row["outcome"] == "timeout" for row in episodes),
            n_joint_move_limits=sum(row["outcome"] == "error"
                                    and (row.get("error_message") or "").startswith(JOINT_MOVE_LIMIT_ERROR)
                                    for row in episodes),
            capture_fraction=len(captures) / len(valid) if valid else None, capture_ci_low=low, capture_ci_high=high,
            confidence_level=CONFIDENCE_LEVEL if low is not None else None,
            bootstrap_repeats=BOOTSTRAP_REPEATS if low is not None else None,
            mean_capture_turns_conditional=fmean(captures) if captures else None,
            median_capture_turns_conditional=median(captures) if captures else None,
            capture_turns_q25_conditional=_quantile(captures, .25), capture_turns_q75_conditional=_quantile(captures, .75),
            capture_turns_q90_conditional=_quantile(captures, .9),
            restricted_mean_capture_turns=restricted_total / len(valid) if valid else None,
            mean_cop_moves=fmean(row["cop_moves_total"] for row in valid) if valid else None,
            mean_cop_decision_s=sum(row["cop_decision_total_s"] for row in valid) / cop_decisions if cop_decisions else None,
            mean_robber_decision_s=sum(row["robber_decision_total_s"] for row in valid) / robber_decisions if robber_decisions else None,
            mean_wall_s=fmean(wall) if wall else None, total_wall_s=sum(wall) if wall else None,
        ))
    return output


def _quantile(sorted_values, quantile):
    if not sorted_values:
        return None
    position = (len(sorted_values) - 1) * quantile
    index = int(position)
    fraction = position - index
    return sorted_values[index] * (1 - fraction) + sorted_values[min(index + 1, len(sorted_values) - 1)] * fraction
