"""Ordered public CSV headers and relational keys."""

from copsrobbers.game.dynamics import DYNAMICS_FIELDS, DYNAMICS_KEYS
from copsrobbers.graphs.feature_registry import FEATURE_FIELDS, FEATURE_KEYS

VERSION = "1"
TASK_STATUSES = frozenset("pending running completed timeout memory_limit state_limit skipped_budget interrupted error".split())
EPISODE_OUTCOMES = frozenset("captured turn_limit proven_policy_cycle invalid_move timeout error".split())
_FIELDS = {
    "graphs": "schema_version graph_id n_vertices n_edges density is_connected graph6 canonical_id wl_hash",
    "graph_samples": """schema_version run_id sample_id graph_id graph_family n_requested p_requested alpha_requested
                      generation_params_json master_seed graph_seed replicate_id condition_on_connected attempt_count rejected_count sample_status""",
    "generation_plan": """schema_version run_id task_id sample_id graph_family n_requested p_requested alpha_requested
                          condition_on_connected""",
    "edges": "graph_id source target",
    "features": """graph_id feature_version feature_status n_vertices n_edges density degree_min degree_max degree_mean degree_std
                   degree_q25 degree_q50 degree_q75 degree_gini degree_cv clustering_mean transitivity triangle_count assortativity
                   diameter radius mean_shortest_path degeneracy core_mean articulation_count bridge_count component_count
                   domination_greedy_ub feature_wall_s feature_peak_rss_bytes diameter_estimate mean_shortest_path_estimate
                   distance_sample_size feature_seed feature_params_hash""",
    "exact_results": """task_id run_id graph_id mode k objective solver_id solver_version params_hash status result_status
                        is_k_copwin capture_time_cop_turns capture_time_plies optimal_start_json optimal_witness_cop_moves states_estimated
                        states_processed edges_processed memory_estimate_bytes wall_s cpu_s peak_rss_bytes timeout_s
                        memory_limit_bytes error_type error_message domination_value lower_bound upper_bound dominating_set_json""",
    "graph_labels": """run_id graph_id label_version c c_lb c_ub c_status c_L c_L_lb c_L_ub c_L_status
                       gamma gamma_lb gamma_ub gamma_status gap_lazy ratio_lazy capture_ordinary_min_k capture_lazy_min_k
                       capture_ordinary_min_k_status capture_lazy_min_k_status capture_time_gap_min_k capture_time_ratio_min_k
                       c_proof c_L_proof gamma_proof""",
    "policy_verification": """verification_id run_id graph_id mode k cop_policy_id policy_params_hash placement_policy_id
                              placement_scope verification_type design initial_cops_json winning_start_json placement_seed
                              placements_checked robber_starts_checked status guaranteed_win worst_capture_cop_turns
                              worst_capture_plies states_processed wall_s peak_rss_bytes error_message
                              optimal_comparable_turns optimal_comparable_status""",
    "episodes": """episode_id run_id graph_id sample_id mode k cop_policy_id robber_policy_id placement_policy_id
                   policy_params_hash design pair_id repeat_id placement_seed cop_seed robber_seed simulation_seed
                   initial_cops_json initial_robber turn_limit task_status outcome capture_time_cop_turns plies_executed cop_turns_executed
                   cop_moves_total robber_moves_total cop_decisions robber_decisions cop_decision_total_s robber_decision_total_s
                   wall_s error_message""",
    "moves": "episode_id ply phase cops_before_json robber_before cops_after_json robber_after decision_s captured",
    "runs": """run_id schema_version created_at_utc git_commit code_sha256 config_sha256 master_seed python_version platform
               cpu_model ram_bytes gpu_model workers status""",
    "tasks": "task_id run_id graph_id task_type task_params_hash status attempt_count last_error updated_at_utc",
    "attempts": "task_id attempt_id started_at_utc finished_at_utc status wall_s peak_rss_bytes error_message",
}
FIELDS = {name: tuple(fields.split()) for name, fields in _FIELDS.items()} | FEATURE_FIELDS | DYNAMICS_FIELDS
# Early schema-1 runs predate the optional plan table.
OPTIONAL_TABLES = frozenset({"generation_plan", *FEATURE_FIELDS, *DYNAMICS_FIELDS})
KEYS = {
    "graphs": ("graph_id",), "graph_samples": ("sample_id",), "edges": ("graph_id", "source", "target"),
    "generation_plan": ("task_id",),
    "features": ("graph_id", "feature_version"), "exact_results": ("task_id",),
    "graph_labels": ("run_id", "graph_id", "label_version"), "policy_verification": ("verification_id",),
    "episodes": ("episode_id",), "moves": ("episode_id", "ply"), "runs": ("run_id",),
    "tasks": ("task_id",), "attempts": ("task_id", "attempt_id"),
} | FEATURE_KEYS | DYNAMICS_KEYS
