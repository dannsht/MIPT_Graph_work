"""Strict, small YAML contract for reproducible experiments."""

import math
from copy import deepcopy
from pathlib import Path

import yaml

from copsrobbers.game.state import Mode
from copsrobbers.graphs.generate import ALPHA_FORMULAS, erdos_grid, validate_case
from copsrobbers.strategies.cops import COP_POLICIES, DETERMINISTIC
from copsrobbers.strategies.placement import PLACEMENTS, ROBBER_STARTS
from copsrobbers.strategies.robbers import ROBBER_POLICIES

DEFAULTS = {
    "master_seed": 42,
    "graphs": dict(family="erdos_renyi", n=[], p=[], alphas=[], repeats=1, condition_on_connected=True,
                   alpha_mode="legacy_expected_degree_v1", max_generation_attempts=500, references=[], families=[],
                   imports=[], canonical_max_n=6, graph6_max_n=128,
                   timeout_s=60, memory_limit_bytes=536_870_912),
    "features": dict(exact_distances_max_n=128, distance_samples=16, triangles=True, timeout_s=30,
                     memory_limit_bytes=536_870_912, legacy=True, groups=[], node_features=False,
                     basic=dict(timeout_s=30, memory_limit_bytes=536_870_912),
                     structural=dict(timeout_s=45, memory_limit_bytes=536_870_912, distance_max_n=256,
                                     distance_samples=32, centrality_max_n=256, local_efficiency_max_n=128,
                                     connectivity_max_n=100, spectral_dense_max_n=128, girth_max_n=256,
                                     topology_max_n=2048),
                     expansion=dict(timeout_s=30, memory_limit_bytes=536_870_912, radii=[1, 2, 3, 4, 5],
                                    sample_size=128, cover_percent=[25, 50, 75, 90, 100]),
                     coverage=dict(timeout_s=30, memory_limit_bytes=536_870_912, k=[1, 2, 3, 5],
                                   pair_samples=1024, pair_exact_max_n=128),
                     expensive=dict(timeout_s=15, memory_limit_bytes=536_870_912, exact_max_n=22,
                                    cycle_max_n=32, graphlet_max_n=20, treewidth_max_n=128,
                                    induced_lengths=[3, 4, 5, 6])),
    "exact": dict(enabled=True, modes=["ordinary", "lazy"], max_k=3, compute_domination=True, compute_capture_time=True,
                  common_k=[], extra_common_k=[], timeout_s=120, max_states=2_000_000,
                  memory_limit_bytes=1_073_741_824, ordinary_win_backend="sequential_win", benchmark_win=False),
    "verification": dict(enabled=True, n_max=12, k=[1, 2, 3], cop_policies=[], scopes=["fixed"],
                         candidate_placements={}, timeout_s=30, max_states=150_000, memory_limit_bytes=536_870_912),
    "simulation": dict(modes=["ordinary", "lazy"], k=[1, 2, 3],
                       cop_policies=["greedy_distance", "greedy_coverage", "safe_space", "guard_chase", "random_legal"],
                       robber_policies=["safe_random", "max_min_distance", "max_escape_options"],
                       placement_policies=["greedy_domination", "random"], common_placement="greedy_domination",
                       end_to_end_placements={}, design=["paired", "end_to_end"], fixed_starts={}, fixed_robber=None,
                       robber_start="safe_random", repeats=5, turn_limit=100, save_moves=False,
                       timeout_s=15, joint_move_limit=100_000, guard_vertex=None, oracle_max_n=12,
                       distance_cache=16, memory_limit_bytes=536_870_912, fixed_oracle_max_states=150_000,
                       minimax_depth=3, minimax_nodes=2_000, matching_targets=8,
                       dynamics=dict(enabled=False, save_steps=False, radii=[1, 2, 3, 4, 5]),
                       k_protocols=["configured"], above_minimum_offsets=[1],
                       sample_selection=dict(max_graphs_per_stratum=0, density_bins=[0.25, 0.5, 0.75])),
    "resources": dict(workers=2, max_total_wall_s=3600, total_memory_limit_bytes=2_147_483_648,
                      checkpoint_batch=128),
}


class UniqueLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        self.flatten_mapping(node)
        result = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in result:
                raise ValueError(f"Duplicate YAML key: {key}")
            result[key] = self.construct_object(value_node, deep=deep)
        return result


def load_yaml(path):
    return yaml.load(Path(path).read_text(encoding="utf-8-sig"), Loader=UniqueLoader)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def positive(value, name, minimum=1):
    require(type(value) is int and value >= minimum, f"{name} must be an integer >= {minimum}")


def seconds(value, name):
    require(type(value) in (float, int) and math.isfinite(value) and value > 0, f"{name} must be positive")


def options(values, legal, name, allow_empty=False):
    require(isinstance(values, list) and (values or allow_empty), f"{name} must be a list")
    require(all(isinstance(value, str) and value in legal for value in values), f"Invalid {name}: {values}")
    require(len(set(values)) == len(values), f"Duplicate entries in {name}")


def integers(values, name, minimum=1):
    require(isinstance(values, list), f"{name} must be a list")
    for value in values:
        positive(value, name, minimum)
    require(len(set(values)) == len(values), f"Duplicate entries in {name}")


def _update_config(defaults, supplied):
    require(isinstance(supplied, dict) and set(supplied) <= set(defaults),
            f"Invalid configuration keys: {set(supplied) - set(defaults) if isinstance(supplied, dict) else supplied}")
    result = deepcopy(defaults)
    for key, value in supplied.items():
        if isinstance(defaults[key], dict) and defaults[key]:
            result[key] = _update_config(defaults[key], value)
        else:
            require(type(value) is type(defaults[key]) or defaults[key] is None
                    or (key.endswith("_s") and type(value) in (int, float)), f"Invalid type for {key}")
            result[key] = value
    return result


def load_config(path):
    cfg = _update_config(DEFAULTS, load_yaml(path))
    graphs, feat, exact, verify, sim, resources = (
        cfg[key] for key in ("graphs", "features", "exact", "verification", "simulation", "resources")
    )
    positive(cfg["master_seed"], "master_seed", 0)
    require(graphs["family"] == "erdos_renyi", "The graphs.n/p/alphas sampling grid must use erdos_renyi")
    options([graphs["alpha_mode"]], ALPHA_FORMULAS, "graphs.alpha_mode")
    integers(graphs["n"], "graphs.n")
    require(all(type(v) in (float, int) and 0 <= v <= 1 for v in graphs["p"]), "Invalid graphs.p")
    alphas = graphs["alphas"]
    legacy_alpha = graphs["alpha_mode"] == "legacy_expected_degree_v1"
    require(all(type(v) in (float, int) and math.isfinite(v) and (0 < v < 1 if legacy_alpha else v <= 1)
                for v in alphas), "Invalid graphs.alphas")
    for key in ("p", "alphas"):
        require(len(set(graphs[key])) == len(graphs[key]), f"Duplicate graphs.{key}")
    list(erdos_grid(graphs))
    require(bool(graphs["n"] and (graphs["p"] or alphas) or graphs["references"] or graphs["families"] or graphs["imports"]),
            "Configure at least one graph source")
    for key in ("repeats", "max_generation_attempts"):
        positive(graphs[key], key)
    for key in ("canonical_max_n", "graph6_max_n"):
        positive(graphs[key], key, 0)
    require(graphs["canonical_max_n"] <= 8, "Canonical enumeration supports n <= 8")
    for ref in graphs["references"]:
        validate_case(ref, positive, require)
    for case in graphs["families"]:
        validate_case(case, positive, require, repeated=True)
    options(feat["groups"], {"basic", "structural", "expansion", "coverage", "expensive"},
            "features.groups", allow_empty=True)
    for group in ("basic", "structural", "expansion", "coverage", "expensive"):
        seconds(feat[group]["timeout_s"], f"features.{group}.timeout_s")
        positive(feat[group]["memory_limit_bytes"], f"features.{group}.memory_limit_bytes")
        for key, value in feat[group].items():
            if key.endswith("_max_n") or key in {"sample_size", "distance_samples", "pair_samples"}:
                positive(value, f"features.{group}.{key}", 0 if key != "pair_samples" else 1)
    for group, key, minimum, maximum in (("expansion", "radii", 1, None), ("expansion", "cover_percent", 1, 100),
                                          ("coverage", "k", 1, None), ("expensive", "induced_lengths", 3, 6)):
        integers(feat[group][key], f"features.{group}.{key}", minimum)
        require(maximum is None or all(v <= maximum for v in feat[group][key]), f"Invalid features.{group}.{key}")
    for item in graphs["imports"]:
        require(isinstance(item, dict) and set(item) <= {"path", "n"} and isinstance(item.get("path"), str),
                "Each import needs path and may specify n")
        if "n" in item:
            positive(item["n"], "import.n")
    options(exact["modes"], Mode, "exact.modes", allow_empty=True)
    options(sim["modes"], Mode, "simulation.modes", allow_empty=True)
    options(sim["cop_policies"], COP_POLICIES, "simulation.cop_policies", allow_empty=True)
    options(sim["robber_policies"], ROBBER_POLICIES, "simulation.robber_policies", allow_empty=True)
    require("fixed_policy_adversary" not in sim["robber_policies"] or bool(DETERMINISTIC.intersection(sim["cop_policies"])),
            "The fixed policy adversary requires at least one deterministic cop policy")
    options(sim["placement_policies"], PLACEMENTS, "simulation.placement_policies", allow_empty=True)
    options([sim["common_placement"]], PLACEMENTS, "simulation.common_placement")
    require(sim["common_placement"] != "optimal" and sim["robber_start"] != "hardest",
            "Paired simulations require a mode-independent placement and robber start")
    options([sim["robber_start"]], ROBBER_STARTS, "simulation.robber_start")
    options(sim["design"], {"paired", "end_to_end"}, "simulation.design", allow_empty=True)
    options(sim["k_protocols"], {"configured", "minimum", "above_minimum"}, "simulation.k_protocols")
    integers(sim["above_minimum_offsets"], "simulation.above_minimum_offsets")
    integers(sim["dynamics"]["radii"], "simulation.dynamics.radii", 0)
    require(sim["minimax_depth"] <= 32, "simulation.minimax_depth must be <= 32")
    selection = sim["sample_selection"]
    positive(selection["max_graphs_per_stratum"], "simulation.sample_selection.max_graphs_per_stratum", 0)
    bins = selection["density_bins"]
    require(all(type(value) in (float, int) and 0 < value < 1 for value in bins)
            and bins == sorted(set(bins)), "Density bins must be strictly increasing in (0,1)")
    for policy, placement in sim["end_to_end_placements"].items():
        options([policy], COP_POLICIES, "end_to_end policy")
        options([placement], PLACEMENTS, "end_to_end placement")
    options(verify["cop_policies"], DETERMINISTIC - {"optimal"}, "verification.cop_policies", allow_empty=True)
    options(verify["scopes"], {"fixed", "candidate_set", "all"}, "verification.scopes")
    options([exact["ordinary_win_backend"]], {"reference", "sequential_win"}, "ordinary_win_backend")
    for section, key, minimum in (
        (exact, "max_k", 1), (exact, "max_states", 1),
        (verify, "n_max", 0), (verify, "max_states", 1), (sim, "repeats", 1), (sim, "turn_limit", 0),
        (sim, "joint_move_limit", 1), (sim, "oracle_max_n", 0), (sim, "distance_cache", 0),
        (sim, "fixed_oracle_max_states", 1), (sim, "minimax_depth", 1), (sim, "minimax_nodes", 1),
        (sim, "matching_targets", 1),
        (feat, "exact_distances_max_n", 0), (feat, "distance_samples", 0), (resources, "workers", 1),
        (resources, "total_memory_limit_bytes", 1), (resources, "checkpoint_batch", 1),
    ):
        positive(section[key], key, minimum)
    for section in (graphs, feat, exact, verify, sim):
        positive(section["memory_limit_bytes"], "memory_limit_bytes")
    for key in ("fixed_robber", "guard_vertex"):
        if sim[key] is not None:
            positive(sim[key], key, 0)
    require(sim["robber_start"] != "fixed" or sim["fixed_robber"] is not None, "Fixed robber start needs fixed_robber")
    for section, key in ((graphs, "timeout_s"), (feat, "timeout_s"), (exact, "timeout_s"), (verify, "timeout_s"),
                         (sim, "timeout_s"), (resources, "max_total_wall_s")):
        seconds(section[key], key)
    for section, key in ((exact, "common_k"), (exact, "extra_common_k"), (verify, "k"), (sim, "k")):
        integers(section[key], key)
    for mapping, many in ((sim["fixed_starts"], False), (verify["candidate_placements"], True)):
        for k, positions in mapping.items():
            require(isinstance(k, (int, str)) and str(k).isdigit() and int(k) >= 1, f"Invalid placement k: {k}")
            candidates = positions if many else [positions]
            require(isinstance(candidates, list) and candidates, f"No placements for k={k}")
            for candidate in candidates:
                require(isinstance(candidate, list) and len(candidate) == int(k), f"Expected {k} positions")
                for vertex in candidate:
                    positive(vertex, "placement vertex", 0)
    for mapping in (sim["fixed_starts"], verify["candidate_placements"]):
        require(len({str(k) for k in mapping}) == len(mapping), "Duplicate placement k")
    sim["fixed_starts"] = {str(k): positions for k, positions in sim["fixed_starts"].items()}
    verify["candidate_placements"] = {str(k): positions for k, positions in verify["candidate_placements"].items()}
    if "fixed" in sim["placement_policies"] or "fixed" in sim["end_to_end_placements"].values() or sim["common_placement"] == "fixed":
        require(all(str(k) in sim["fixed_starts"] for k in set(sim["k"]) | set(verify["k"] if verify["enabled"] else ())),
                "Fixed placement needs a fixed_starts entry for each configured k")
    return cfg
