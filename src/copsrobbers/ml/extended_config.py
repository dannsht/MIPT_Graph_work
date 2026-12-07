"""Validate research targets and opt-in model grids."""

from copy import deepcopy
from math import isfinite

from copsrobbers.experiments.config import options as valid_options, positive, require
from copsrobbers.ml.extended_data import ABLATIONS, EXACT_TARGETS, STRATEGY_TARGETS, task_name
from copsrobbers.ml.models import MODEL_NAMES
from copsrobbers.strategies.cops import COP_POLICIES
from copsrobbers.strategies.placement import PLACEMENTS
from copsrobbers.strategies.robbers import ROBBER_POLICIES

GNN_DEFAULTS = dict(architectures=[], variants=["topology", "nodes", "global"], device="auto", epochs=20, batch_size=16,
                    hidden_dim=32, depth=3, dropout=0.1, learning_rate=0.005, patience=5, attention_heads=4, multitask=False)


def uses_extended(supplied):
    keys = {"targets", "models", "ablations", "ablation_model", "gnn", "native_shap", "probe"}
    return isinstance(supplied, dict) and (bool(keys.intersection(supplied))
                                         or supplied.get("target", "c_L") not in ("c", "c_L", "gap_lazy"))


def _target(spec):
    target = {"name": spec} if isinstance(spec, str) else deepcopy(spec)
    require(isinstance(target, dict) and isinstance(target.get("name"), str)
            and target["name"] in EXACT_TARGETS | STRATEGY_TARGETS, f"Invalid ML target: {spec}")
    name = target["name"]
    keys = {"name"}
    if name in {"capture_time", "capture_win"} | STRATEGY_TARGETS:
        require(target.get("mode") in ("ordinary", "lazy"), f"{name} requires ordinary or lazy mode")
        positive(target.get("k"), f"{name}.k")
        keys |= {"mode", "k"}
    if name in STRATEGY_TARGETS:
        valid_options([target.get("cop_policy")], COP_POLICIES, f"{name}.cop_policy")
        valid_options([target.get("robber_policy")], ROBBER_POLICIES, f"{name}.robber_policy")
        target.setdefault("design", "paired")
        target.setdefault("placement", "greedy_domination")
        target.setdefault("min_observations", 1)
        valid_options([target["design"]], {"paired", "end_to_end"}, f"{name}.design")
        valid_options([target["placement"]], PLACEMENTS, f"{name}.placement")
        positive(target.get("turn_limit"), f"{name}.turn_limit", 0)
        positive(target["min_observations"], f"{name}.min_observations")
        keys |= {"cop_policy", "robber_policy", "design", "placement", "turn_limit", "min_observations"}
    if name == "strategy_efficiency":
        target.setdefault("metric", "restricted_mean_capture_time")
        valid_options([target["metric"]], {"restricted_mean_capture_time", "conditional_capture_time"}, f"{name}.metric")
        keys.add("metric")
    require(set(target) <= keys, f"Unexpected fields for target {name}: {set(target) - keys}")
    return target


def _game_policy_signature(target):
    k = target["k"]
    cop = target["cop_policy"].removesuffix("_coordinate")
    if cop == "greedy_domination":
        cop = "greedy_coverage"
    if k == 1 and cop in {"guard_chase", "separator"}:
        cop = "greedy_distance"
    return k, cop, target["robber_policy"]


def extended_config(supplied):
    from copsrobbers.ml.train import DEFAULT_ML

    defaults = {**DEFAULT_ML, "targets": None, "models": ["dummy", "degree_baseline", "logistic", "decision_tree",
                                                          "random_forest", "hist_gradient"], "ablations": [],
                "ablation_model": "hist_gradient", "native_shap": False, "gnn": GNN_DEFAULTS, "probe": None}
    require(isinstance(supplied, dict) and set(supplied) <= set(defaults), "Unknown or invalid extended ML configuration")
    opts = deepcopy(defaults)
    opts.update(supplied)
    target = opts.pop("target")
    specs = [target] if opts["targets"] is None else opts["targets"]
    require(isinstance(specs, list) and specs, "targets must be a nonempty list")
    opts["targets"] = [_target(spec) for spec in specs]
    require(len({task_name(target) for target in opts["targets"]}) == len(opts["targets"]), "Duplicate ML targets")
    if opts["probe"] is not None:
        require(isinstance(opts["probe"], dict) and "name" not in opts["probe"], "Invalid ML observation probe")
        probe = _target({"name": "capture_probability", **opts["probe"]})
        probe.pop("name")
        require(probe["cop_policy"] != "optimal" and probe["placement"] != "optimal"
                and probe["robber_policy"] not in {"optimal_adversary", "fixed_policy_adversary"},
                "The observation probe must use heuristic policies and placement")
        for target in opts["targets"]:
            if target["name"] in STRATEGY_TARGETS:
                require(_game_policy_signature(target) != _game_policy_signature(probe),
                        "The observation probe cannot reuse equivalent policies with the target's cop count")
        opts["probe"] = probe
    valid_options(opts["protocols"], {"iid", "ood", "ood_size", "ood_family"}, "ML protocols")
    valid_options(opts["models"], MODEL_NAMES, "models", allow_empty=True)
    valid_options(opts["ablations"], ABLATIONS, "ablations", allow_empty=True)
    valid_options([opts["ablation_model"]], MODEL_NAMES - {"dummy", "degree_baseline"}, "ablation_model")
    require(type(opts["native_shap"]) is bool, "native_shap must be boolean")
    ratios = opts["fractions"]
    require(isinstance(ratios, list) and len(ratios) == 3 and all(type(v) in (float, int) and 0 < v < 1 for v in ratios)
            and abs(sum(ratios) - 1) < 1e-8, "fractions must contain three positive proportions summing to one")
    for key in ("seed", "verify_isomorphism_max_n", "permutation_repeats"):
        positive(opts[key], key, 0)
    for key in ("min_train_groups", "min_eval_groups", "min_class_groups", "tree_count", "boosting_iterations"):
        positive(opts[key], key)
    require(opts["rare_class_policy"] in {"reject", "train_only"}, "Invalid rare_class_policy")
    rules = opts["ood"]
    require(isinstance(rules, dict) and set(rules) <= set(DEFAULT_ML["ood"]), "Invalid OOD rules")
    opts["ood"] = {**DEFAULT_ML["ood"], **rules}
    for key in ("p_ranges", "alpha_ranges"):
        ranges = opts["ood"][key]
        require(isinstance(ranges, list), f"Invalid ood.{key}")
        for bounds in ranges:
            require(isinstance(bounds, list) and len(bounds) == 2
                    and all(type(v) in (float, int) and isfinite(v) for v in bounds) and bounds[0] <= bounds[1] <= 1
                    and (key != "p_ranges" or bounds[0] >= 0), f"Invalid ood.{key} bounds")
    require(isinstance(opts["ood"]["n"], list), "ood.n must be a list")
    for order in opts["ood"]["n"]:
        positive(order, "ood.n")
    require(isinstance(opts["ood"]["families"], list) and all(isinstance(v, str) for v in opts["ood"]["families"]),
            "ood.families must contain graph family names")
    gnn = opts["gnn"]
    require(isinstance(gnn, dict) and set(gnn) <= set(GNN_DEFAULTS), "Invalid GNN options")
    opts["gnn"] = gnn = {**GNN_DEFAULTS, **gnn}
    valid_options(gnn["architectures"], {"gcn", "gat", "gin", "graphsage", "sage", "transformer"},
                  "GNN architectures", allow_empty=True)
    gnn["architectures"] = ["graphsage" if name == "sage" else name for name in gnn["architectures"]]
    require(len(set(gnn["architectures"])) == len(gnn["architectures"]), "Duplicate GNN architectures")
    valid_options(gnn["variants"], {"topology", "nodes", "global"}, "GNN variants")
    valid_options([gnn["device"]], {"auto", "cpu", "cuda"}, "GNN device")
    for key in ("epochs", "batch_size", "hidden_dim", "depth", "patience", "attention_heads"):
        positive(gnn[key], f"gnn.{key}")
    require("transformer" not in gnn["architectures"] or gnn["hidden_dim"] % gnn["attention_heads"] == 0,
            "GNN transformer hidden_dim must be divisible by attention_heads")
    require(type(gnn["dropout"]) in (int, float) and 0 <= gnn["dropout"] < 1, "Invalid GNN dropout")
    require(type(gnn["learning_rate"]) in (int, float) and isfinite(gnn["learning_rate"]) and gnn["learning_rate"] > 0,
            "Invalid GNN learning rate")
    require(type(gnn["multitask"]) is bool, "gnn.multitask must be boolean")
    if gnn["multitask"]:
        require(gnn["architectures"] and {"c", "c_L", "gamma"} <= {target["name"] for target in opts["targets"]},
                "gnn.multitask requires a GNN architecture and independent c, c_L and gamma targets")
    require(opts["models"] or opts["ablations"] or gnn["architectures"], "Select at least one model or ablation")
    return opts
