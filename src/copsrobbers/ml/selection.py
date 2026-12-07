"""Evaluate held-out policy choices with graphed, paired, reproducible replays."""

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory
from time import perf_counter

from copsrobbers.analysis.statistics import GAME_OUTCOMES
from copsrobbers.datasets.schema import FIELDS
from copsrobbers.datasets.validate import check_trace, load_table, unique
from copsrobbers.datasets.writer import write_rows
from copsrobbers.experiments.config import load_config, require
from copsrobbers.experiments.runner import code_hash, verify_runtime
from copsrobbers.experiments.work import run_episode
from copsrobbers.game.rules import Board
from copsrobbers.game.state import State
from copsrobbers.graphs.storage import read_graph_tables
from copsrobbers.identity import digest, seed
from copsrobbers.ml.extended_data import SPLIT_FIELDS, task_name

METHODS = ("ml", "best_fixed_train", "random", "retrospective_oracle")
CONTEXT = ("mode", "k", "robber_policy", "design", "placement", "turn_limit")
EPISODE_CONTEXT = ("mode", "k", "robber_policy_id", "design", "placement_policy_id", "turn_limit")
PAIRED_FIELDS = ("graph_id", "sample_id", "repeat_id", "initial_cops_json", "initial_robber", "placement_seed",
                 "cop_seed", "robber_seed", "simulation_seed")
DECISION_FIELDS = (*CONTEXT, "graph_id", "method", "cop_policy_id", "episode_id", "pair_id", "outcome",
                   "predicted_restricted_turns", "capture_time_cop_turns", "restricted_turns", "captured",
                   "mean_cop_decision_s", "replayed")
SUMMARY_FIELDS = (*CONTEXT, "method", "graphs", "episodes", "captured", "capture_fraction_per_graph",
                  "mean_restricted_turns_per_graph", "mean_cop_decision_s_per_graph", "replayed_episodes")


def _file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _restricted(row):
    value = row["capture_time_cop_turns"]
    return row["turn_limit"] if value is None else value


def _selection_inputs(run, models, protocol):
    manifest = json.loads((models / "training_manifest.json").read_text(encoding="utf-8"))
    for name in ("episodes.csv", "graph_dataset.csv", "graphs.csv", "edges.csv", "config.yaml"):
        require(manifest["dataset_files"].get(name) == _file_sha(run / "data" / name),
                f"The training dataset disagrees with the experiment export for {name}")
    info = manifest["protocols"].get(protocol, {})
    require(info.get("split_id") is not None, f"No fitted ML split for protocol {protocol}")
    split_id = info["split_id"]
    split_rows = [row for row in load_table(models, "ml_splits", SPLIT_FIELDS) if row["protocol"] == protocol]
    partitions = {key[0]: row["split"] for key, row in unique(split_rows, "graph_id").items()}
    group_assignment = {}
    random_seed = manifest["config"]["seed"]
    for row in split_rows:
        require(row["split_id"] == split_id and int(row["seed"]) == random_seed, "Inconsistent published ML split")
        require(group_assignment.setdefault(row["group_id"], row["split"]) == row["split"], "A graph group spans partitions")
    require(split_id == digest("shared_ml_split", protocol, random_seed, sorted(group_assignment.items())),
            "The published split no longer matches the training manifest")
    candidates = defaultdict(set)
    tasks = {}
    for target in manifest["config"]["targets"]:
        if (target["name"] != "strategy_efficiency" or target["metric"] != "restricted_mean_capture_time"
                or target["design"] != "paired"):
            continue
        task = task_name(target)
        fitted = manifest["tasks"].get(task, {}).get(protocol, {})
        if fitted.get("status") != "trained":
            continue
        context = tuple(target[key] for key in CONTEXT)
        policy = target["cop_policy"]
        require(policy not in candidates[context], "Duplicate policy target for the same selection context")
        candidates[context].add(policy)
        tasks[task] = context, policy, fitted["model_id"]
    candidates = {context: policies for context, policies in candidates.items() if len(policies) > 1}
    require(bool(candidates), "Selection requires two trained, paired restricted-mean targets per context")
    predictions = defaultdict(dict)
    for row in load_table(models, "ml_predictions"):
        task = tasks.get(row["task_id"])
        if task is None or row["split"] != "test":
            continue
        context, policy, model_id = task
        if context not in candidates or row["model_id"] != model_id:
            continue
        graph = row["graph_id"]
        require(partitions.get(graph) == "test" and row["split_id"] == split_id, "Prediction is outside the held-out split")
        require(tuple(row[key] for key in CONTEXT) == context and row["cop_policy"] == policy,
                "Prediction context disagrees with its trained target")
        slot = predictions[graph, context]
        require(policy not in slot and 0 <= row["y_pred"] <= context[-1], "Duplicate or invalid held-out policy prediction")
        slot[policy] = row["y_pred"]
    return manifest, candidates, partitions, predictions


def _replicates(rows, candidates):
    slots = defaultdict(dict)
    incomplete = defaultdict(int)
    unpaired_technical = defaultdict(int)
    for row in rows:
        context = tuple(row[key] for key in EPISODE_CONTEXT)
        policy = row["cop_policy_id"]
        if policy not in candidates.get(context, ()):
            continue
        pair_id = row["pair_id"]
        if pair_id is None:
            require(row["outcome"] not in GAME_OUTCOMES, "A completed game has no paired repeat identifier")
            unpaired_technical[context] += 1
            continue
        key = row["graph_id"], context, pair_id
        require(policy not in slots[key], "Candidate episodes need unique paired repeat identifiers")
        slots[key][policy] = row
    result = defaultdict(list)
    for (graph, context, pair_id), slot in sorted(slots.items()):
        if slot.keys() != candidates[context] or any(row["outcome"] not in GAME_OUTCOMES for row in slot.values()):
            incomplete[context] += 1
            continue
        require(len({tuple(row[field] for field in PAIRED_FIELDS) for row in slot.values()}) == 1,
                f"Candidates in {pair_id} do not use the same starting state and seeds")
        result[graph, context].append(slot)
    return result, incomplete, unpaired_technical


def _fixed_policy(repeats, candidates, partitions):
    averages = defaultdict(list)
    for (graph, context), slots in repeats.items():
        if partitions[graph] == "train":
            for policy in candidates[context]:
                averages[context, policy].append(fmean(_restricted(slot[policy]) for slot in slots))
    fixed = {}
    for context, policies in candidates.items():
        if all(averages[context, policy] for policy in policies):
            fixed[context] = min(policies, key=lambda policy: (fmean(averages[context, policy]), policy))
    return fixed


def _replay(board, episode, config):
    initial = State(tuple(json.loads(episode["initial_cops_json"])), episode["initial_robber"])
    deadline = perf_counter() + config["simulation"]["timeout_s"]

    def check():
        if perf_counter() > deadline:
            raise ValueError(f"Replay exceeded the configured time limit for {episode['episode_id']}")

    args = dict(row=episode, simulation={**config["simulation"], "save_moves": True},
                oracle_max_states=config["exact"]["max_states"])
    replayed, moves = run_episode(board, args, check, initial=initial)
    values = ("outcome", "capture_time_cop_turns", "plies_executed", "cop_turns_executed", "cop_moves_total",
              "robber_moves_total", "cop_decisions", "robber_decisions", "pair_id")
    require(all(replayed[key] == episode[key] for key in values), f"Replay changed episode {episode['episode_id']}")
    check_trace(board, replayed, moves)
    return replayed, moves


def _summary(decisions):
    groups = defaultdict(lambda: defaultdict(list))
    for row in decisions:
        context = tuple(row[key] for key in CONTEXT)
        groups[context, row["method"]][row["graph_id"]].append(row)
    for (context, method), graphs in sorted(groups.items()):
        rows = [row for cluster in graphs.values() for row in cluster]
        per_graph_time = []
        for cluster in graphs.values():
            values = [row["mean_cop_decision_s"] for row in cluster if row["mean_cop_decision_s"] is not None]
            if values:
                per_graph_time.append(fmean(values))
        yield dict(zip(CONTEXT, context), method=method, graphs=len(graphs), episodes=len(rows),
                   captured=sum(row["captured"] for row in rows),
                   capture_fraction_per_graph=fmean(fmean(row["captured"] for row in cluster) for cluster in graphs.values()),
                   mean_restricted_turns_per_graph=fmean(fmean(row["restricted_turns"] for row in cluster)
                                                        for cluster in graphs.values()),
                   mean_cop_decision_s_per_graph=fmean(per_graph_time) if per_graph_time else None,
                   replayed_episodes=sum(row["replayed"] for row in rows))


def select_strategies(run, models, output, protocol="iid"):
    run, models, output = (Path(path).resolve() for path in (run, models, output))
    require(not output.exists(), f"Choose a new selection output directory: {output}")
    config = load_config(run / "config.yaml")
    versions = load_table(run / "csv", "runs")
    require(len(versions) == 1 and versions[0]["code_sha256"] == code_hash(),
            "Run strategy selection with the original simulation source snapshot")
    verify_runtime(run)
    manifest, candidates, partitions, predictions = _selection_inputs(run, models, protocol)
    export = unique(load_table(run / "data", "episodes"), "episode_id")
    original_rows = load_table(run / "csv", "episodes")
    require(export == unique(original_rows, "episode_id"), "The episode export disagrees with the original run")
    rows = [row for row in original_rows if row["graph_id"] in partitions]
    repeats, incomplete, unpaired_technical = _replicates(rows, candidates)
    fixed = _fixed_policy(repeats, candidates, partitions)
    source_graphs = dict(read_graph_tables(run / "csv"))
    decisions, traces, replayed = [], [], {}
    missing = defaultdict(int)
    for (graph, context), slots in sorted(repeats.items()):
        if partitions[graph] != "test":
            continue
        choices = predictions.get((graph, context), {})
        policies = candidates[context]
        if choices.keys() != policies or context not in fixed:
            missing[context] += 1
            continue
        chosen = {
            "ml": min(policies, key=lambda policy: (choices[policy], policy)),
            "best_fixed_train": fixed[context],
            "random": random.Random(seed(manifest["config"]["seed"], "selector_random", graph, context)).choice(sorted(policies)),
            "retrospective_oracle": min(policies, key=lambda policy: (fmean(_restricted(slot[policy]) for slot in slots), policy)),
        }
        board = Board(source_graphs[graph], config["simulation"]["distance_cache"])
        for method in METHODS:
            policy = chosen[method]
            for slot in slots:
                episode = slot[policy]
                episode_id = episode["episode_id"]
                if episode_id not in replayed:
                    replayed[episode_id], moves = _replay(board, episode, config)
                    traces.extend(moves)
                actual = replayed[episode_id]
                count = actual["cop_decisions"]
                decisions.append(dict(zip(CONTEXT, context), graph_id=graph, method=method, cop_policy_id=policy,
                                      episode_id=episode_id, pair_id=actual["pair_id"], outcome=actual["outcome"],
                                      predicted_restricted_turns=choices[policy], capture_time_cop_turns=actual["capture_time_cop_turns"],
                                      restricted_turns=_restricted(actual), captured=actual["outcome"] == "captured",
                                      mean_cop_decision_s=actual["cop_decision_total_s"] / count if count else None, replayed=True))
    require(bool(decisions), "No comparable held-out graphs with complete paired repeats and trained models")
    comparison = list(_summary(decisions))
    provenance = dict(
        simulation_code_sha256=versions[0]["code_sha256"], training_code_sha256=manifest["code_sha256"],
        dataset_version=manifest["dataset_version"], split_id=manifest["protocols"][protocol]["split_id"],
        splits_sha256=_file_sha(models / "ml_splits.csv"), predictions_sha256=_file_sha(models / "ml_predictions.csv"),
        optimization_target="restricted_mean_capture_time", protocol=protocol, replayed_unique_episodes=len(replayed),
        contexts=[dict(zip(CONTEXT, context), best_fixed_train=fixed.get(context), candidates=sorted(policies),
                       incomplete_pairs=incomplete[context], technical_episodes_without_pair_id=unpaired_technical[context],
                       held_out_graphs_without_complete_predictions=missing[context])
                  for context, policies in sorted(candidates.items())],
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".strategy-selection-", dir=output.parent) as temp:
        pending = Path(temp) / "results"
        write_rows(pending / "decisions.csv", DECISION_FIELDS, decisions)
        write_rows(pending / "comparison.csv", SUMMARY_FIELDS, comparison)
        write_rows(pending / "replayed_moves.csv", FIELDS["moves"], traces)
        (pending / "provenance.json").write_text(json.dumps(provenance, indent=2, ensure_ascii=False), encoding="utf-8")
        pending.rename(output)
    return dict(graphs=len({row["graph_id"] for row in decisions}), decisions=len(decisions), comparison_rows=len(comparison),
                replayed_unique_episodes=len(replayed))
