"""Command-line entry points for the complete CPU workflow."""

import argparse
import json
import sys
from pathlib import Path


def _parser():
    parser = argparse.ArgumentParser(prog="copsrobbers", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    work = {
        "experiment": "Run all stages, export CSV and analyze the experiment",
        "generate": "Generate or import graphs",
        "features": "Extract graph features",
        "solve": "Compute exact results and proved bounds",
        "verify-policies": "Check deterministic strategies against every robber response",
        "simulate": "Run episodes",
    }
    for name, description in work.items():
        stage = commands.add_parser(name, help=description)
        stage.add_argument("--run-dir", required=True, type=Path)
        if name in {"experiment", "generate"}:
            stage.add_argument("--config", type=Path)
        stage.add_argument("--resume", action="store_true", help="Continue the existing experiment")
        stage.add_argument("--force", action="store_true", help="Also retry completed tasks with the same configuration")
    for name, description in (
        ("validate", "Check public tables and trace consistency"),
        ("export", "Export CSV without recalculating the experiment"),
        ("replay", "Reproduce an episode and write its legal move trace"),
    ):
        command = commands.add_parser(name, help=description)
        command.add_argument("--run-dir", required=True, type=Path)
        if name == "export":
            command.add_argument("--output", required=True, type=Path)
        elif name == "replay":
            command.add_argument("--episode-id", required=True)
            command.add_argument("--output", type=Path)
    for name, description in (("analyze", "Analyze an existing CSV export"),
                              ("prepare-ml", "Build labeled ML tables and shared graph splits"),
                              ("train", "Train tabular or optional graph models")):
        command = commands.add_parser(name, help=description)
        command.add_argument("--data-dir", required=True, type=Path)
        command.add_argument("--output", required=True, type=Path)
        if name in {"train", "prepare-ml"}:
            command.add_argument("--config", required=True, type=Path)
    for name, description in (("pack-csv", "Split CSV files into verified gzip parts"),
                              ("restore-csv", "Restore ordinary CSV files from a verified bundle")):
        command = commands.add_parser(name, help=description)
        command.add_argument("--source", required=True, type=Path)
        command.add_argument("--output", required=True, type=Path)
        if name == "pack-csv":
            command.add_argument("--rows-per-part", type=int, default=100_000)
    selector = commands.add_parser("select-strategy", help="Evaluate and replay held-out choices among paired cop strategies")
    selector.add_argument("--run-dir", required=True, type=Path)
    selector.add_argument("--models-dir", required=True, type=Path)
    selector.add_argument("--output", required=True, type=Path)
    selector.add_argument("--protocol", choices=("iid", "ood", "ood_size", "ood_family"), default="iid")
    predict = commands.add_parser("predict", help="Predict on graph6 or edge-list inputs without the exact solver")
    predict.add_argument("--model", required=True, type=Path)
    predict.add_argument("--graphs-dir", required=True, type=Path, help="Graph file or directory of graphs")
    predict.add_argument("--simulation-data", type=Path, help="Independent probe export for models fitted with game observations")
    predict.add_argument("--output", required=True, type=Path)
    return parser


def _run(args):
    from copsrobbers.experiments.checkpoint import writer_lock
    from copsrobbers.experiments.runner import STAGES, open_run

    stages = STAGES if args.command == "experiment" else (args.command,)
    with open_run(args.run_dir, getattr(args, "config", None), resume=args.resume, force=args.force, steps=stages) as run:
        run.perform(stages)
        run_id = run.id
        failures = sum(row["status"] != "completed" for row in run.store.rows("tasks"))
    result = dict(run_id=run_id, csv=str(args.run_dir / "csv"), incomplete_tasks=failures)
    if args.command == "experiment":
        from copsrobbers.analysis.summary import analyze
        from copsrobbers.datasets.export import export

        with writer_lock(args.run_dir):
            output, report = args.run_dir / "data", args.run_dir / "report"
            result.update(export=export(args.run_dir, output), analysis=analyze(output, report))
    return result


def _read_run(args):
    from copsrobbers.experiments.checkpoint import writer_lock

    if not (args.run_dir / "csv").is_dir():
        raise ValueError(f"No run CSV in {args.run_dir}")
    with writer_lock(args.run_dir):
        if args.command == "validate":
            from copsrobbers.datasets.validate import validate

            return {name: len(rows) for name, rows in validate(args.run_dir / "csv").items()}
        if args.command == "export":
            from copsrobbers.datasets.export import export

            return export(args.run_dir, args.output)
        return _replay(args)


def _replay(args):
    from copsrobbers.datasets.schema import FIELDS
    from copsrobbers.datasets.validate import check_trace, load_table
    from copsrobbers.datasets.writer import write_rows
    from copsrobbers.experiments.config import load_config
    from copsrobbers.experiments.runner import code_hash, verify_runtime
    from copsrobbers.experiments.work import run_episode
    from copsrobbers.game.rules import Board
    from copsrobbers.game.state import State
    from copsrobbers.graphs.storage import read_graph_tables

    data = args.run_dir / "csv"
    episode = next((row for row in load_table(data, "episodes") if row["episode_id"] == args.episode_id), None)
    if episode is None or episode["initial_cops_json"] is None:
        raise ValueError("Episode is unknown or has no materialized start")
    graph = next(graph for key, graph in read_graph_tables(data) if key == episode["graph_id"])
    board = Board(graph)
    moves = [row for row in load_table(data, "moves") if row["episode_id"] == args.episode_id]
    if not moves and episode["plies_executed"]:
        versions = load_table(data, "runs")
        if versions[0]["code_sha256"] != code_hash():
            raise ValueError("This episode requires regenerating moves with the original package code")
        verify_runtime(args.run_dir)
        cfg = load_config(args.run_dir / "config.yaml")
        initial = State(tuple(json.loads(episode["initial_cops_json"])), episode["initial_robber"])
        outcome, moves = run_episode(
            board, dict(row=episode, simulation={**cfg["simulation"], "save_moves": True},
                        oracle_max_states=cfg["exact"]["max_states"]), initial=initial,
        )
        for field in ("outcome", "plies_executed", "cop_turns_executed", "cop_moves_total", "robber_moves_total"):
            if outcome[field] != episode[field]:
                raise ValueError(f"Replay differs from the stored episode in {field}")
    check_trace(board, episode, moves)
    output = args.output or args.run_dir / "replays" / f"{args.episode_id}.csv"
    write_rows(output, FIELDS["moves"], sorted(moves, key=lambda row: row["ply"]))
    return dict(episode_id=args.episode_id, outcome=episode["outcome"], plies=len(moves), trace=str(output))


def main(argv=None):
    args = _parser().parse_args(argv)
    try:
        if args.command in {"experiment", "generate", "features", "solve", "verify-policies", "simulate"}:
            result = _run(args)
        elif args.command in {"validate", "export", "replay"}:
            result = _read_run(args)
        elif args.command == "analyze":
            from copsrobbers.analysis.summary import analyze

            result = analyze(args.data_dir, args.output)
        elif args.command == "train":
            from copsrobbers.ml.train import train

            manifest = train(args.data_dir, args.config, args.output)
            result = dict(n_eligible=manifest["n_eligible"], protocols=manifest["protocols"])
            if "tasks" in manifest:
                result["tasks"] = manifest["tasks"]
            if "multitask" in manifest:
                result["multitask"] = manifest["multitask"]
        elif args.command == "prepare-ml":
            from copsrobbers.ml.extended import prepare_ml

            manifest = prepare_ml(args.data_dir, args.config, args.output)
            result = {key: manifest[key] for key in ("n_graphs", "n_eligible", "n_task_rows", "protocols", "targets")}
        elif args.command in {"pack-csv", "restore-csv"}:
            from copsrobbers.datasets.partitions import pack_csv, restore_csv

            result = (pack_csv(args.source, args.output, args.rows_per_part) if args.command == "pack-csv"
                      else restore_csv(args.source, args.output))
        elif args.command == "select-strategy":
            from copsrobbers.ml.selection import select_strategies

            result = select_strategies(args.run_dir, args.models_dir, args.output, args.protocol)
        else:
            from copsrobbers.ml.train import predict

            result = {"predictions": predict(args.model, args.graphs_dir, args.output, args.simulation_data)}
    except KeyboardInterrupt:
        print("Interrupted", file=sys.stderr)
        return 130
    except (ValueError, KeyError, TypeError, OSError) as exc:
        print(f"copsrobbers: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
