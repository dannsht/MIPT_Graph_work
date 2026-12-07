"""Pure task entry points. Workers return rows to the sole checkpoint writer."""

import random
from itertools import product
from math import inf
from time import monotonic, perf_counter

from copsrobbers.experiments.budget import Limit
from copsrobbers.game.dynamics import Dynamics
from copsrobbers.game.rules import Board
from copsrobbers.game.simulator import simulate
from copsrobbers.game.state import Mode, State, cop_turns
from copsrobbers.graphs.generate import generate_sample
from copsrobbers.graphs.storage import edge_pairs, identify, read_import
from copsrobbers.identity import digest, json_text, seed
from copsrobbers.solvers import domination, reference, sequential
from copsrobbers.strategies.cops import CopPolicy
from copsrobbers.strategies.placement import choose_robber_start, choose_start
from copsrobbers.strategies.robbers import RobberPolicy
from copsrobbers.strategies.verify import VerificationStateLimit, fixed_policy_response, verify


def execute(job, check):
    args = job.payload
    if job.kind == "generate":
        return _generate(args, check)
    extracts_features = job.kind in {"features", "feature_group"}
    board = Board(job.graph, args.get("distance_cache", 16), require_connected=not extracts_features)
    if job.kind == "features":
        from copsrobbers.graphs.features import extract

        return {"features": [{**args["row"], **extract(board, args["features"], args["row"]["feature_seed"], check)}]}
    if job.kind == "feature_group":
        from copsrobbers.graphs.feature_work import materialize

        return materialize(board, args, check)
    if job.kind == "exact":
        return {"exact_results": [_solve(board, args, check)]}
    if job.kind == "verify":
        return {"policy_verification": [_verify(board, args, check)]}
    if job.kind == "simulate":
        options = args["simulation"]["dynamics"]
        dynamics = Dynamics(board, options["radii"], options["save_steps"], check) if (
            options["enabled"] or options["save_steps"]) else None
        episode, moves = run_episode(board, args, check, dynamics=dynamics)
        rows = {"episodes": [episode], "moves": moves}
        if dynamics is not None:
            episode_id = episode["episode_id"]
            rows["episode_dynamics"] = [dict(episode_id=episode_id, dynamics_version="1",
                                             dynamics_params_hash=digest(options), **dynamics.finish(episode))]
            rows["episode_steps"] = [dict(episode_id=episode_id, **step) for step in dynamics.steps]
        if args.get("episode_context"):
            rows["episode_context"] = [dict(episode_id=episode["episode_id"], **args["episode_context"])]
        return rows
    raise ValueError(f"Unknown job kind: {job.kind}")


def _generate(args, check):
    meta = args["row"]
    profile = args["graphs"]
    tables = {"graph_samples": [], "graphs": [], "edges": []}
    if "source" in args:
        graphs = ((label, graph, 1) for label, graph in read_import(args["source"], args["spec"].get("n")))
    else:
        graph, attempts = generate_sample(args["spec"], meta["graph_seed"], profile["max_generation_attempts"], check)
        graphs = [(None, graph, attempts)]
    for label, graph, attempts in graphs:
        check()
        row = dict(meta)
        if label is not None:
            row.update(sample_id=digest(meta["sample_id"], label), n_requested=len(graph),
                       graph_seed=None, generation_params_json=json_text({**args["spec"], "member": label}))
        row.update(attempt_count=attempts, rejected_count=attempts - int(graph is not None))
        if graph is None:
            row.update(sample_status="generation_failed")
        else:
            identity = identify(graph, profile["canonical_max_n"], profile["graph6_max_n"])
            key = identity["graph_id"]
            tables["graphs"].append(dict(schema_version=meta["schema_version"], **identity))
            tables["edges"].extend(dict(graph_id=key, source=u, target=v) for u, v in edge_pairs(graph))
            row.update(graph_id=key, sample_status="accepted")
        tables["graph_samples"].append(row)
    if not tables["graph_samples"]:
        raise ValueError("The import contains no graphs")
    return tables


def _solve(board, args, check):
    row = dict(args["row"])
    row["status"] = "completed"
    solver, k = row["solver_id"], row["k"]
    if row["objective"] == "domination":
        if solver == "domination_greedy":
            lower, chosen = domination.bounds(board)
        else:
            chosen = domination.exact_set(board, args["lower_bound"], tuple(args["dominating"]), check)
            lower = len(chosen)
        row.update(domination_value=lower if lower == len(chosen) else None, lower_bound=lower,
                   upper_bound=len(chosen), dominating_set_json=json_text(chosen),
                   result_status="exact" if lower == len(chosen) else "bounded")
        return row
    mode = Mode(row["mode"])
    wants_time = row["objective"] == "capture_time"
    turns = plies = cop_moves = None
    if solver == "domination_certificate":
        if k >= board.n:
            start = tuple(board.vertices) + (0,) * (k - board.n)
            witness = 0
        else:
            chosen = tuple(args["dominating"])
            start = chosen + (chosen[0],) * (k - len(chosen))
            witness = 1
        win, states, edges = True, 0, 0
        if wants_time:
            turns = plies = cop_moves = witness
    elif solver == sequential.SOLVER_ID:
        win, start, states, edges = sequential.solve_win(board, k, check)
    else:
        solution = reference.solve(board, k, mode, check)
        win, start = solution.is_k_copwin, solution.optimal_start
        states, edges = solution.states_processed, solution.edges_processed
        if wants_time and win:
            turns, plies = solution.capture_time_cop_turns, solution.optimal_plies
            cop_moves = _witness_moves(solution, check)
    row.update(result_status="copwin" if win else "not_copwin", is_k_copwin=win,
               capture_time_cop_turns=turns, capture_time_plies=plies, optimal_witness_cop_moves=cop_moves,
               optimal_start_json=json_text(start) if start is not None else None,
               states_processed=states, edges_processed=edges)
    return row


def _witness_moves(solution, check):
    board, start = solution.board, solution.optimal_start
    robber = max(board.vertices, key=lambda vertex: solution.rank(State(start, vertex)))
    state, moves = State(start, robber), 0
    while not state.captured:
        check()
        cops = solution.choose_cops(state.cops, state.robber)
        moves += sum(u != v for u, v in zip(state.cops, cops))
        state = board.advance(state, cops, solution.mode)
        if not state.captured:
            robber = solution.choose_robber(state.cops, state.robber)
            state = board.advance(state, robber, solution.mode)
    return moves


def _verify(board, args, check):
    row, options, sim = dict(args["row"]), args["verification"], args["simulation"]
    comparison_deadline = monotonic() + 0.8 * options["timeout_s"]
    k, placement, scope = row["k"], row["placement_policy_id"], row["placement_scope"]
    mode = Mode(row["mode"])
    optimum = None
    states = reference.state_count(board.n, k)
    if placement == "optimal":
        if states > args["comparison_max_states"]:
            raise Limit("state_limit", "Exact placement oracle exceeds the verification budget")
        optimum = reference.solve(board, k, mode, check)
    if scope == "all":
        if board.n ** (k + 1) > options["max_states"]:
            raise Limit("state_limit", "All-placement verification exceeds the configured root limit")
        starts = list(product(board.vertices, repeat=k))
    elif scope == "candidate_set":
        candidates = options["candidate_placements"].get(str(k))
        starts = list(dict.fromkeys(tuple(cops) for cops in candidates)) if candidates is not None else [
            choose_start(board, k, random.Random(row["placement_seed"]), name)
            for name in ("degree", "greedy_domination", "farthest_first")
        ]
        starts = list(dict.fromkeys(starts))
    else:
        starts = [choose_start(board, k, random.Random(row["placement_seed"]), placement,
                               fixed=sim["fixed_starts"].get(str(k)), solution=optimum)]
        row["initial_cops_json"] = json_text(starts[0])
    for start in starts:
        board.validate(State(start, 0))
    try:
        result = verify(board, mode, _cop_policy(row["cop_policy_id"], sim),
                        starts, options["max_states"], check)
    except VerificationStateLimit as exc:
        raise Limit("state_limit", str(exc)) from exc
    worst = result.worst_plies
    row.update(status="completed", guaranteed_win=result.guaranteed_win, placements_checked=result.placements_checked,
               robber_starts_checked=result.robber_starts_checked, states_processed=result.states_processed,
               winning_start_json=json_text(result.start) if result.start is not None else None,
               worst_capture_cop_turns=cop_turns(worst) if worst is not None else None, worst_capture_plies=worst)
    if result.guaranteed_win and states > args["comparison_max_states"]:
        row["optimal_comparable_status"] = "state_limit"
    elif result.guaranteed_win:
        def check_comparison():
            if monotonic() >= comparison_deadline:
                raise Limit("timeout", "Comparison oracle exceeded its share of verification time")
            check()

        try:
            if optimum is None:
                optimum = reference.solve(board, k, mode, check_comparison)
        except Limit as exc:
            row["optimal_comparable_status"] = exc.status
            return row
        value = optimum.optimal_plies if scope == "all" else min(optimum.worst_plies(start) for start in starts)
        if value is not None and value < inf:
            row.update(optimal_comparable_turns=cop_turns(value), optimal_comparable_status="copwin")
    return row


def _cop_policy(name, config, solution=None):
    return CopPolicy(name, config["joint_move_limit"], config["guard_vertex"], solution,
                     config["minimax_depth"], config["minimax_nodes"], config["matching_targets"])


def run_episode(board, args, check=lambda: None, initial=None, *, dynamics=None):
    setup_started = perf_counter()
    row, sim = dict(args["row"]), args["simulation"]
    k, mode = row["k"], Mode(row["mode"])
    placement = row["placement_policy_id"]
    if sim["guard_vertex"] is not None and sim["guard_vertex"] not in board.vertices and row["cop_policy_id"].startswith("guard_chase"):
        raise ValueError("guard_vertex is outside the graph")
    needs_solution = row["cop_policy_id"] == "optimal" or row["robber_policy_id"] == "optimal_adversary"
    needs_solution |= initial is None and (placement == "optimal" or sim["robber_start"] == "hardest")
    solution = None
    if needs_solution:
        if board.n > sim["oracle_max_n"] or reference.state_count(board.n, k) > args["oracle_max_states"]:
            raise Limit("skipped_budget", "The exact policy oracle exceeds its graph or state limit")
        solution = reference.solve(board, k, mode, check)
    if initial is None:
        cops = choose_start(board, k, random.Random(row["placement_seed"]), placement,
                            fixed=sim["fixed_starts"].get(str(k)), solution=solution)
        robber = choose_robber_start(board, cops, random.Random(row["simulation_seed"]), sim["robber_start"],
                                     fixed=sim["fixed_robber"], solution=solution)
        initial = State(cops, robber)
    row.update(initial_cops_json=json_text(initial.cops), initial_robber=initial.robber,
               pair_id=digest(row["run_id"], row["sample_id"], row["design"], k, initial.cops, initial.robber,
                              row["repeat_id"]), task_status="completed")
    cops = _cop_policy(row["cop_policy_id"], sim, solution)
    robber_solution = solution
    states = solution.states_processed if solution is not None else 0
    if row["robber_policy_id"] == "fixed_policy_adversary":
        if board.n > sim["oracle_max_n"]:
            raise Limit("skipped_budget", "Fixed policy oracle exceeds its graph size limit")
        try:
            robber_solution = fixed_policy_response(board, mode, cops, [initial.cops], sim["fixed_oracle_max_states"], check)
        except VerificationStateLimit as exc:
            raise Limit("state_limit", str(exc)) from exc
        states += robber_solution.states_processed
    if dynamics is not None:
        dynamics.strategy_setup_s = perf_counter() - setup_started
        dynamics.oracle_states_processed = states
    outcome, moves = simulate(
        board, mode, initial, cops, RobberPolicy(row["robber_policy_id"], robber_solution), row["cop_seed"],
        row["robber_seed"], row["turn_limit"], sim["save_moves"], check, dynamics=dynamics,
    )
    return {**row, **outcome}, [dict(episode_id=row["episode_id"], **move) for move in moves]
