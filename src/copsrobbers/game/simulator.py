"""Simulate and record complete cop turns with separate policy RNG streams."""

import random
from time import perf_counter

from copsrobbers.game.state import Phase, State
from copsrobbers.identity import json_text


def simulate(board, mode, initial, cop_policy, robber_policy, cop_seed, robber_seed,
             turn_limit, save_moves=False, check=lambda: None, *, dynamics=None):
    board.validate(initial)
    start_time = perf_counter()
    cop_rng, robber_rng = random.Random(cop_seed), random.Random(robber_seed)
    state = initial
    counts = dict(plies_executed=0, cop_turns_executed=0, cop_moves_total=0, robber_moves_total=0,
                  cop_decisions=0, robber_decisions=0, cop_decision_total_s=0.0, robber_decision_total_s=0.0)
    outcome, error = "turn_limit", None
    deterministic = cop_policy.deterministic and robber_policy.deterministic
    visited = set()
    moves = []
    if dynamics is not None:
        dynamics.observe(state, counts)
    while True:
        check()
        if state.captured:
            outcome = "captured"
            break
        if deterministic and state in visited:
            outcome = "proven_policy_cycle"
            break
        if state.phase == Phase.COP and counts["cop_turns_executed"] >= turn_limit:
            break
        if deterministic:
            visited.add(state)
        policy, rng = (cop_policy, cop_rng) if state.phase == Phase.COP else (robber_policy, robber_rng)
        side = state.phase.name.lower()
        started = perf_counter()
        try:
            action = policy.choose_move(board, state.cops, state.robber, mode, rng)
        except ValueError as exc:
            outcome, error = "error", str(exc)
            break
        elapsed = perf_counter() - started
        counts[f"{side}_decisions"] += 1
        counts[f"{side}_decision_total_s"] += elapsed
        try:
            after = board.advance(state, action, mode)
        except (TypeError, ValueError) as exc:
            outcome, error = "invalid_move", str(exc)
            break
        counts["plies_executed"] += 1
        if state.phase == Phase.COP:
            counts["cop_turns_executed"] += 1
            counts["cop_moves_total"] += sum(u != v for u, v in zip(state.cops, after.cops))
        else:
            counts["robber_moves_total"] += state.robber != after.robber
        if save_moves:
            moves.append(dict(ply=counts["plies_executed"], phase=state.phase.name,
                              cops_before_json=json_text(state.cops), robber_before=state.robber,
                              cops_after_json=json_text(after.cops), robber_after=after.robber,
                              decision_s=elapsed, captured=after.captured))
        if dynamics is not None:
            canonical_action = after.cops if state.phase == Phase.COP else after.robber
            dynamics.observe(after, counts, previous=state, action=canonical_action, decision_s=elapsed)
        state = after
    return dict(**counts, outcome=outcome, error_message=error,
                capture_time_cop_turns=counts["cop_turns_executed"] if outcome == "captured" else None,
                wall_s=perf_counter() - start_time), moves
