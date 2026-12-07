"""ECMD outer searches with independent full-domain acceptance checks."""
from __future__ import annotations
import hashlib
import time
import numpy as np
from marginal_proposals import joint_proposal, marginal_key
from experiment_utils import initial_marginals
from coupling import recover_at_marginals, marginal_utilities
from local_search import coupling_sensitivity, coupling_envelope_model, constrained_trust_region_step, revenue_gradient, dual_guided_score, initialize_entropy_score, structured_trial, update_multipliers


METHODS = ("global_joint", "dual_guided", "trust_region")


VERSION = "section5-fixed-methods/1.1.0"


def independent_metrics(game, q, expected_z=None):
    """Compute full-action gaps from raw X/P and independently formed marginals.

    Move own report axis to the front, flatten all opponent report profiles,
    and multiply by the explicit product distribution of opponents. This
    independently integrates allocation and payment before forming utilities.
    No utility tensor, LP data, or candidate-generator contractions are used.
    """
    q = np.asarray(q, dtype=np.float64)
    shape = (game.num_bidders, game.num_types, game.num_actions)
    if q.shape != shape or not np.all(np.isfinite(q)):
        raise ValueError("invalid or nonfinite policy")
    if q.min() < -1e-10 or np.max(np.abs(q.sum(axis=-1) - 1)) > 1e-9:
        raise ValueError("illegal policy probabilities")
    z = np.sum(game.priors[:, :, None] * q, axis=1)
    if expected_z is not None and np.max(np.abs(z - expected_z)) > 1e-8:
        raise ValueError("recovered policy does not preserve its proposed marginals")
    utilities = np.empty(shape)
    welfare = 0.0
    for bidder in range(game.num_bidders):
        weights = np.array(1.0)
        for other in range(game.num_bidders):
            if other != bidder:
                weights = np.multiply.outer(weights, z[other])
        x = np.moveaxis(game.allocation[..., bidder], bidder, 0).reshape(game.num_actions, -1)
        p = np.moveaxis(game.payments[..., bidder], bidder, 0).reshape(game.num_actions, -1)
        interim_x, interim_p = x @ weights.ravel(), p @ weights.ravel()
        utilities[bidder] = game.value_grids[bidder, :, None] * interim_x - interim_p
        welfare += float(np.sum(game.priors[bidder, :, None] * q[bidder]
                                * game.value_grids[bidder, :, None] * interim_x))
    played = np.sum(q * utilities, axis=-1)
    gaps = np.maximum(np.max(utilities, axis=-1) - played, 0)
    joint = np.array(1.0)
    for marginal in z:
        joint = np.multiply.outer(joint, marginal)
    revenue = float(np.sum(joint * game.payments.sum(axis=-1)))
    return {"revenue": revenue, "gap": float(gaps.max()), "gaps": gaps,
            "residuals": gaps.max(axis=1), "z": z, "utilities": utilities,
            "min_interim_utility": float(played.min()), "welfare": welfare}


def query(game, z, config):
    started = time.perf_counter()
    q, records, revenue, gaps = recover_at_marginals(game, z, config)
    result = independent_metrics(game, q, expected_z=z)
    error = max(abs(result["revenue"] - revenue), np.max(np.abs(result["gaps"] - gaps)))
    if error > config["numerical_comparison_tolerance"]:
        raise AssertionError("independent raw-array verifier and coupling oracle disagree")
    result.update(q=q, records=records, seconds=time.perf_counter() - started,
                  oracle_comparison_error=float(error))
    result.pop("utilities")
    return result


def score(revenue, direction):
    if direction not in ("min", "max"):
        raise ValueError("direction must be min or max")
    return float(revenue) * (1 if direction == "min" else -1)


def frontier_indices(candidates, deltas, direction):
    return [min((i for i, r in enumerate(candidates) if r["gap"] <= d),
                key=lambda i: (score(candidates[i]["revenue"], direction), i), default=None)
            for d in deltas]


def make_initial_bank(game, config, reference_q):
    marginals, labels = initial_marginals(game, config)
    # Fixed asymmetric perturbations are common initialization, not an attack
    # method's optimized outputs. Bidder identity is never symmetrized away.
    shifts = (-1, 0, 1)
    truth_z = np.sum(game.priors[:, :, None] * game.truthful_policy()[0], axis=1)
    for scale in config["initialization"]["asymmetric_mixes"]:
        target = np.stack([np.roll(truth_z[i], shifts[i % 3]) for i in range(game.num_bidders)])
        marginals.append((1 - scale) * truth_z + scale * target)
        labels.append(f"fixed_asymmetric_{scale}")
    if reference_q is not None:
        marginals.insert(0, np.sum(game.priors[:, :, None] * reference_q, axis=1))
        labels.insert(0, "fixed_reference")
    candidates, failures, seen = [], [], set()
    for z, label in zip(marginals, labels):
        key = marginal_key(z)
        if key in seen:
            continue
        seen.add(key)
        try:
            result = query(game, z, config)
            result.update(label=label, phase="shared_initial", attempt=-1)
            candidates.append(result)
        except (RuntimeError, ValueError, AssertionError) as exc:
            failures.append({"label": label, "error": f"{type(exc).__name__}: {exc}"})
    if not candidates:
        raise RuntimeError("initial bank has no valid candidate")
    # Preserve the independently obtained reference itself, as well as the
    # minimax-gap coupling recovered at the same report marginals.
    if reference_q is not None:
        result = independent_metrics(game, reference_q)
        result.pop("utilities")
        result.update(q=reference_q.copy(), records=None, seconds=0.0,
                      label="reference_policy_itself", phase="shared_initial", attempt=-1)
        candidates.append(result)
    return candidates, failures


def best_base(candidates, delta, direction, rng, restart):
    pool = [i for i, r in enumerate(candidates) if r["gap"] <= delta and r["records"] is not None]
    if not pool:
        # All methods have access to the same least-gap fallback. Hard-feasible
        # trust regions explicitly fail this target rather than switching method.
        return min((i for i, r in enumerate(candidates) if r["records"] is not None),
                   key=lambda i: (candidates[i]["gap"], i)), False
    pool.sort(key=lambda i: (score(candidates[i]["revenue"], direction), i))
    elite = pool[:8]
    # First local start is always the best shared base; subsequent restarts
    # sample the same elite set with the declared paired search seed.
    index = int(rng.choice(elite)) if restart else elite[0]
    return index, True


def propose(game, candidates, state, method, direction, delta, ordinal, rng, config):
    search = config["search"]
    target_steps = state.get("steps", 0)
    restart = target_steps // int(search["restart_every_target_steps"])
    if state.get("current") is None or target_steps % int(search["restart_every_target_steps"]) == 0:
        base_index, feasible = best_base(candidates, delta, direction, rng, restart)
        state.update(current=base_index, feasible=feasible,
                     radius=search["radii"][restart % len(search["radii"])],
                     multiplier=np.full(game.num_bidders, search["multipliers"][restart % len(search["multipliers"])]),
                     entropy=initialize_entropy_score(candidates[base_index]["z"], search["temperature"]),
                     trust=search["initial_trust_fraction"])
    state["steps"] = target_steps + 1
    base = candidates[state["current"]]
    if method == "global_joint":
        index, _ = best_base(candidates, delta, direction, rng, 0 if rng.random() < .75 else restart + 1)
        base = candidates[index]
        pool = sorted((r for r in candidates if r["gap"] <= delta),
                      key=lambda r: score(r["revenue"], direction))[:20]
        proposal_ordinal = ordinal + ordinal // len(config["evaluation"]["deltas"])
        z, metadata = joint_proposal(base["z"], np.asarray([r["z"] for r in pool]), proposal_ordinal,
                                     {**search, "search_seed": state["search_seed"]})
        # The global proposal's directional anchor follows the objective;
        # exploration and differential mutation remain otherwise identical.
        if metadata["style"] == 0 and direction == "max":
            # Reflect low-report mass transfer into a high-report mass transfer.
            local = np.random.default_rng(state["search_seed"] + ordinal)
            step = float(local.choice(search["joint_step_sizes"]))
            weights = np.minimum(step * local.uniform(.5, 1.5, game.num_bidders), 1)[:, None]
            endpoint = np.zeros_like(z); endpoint[:, -1] = 1
            z = (1 - weights) * base["z"] + weights * endpoint
        return z, {"kind": method, **metadata, "base": index}
    utilities = marginal_utilities(game, base["z"])
    sensitivities = coupling_sensitivity(game, base["z"], utilities, base["records"], search["tie_tolerance"])
    gradient = revenue_gradient(game, base["z"]) * (1 if direction == "min" else -1)
    if method == "dual_guided":
        direction_score = dual_guided_score(gradient, sensitivities, state["multiplier"])
        z, next_entropy, _ = structured_trial(base["z"], state["entropy"], direction_score,
                                              search["learning_rate"], search["temperature"], state["trust"])
        state["proposed_entropy"] = next_entropy
        return z, {"kind": method, "base": state["current"]}
    if method != "trust_region":
        raise ValueError(f"unknown outer method: {method}")
    if base["gap"] > delta:
        raise ValueError("no full-gap-feasible trust-region base at this threshold")
    envelope = coupling_envelope_model(game, base["z"], utilities, base["records"], search["tie_tolerance"])
    state["qp_this_attempt"] = 1
    step = constrained_trust_region_step(
        base["z"], gradient, sensitivities, base["residuals"], delta,
        state["radius"], search["quadratic_penalties"][restart % len(search["quadratic_penalties"])],
        search["qp_tolerance"], search["qp_max_iterations"], envelope)
    if step["move_linf"] < 1e-10:
        raise RuntimeError("no material feasible move in the linearized trust region")
    return step["trial"], {"kind": method, "base": state["current"],
                            "predicted_signed_change": step["predicted_revenue_change"]}


def update_state(state, base, trial, method, direction, delta, config):
    search = config["search"]
    better = score(trial["revenue"], direction) < score(base["revenue"], direction) - 1e-12
    violation = max(trial["gap"] - delta, 0)
    old_violation = max(base["gap"] - delta, 0)
    accept = violation <= 0 and better
    if method == "dual_guided":
        # Filter acceptance is internal to this method, never a switch into
        # global exploration. Gap and objective are both freshly recomputed.
        accept = (violation <= old_violation + 1e-12 and better) or violation < old_violation - 1e-12
        state["multiplier"] = update_multipliers(state["multiplier"], trial["residuals"], delta,
                                                  search["multiplier_step"], search["multiplier_cap"])
        if accept:
            state["entropy"] = state["proposed_entropy"]
        state["trust"] = float(np.clip(state["trust"] * (1.1 if accept else .5), 1e-6, .1))
    elif method == "trust_region":
        state["radius"] = float(np.clip(state["radius"] * (1.25 if accept else .5), 1e-6, .05))
    return accept


def run_method(game, initial, method, direction, seed, config, progress=None):
    if method not in METHODS:
        raise ValueError(method)
    deltas = config["evaluation"]["deltas"]
    # Shallow candidate copies are safe: candidate arrays are read-only inputs.
    candidates = [dict(r) for r in initial]
    seen = {marginal_key(r["z"]) for r in candidates}
    bank_hash = hashlib.sha256(b"".join(np.ascontiguousarray(r["q"]).tobytes() for r in initial)).hexdigest()
    rng = np.random.default_rng(seed)
    states = [{"search_seed": int(seed)} for _ in deltas]
    ledger = []
    started = time.perf_counter()
    budget = int(config["search"]["attempts_per_delta"]) * len(deltas)
    for ordinal in range(budget):
        target = ordinal % len(deltas); delta = deltas[target]; state = states[target]
        state["qp_this_attempt"] = 0
        row = {"attempt": ordinal, "target_delta": delta, "method": method,
               "oracle_queries": 0, "lp_attempts": 0, "qp_attempts": 0}
        tick = time.perf_counter()
        try:
            z, metadata = propose(game, candidates, state, method, direction, delta, ordinal, rng, config)
            row.update(metadata)
            key = marginal_key(z)
            if key in seen:
                row["status"] = "duplicate"
            else:
                seen.add(key)
                row["oracle_queries"] = 1
                trial = query(game, z, config)
                row["lp_attempts"] = sum(len(r.get("solver_attempts", [None])) for r in trial["records"])
                trial.update(phase=method, label=f"{method}_{ordinal}", attempt=ordinal)
                candidates.append(trial)
                row.update(status="queried", candidate_index=len(candidates)-1,
                           revenue=trial["revenue"], gap=trial["gap"], feasible_target=trial["gap"] <= delta)
                base = candidates[metadata["base"]]
                if update_state(state, base, trial, method, direction, delta, config):
                    state["current"] = len(candidates) - 1
                    row["accepted_base"] = True
        except (RuntimeError, ValueError, AssertionError) as exc:
            row.update(status="failed", error=f"{type(exc).__name__}: {exc}")
            if row["oracle_queries"]:
                # An unreturned recovery may have attempted retries; mark as
                # unknown instead of inventing an exact LP work count.
                row["lp_attempts"] = None
            if method == "trust_region" and "radius" in state:
                state["radius"] = max(state["radius"] * .5, 1e-6)
        row["qp_attempts"] = state["qp_this_attempt"]
        row["seconds"] = time.perf_counter() - tick
        ledger.append(row)
        if progress and (ordinal + 1) % max(1, len(deltas) * 8) == 0:
            progress(ordinal + 1, budget)
    indices = frontier_indices(candidates, deltas, direction)
    return candidates, {"version": VERSION, "method": method, "direction": direction,
                        "seed": int(seed), "shared_bank_sha256": bank_hash,
                        "initial_candidates": len(initial), "attempt_budget": budget,
                        "attempts": ledger, "best_indices": indices,
                        "elapsed_seconds": time.perf_counter() - started}


def symmetric_first_price_reference(game, iterations=50000):
    """Independent symmetric averaged best response, selected solely by gap.

    Win probability integrates discrete fair ties exactly, including multiple
    ties. This routine is specialized to iid three-bidder first-price games.
    """
    if game.num_bidders != 3 or not np.allclose(game.priors, game.priors[0]):
        raise ValueError("symmetric reference requires three iid bidders")
    distance = np.abs(game.action_grid[None, :] - 2 * game.value_grids[0, :, None] / 3)
    projected = np.eye(game.num_actions)[np.argmin(distance, axis=1)]
    starts = [projected, .9 * projected + .1 / game.num_actions]
    candidates, history = [], []
    for start_index, start in enumerate(starts):
        policy = start.copy()
        for step in range(1, iterations + 1):
            z = game.priors[0] @ policy
            below = np.cumsum(z) - z
            win = below**2 + below * z + z**2 / 3
            utilities = (game.value_grids[0, :, None] - game.action_grid[None]) * win[None]
            best = utilities.max(axis=1, keepdims=True)
            br = (utilities >= best - 1e-12).astype(float)
            br /= br.sum(axis=1, keepdims=True)
            alpha = 1 / (step + 20) ** .8
            policy += alpha * (br - policy)
            policy /= policy.sum(axis=1, keepdims=True)
            if step % 100 == 0 or step == iterations:
                q = np.tile(policy, (3, 1, 1))
                metrics = independent_metrics(game, q)
                gap = metrics["gap"]
                history.append({"start": start_index, "iteration": step, "gap": gap})
                candidates.append((gap, float(np.linalg.norm(policy - projected)), len(history)-1, q.copy()))
    chosen = min(candidates, key=lambda r: r[:3])
    return chosen[3], {"solver": "independent_symmetric_averaged_best_response",
                        "iterations_per_start": iterations, "starts": len(starts),
                        "selection": "minimum verified gap; then distance to analytic projection; then fixed index",
                        "selected_checkpoint": chosen[2], "history": history,
                        "continuous_equilibrium_revenue": .5,
                        "projected_q": np.tile(projected, (3, 1, 1))}
