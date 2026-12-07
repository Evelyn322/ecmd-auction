"""Report-marginal contractions and coupling-LP strategy recovery."""
from __future__ import annotations
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix


def marginal_revenue(game, z):
    """Contract P against the product report marginals, WITHOUT type enumeration."""
    result = game.payments.sum(axis=-1)
    for axis in reversed(range(game.num_bidders)):
        result = np.tensordot(result, z[axis], axes=(axis, 0))
    return float(result)


def marginal_utilities(game, z):
    """Contract X/P once per bidder; utilities are affine in its own value."""
    out = np.empty((game.num_bidders, game.num_types, game.num_actions))
    for i in range(game.num_bidders):
        x, p = game.allocation[..., i], game.payments[..., i]
        for j in reversed(range(game.num_bidders)):
            if j != i:
                x = np.tensordot(x, z[j], axes=(j, 0))
                p = np.tensordot(p, z[j], axes=(j, 0))
        out[i] = game.value_grids[i, :, None] * x[None] - p[None]
    return out


def policy_marginals(game, q):
    return np.sum(q * game.priors[:, :, None], axis=1)


def fast_metrics(game, q):
    z = policy_marginals(game, q)
    u = marginal_utilities(game, z)
    gaps = np.max(u, axis=-1) - np.sum(q * u, axis=-1)
    return marginal_revenue(game, z), np.maximum(gaps, 0), z


def utility_ranges(game):
    return np.asarray([np.max(np.ptp(game.utility_tensor(i).reshape(game.num_types, -1), axis=1))
                       for i in range(game.num_bidders)])


def _lp_attempt_specs(config):
    """Return the ordered, auditable solver attempts for one coupling LP.

    Version-1 configurations have no ``lp_attempts`` field and retain their
    original unscaled single attempt.  Version-2 configurations explicitly
    request the scaled full system first and a rank-reduced equivalent system
    as fallback.
    """
    specs = config.get("lp_attempts")
    if specs is None:
        specs = [{"name": "legacy-primary", "method": config["lp_method"],
                  "equality_scaling": "none", "drop_redundant_column": False,
                  "presolve": True}]
    if not isinstance(specs, list) or not specs:
        raise ValueError("lp_attempts must be a nonempty list")
    out = []
    for j, raw in enumerate(specs):
        spec = dict(raw)
        spec.setdefault("name", f"attempt-{j}")
        spec.setdefault("method", config["lp_method"])
        spec.setdefault("equality_scaling", "none")
        spec.setdefault("drop_redundant_column", False)
        spec.setdefault("presolve", True)
        if spec["equality_scaling"] not in ["none", "prior_mean"]:
            raise ValueError("unknown LP equality scaling")
        out.append(spec)
    return out


def _solve_lp_attempt(prior, z, utilities, config, spec):
    """Build and solve one numerically equivalent representation of the LP."""
    K, A = utilities.shape
    cols = np.arange(K*A)
    eq = coo_matrix((np.r_[np.ones(K*A), np.repeat(prior, A)],
                     (np.r_[np.repeat(np.arange(K), A), K+np.tile(np.arange(A), K)],
                      np.r_[cols, cols])), shape=(K+A, K*A+1)).tocsr()
    b_eq = np.r_[np.ones(K), z]
    equality_scales = np.ones(K+A)
    if spec["equality_scaling"] == "prior_mean":
        equality_scales[K:] = 1/float(np.mean(prior))
        eq = eq.multiply(equality_scales[:, None]).tocsr()
        b_eq = b_eq*equality_scales
    keep = np.arange(K+A)
    dropped = None
    if spec["drop_redundant_column"]:
        # The weighted sum of the K row equations equals the sum of all A
        # column equations.  Removing one column equation restores full row
        # rank without changing the feasible set.
        dropped = A-1
        keep = np.r_[np.arange(K), K+np.arange(A-1)]
        eq = eq[keep]
        b_eq = b_eq[keep]
    ub = coo_matrix((np.r_[-utilities.ravel(), -np.ones(K)],
                     (np.r_[np.repeat(np.arange(K), A), np.arange(K)],
                      np.r_[cols, np.full(K, K*A)])), shape=(K, K*A+1)).tocsr()
    # Avoid passing explicitly stored zeros to HiGHS.  This is not the v1
    # failure cause, but keeps solver diagnostics unambiguous.
    eq.eliminate_zeros()
    ub.eliminate_zeros()
    best = utilities.max(axis=1)
    result = linprog(np.r_[np.zeros(K*A), 1.], A_ub=ub, b_ub=-best,
                     A_eq=eq, b_eq=b_eq,
                     bounds=[(0, None)]*(K*A)+[(None, None)], method=spec["method"],
                     options={"primal_feasibility_tolerance": config["lp_feasibility_tolerance"],
                              "dual_feasibility_tolerance": config["lp_feasibility_tolerance"],
                              "time_limit": config["lp_time_limit_seconds"],
                              "presolve": bool(spec["presolve"])})
    return result, best, equality_scales, keep, dropped


def solve_coupling_lp(prior, z, utilities, config):
    """Scaled equivalent of (G.4): optimize conditional q, not small-mass s.

    q rows sum to one, weighted columns equal z, and q_k U_k + eta >= h_k.
    The dual is sum(r)+z*c+beta*h, r_k+f_k*c_a+beta_k*U_ka<=0,
    sum(beta)=1, beta>=0. LP postprocessing is explicit and fully logged.
    """
    prior, z, utilities = [np.asarray(x, dtype=np.float64) for x in (prior, z, utilities)]
    K, A = utilities.shape
    if (prior.shape != (K,) or z.shape != (A,) or np.any(prior <= 0)
            or not np.all(np.isfinite(prior)) or not np.all(np.isfinite(z))
            or not np.all(np.isfinite(utilities))):
        raise ValueError("positive prior and matching dimensions required")
    if np.min(z) < 0 or abs(np.sum(z)-1) > config["probability_tolerance"]:
        raise ValueError("illegal report marginal")
    attempts = []
    result = best = equality_scales = keep = dropped = selected = None
    for attempt_index, spec in enumerate(_lp_attempt_specs(config)):
        try:
            candidate = _solve_lp_attempt(prior, z, utilities, config, spec)
            current = candidate[0]
            attempts.append({"name": spec["name"], "method": spec["method"],
                             "equality_scaling": spec["equality_scaling"],
                             "drop_redundant_column": bool(spec["drop_redundant_column"]),
                             "presolve": bool(spec["presolve"]), "status": int(current.status),
                             "success": bool(current.success), "message": str(current.message)})
            if current.success:
                result, best, equality_scales, keep, dropped = candidate
                selected = (attempt_index, spec)
                break
        except Exception as exc:
            attempts.append({"name": spec["name"], "method": spec["method"],
                             "equality_scaling": spec["equality_scaling"],
                             "drop_redundant_column": bool(spec["drop_redundant_column"]),
                             "presolve": bool(spec["presolve"]), "status": None,
                             "success": False, "message": f"{type(exc).__name__}: {exc}"})
    if result is None:
        detail = "; ".join(f"{a['name']} status={a['status']}: {a['message']}" for a in attempts)
        raise RuntimeError(f"all LP attempts failed: {detail}")
    raw_q = result.x[:-1].reshape(K, A)
    if np.min(raw_q) < -config["probability_tolerance"]:
        raise AssertionError("negative LP probabilities exceed roundoff allowance")
    q = np.maximum(raw_q, 0)
    q /= q.sum(axis=1, keepdims=True)  # NOT prior normalization; repair is recorded.
    marginal_l1 = float(np.sum(np.abs(prior @ q - z)))
    repair = float(np.max(np.sum(np.abs(q-raw_q), axis=1)))
    fixed_gap = float(np.max(best-np.sum(q*utilities, axis=1)))
    width = float(np.max(np.ptp(utilities, axis=1)))
    # There exists an exact column-repair transport with this extra gap cost.
    upper = max(0., fixed_gap) + width*marginal_l1/(2*np.min(prior))
    beta = np.maximum(-result.ineqlin.marginals, 0)
    if beta.sum() <= 0:
        raise AssertionError("invalid LP dual eta stationarity")
    beta /= beta.sum()
    # Convert equality duals back to the original, unscaled full system.  For
    # the rank-reduced fallback, setting the omitted column potential to zero
    # is a valid gauge for the full redundant dual.
    full_equality_dual = np.zeros(K+A)
    full_equality_dual[keep] = result.eqlin.marginals*equality_scales[keep]
    row, column = full_equality_dual[:K].copy(), full_equality_dual[K:].copy()
    violation = row[:, None]+prior[:, None]*column[None]+beta[:, None]*utilities
    safety = 1e-12*max(1., float(np.max(np.abs(violation))))
    row -= np.maximum(violation.max(axis=1), 0)+safety
    dual_residual = float(np.max(row[:, None]+prior[:, None]*column[None]+beta[:, None]*utilities))
    lower_raw = float(row.sum()+z@column+beta@best)
    lower = max(0., lower_raw)  # d_i >= 0 is known independently.
    if upper+config["numerical_comparison_tolerance"] < lower:
        raise AssertionError("LP primal/dual interval is inconsistent")
    original_equality_residual = max(float(np.max(np.abs(q.sum(axis=1)-1))),
                                     float(np.max(np.abs(prior@q-z))))
    attempt_index, spec = selected
    return {"q": q, "eta": float(result.fun), "lower": lower, "upper": upper,
            "beta": beta, "dual_row": row, "dual_column": column,
            "duality_width": upper-lower, "dual_constraint_residual": dual_residual,
            "dual_stationarity_error": float(abs(beta.sum()-1)),
            "target_marginal_l1_error": marginal_l1, "conditional_repair_l1_max": repair,
            "original_equality_residual": original_equality_residual,
            "solver_attempt": spec["name"], "solver_method": spec["method"],
            "fallback_used": bool(attempt_index), "solver_attempts": attempts,
            "equality_scaling": spec["equality_scaling"],
            "dropped_equality_column": dropped}


def recover_at_marginals(game, z, config):
    U = marginal_utilities(game, z)
    records = [solve_coupling_lp(game.priors[i], z[i], U[i], config) for i in range(game.num_bidders)]
    q = np.asarray([r["q"] for r in records])
    probability = game.probability_certificate(q, joint_strategy=q*game.priors[:, :, None])
    if (np.min(q)<0 or np.max(probability["row_sum_error"])>config["probability_tolerance"]
            or np.max(probability["type_marginal_error"])>config["probability_tolerance"]):
        raise AssertionError("recovered policy is not legal")
    revenue, gap, actual_z = fast_metrics(game, q)
    W = utility_ranges(game)
    errors = np.sum(np.abs(actual_z-z), axis=1)
    upper = np.asarray([r["upper"] for r in records])
    actual_gap_bound = max(upper+W*(np.sum(errors)-errors))
    if np.max(gap)>actual_gap_bound+config["numerical_comparison_tolerance"]:
        raise AssertionError("recovered joint policy exceeds transport error bound")
    if abs(revenue-marginal_revenue(game,z))>config["numerical_comparison_tolerance"]:
        raise AssertionError("fixed-marginal revenue mismatch")
    return q, records, revenue, gap
