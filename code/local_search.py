"""Dual guidance and constrained trust-region proposals."""
from __future__ import annotations
import string
import warnings
import numpy as np
from scipy.optimize import Bounds, LinearConstraint, minimize


def _einsum_labels(num_bidders: int) -> list[str]:
    labels = [c for c in string.ascii_lowercase if c != "k"]
    if num_bidders > len(labels):
        raise ValueError("too many bidders for explicit einsum labels")
    return labels[:num_bidders]


def revenue_gradient(game, z: np.ndarray) -> np.ndarray:
    """Return the exact gradient of product-marginal expected revenue."""
    z = np.asarray(z, dtype=np.float64)
    if z.shape != (game.num_bidders, game.num_actions):
        raise ValueError("z has the wrong shape")
    labels = _einsum_labels(game.num_bidders)
    profile = "".join(labels)
    payment = np.sum(game.payments, axis=-1)
    gradient = np.empty_like(z)
    for bidder in range(game.num_bidders):
        operands = [payment]
        terms = [profile]
        for opponent in range(game.num_bidders):
            if opponent == bidder:
                continue
            operands.append(z[opponent])
            terms.append(labels[opponent])
        gradient[bidder] = np.einsum(
            ",".join(terms) + "->" + labels[bidder], *operands, optimize=True
        )
    return gradient


def utility_derivative(game, z: np.ndarray, bidder: int, opponent: int) -> np.ndarray:
    """Derivative of bidder utility coefficients with respect to one opponent.

    The output has indices [type, own_report, opponent_report].
    """
    if bidder == opponent:
        raise ValueError("own marginal does not enter own utility coefficients")
    labels = _einsum_labels(game.num_bidders)
    tensor = game.utility_tensor(bidder)
    terms = ["k" + "".join(labels)]
    operands = [tensor]
    for other in range(game.num_bidders):
        if other in (bidder, opponent):
            continue
        terms.append(labels[other])
        operands.append(np.asarray(z[other], dtype=np.float64))
    output = "k" + labels[bidder] + labels[opponent]
    return np.einsum(",".join(terms) + "->" + output, *operands, optimize=True)


def coupling_sensitivity(
    game,
    z: np.ndarray,
    utilities: np.ndarray,
    records: list[dict],
    tie_tolerance: float = 1e-10,
) -> np.ndarray:
    """Build one local LP-envelope sensitivity for every equilibrium constraint.

    Result[r, j, a] is the local effect on d_r of changing bidder j's report-a
    marginal.  The own block is the coupling LP column potential.  Opponent
    blocks combine exact utility derivatives with the optimal primal q and the
    incentive-row dual weights beta.  Tied best reports are averaged; callers
    should treat this as one bundle member, not as a global derivative.
    """
    n, actions = game.num_bidders, game.num_actions
    if np.asarray(utilities).shape != (n, game.num_types, actions):
        raise ValueError("utilities have the wrong shape")
    if len(records) != n:
        raise ValueError("one coupling record is required per bidder")
    result = np.zeros((n, n, actions), dtype=np.float64)
    for constrained in range(n):
        record = records[constrained]
        q = np.asarray(record["q"], dtype=np.float64)
        beta = np.asarray(record["beta"], dtype=np.float64)
        column = np.asarray(record["dual_column"], dtype=np.float64)
        result[constrained, constrained] = column
        best = np.max(utilities[constrained], axis=1)
        active = utilities[constrained] >= best[:, None] - tie_tolerance
        active_weights = active / np.sum(active, axis=1, keepdims=True)
        for opponent in range(n):
            if opponent == constrained:
                continue
            derivative = utility_derivative(game, z, constrained, opponent)
            best_derivative = np.einsum(
                "ka,kam->km", active_weights, derivative, optimize=True
            )
            played_derivative = np.einsum(
                "ka,kam->km", q, derivative, optimize=True
            )
            result[constrained, opponent] = np.einsum(
                "k,km->m", beta, best_derivative - played_derivative, optimize=True
            )
    return center_simplex_blocks(result)


def coupling_envelope_model(
    game,
    z: np.ndarray,
    utilities: np.ndarray,
    records: list[dict],
    tie_tolerance: float = 1e-10,
) -> dict:
    """Return a tie-robust directional model of all coupling-LP values.

    For each constrained bidder and type, an auxiliary epigraph variable
    represents the maximum directional derivative over every active best
    report.  This avoids treating the average of tied best-report derivatives
    as a conservative constraint model.
    """
    n, types, actions = game.num_bidders, game.num_types, game.num_actions
    z = np.asarray(z, dtype=np.float64)
    utilities = np.asarray(utilities, dtype=np.float64)
    if z.shape != (n, actions):
        raise ValueError("z has the wrong shape")
    if utilities.shape != (n, types, actions) or len(records) != n:
        raise ValueError("utilities or coupling records have the wrong shape")
    move_size = n * actions
    epigraph_size = n * types
    base_coefficients = np.zeros((n, move_size), dtype=np.float64)
    beta_matrix = np.zeros((n, epigraph_size), dtype=np.float64)
    active_derivative_rows = []
    active_epigraph_indices = []
    active_counts = np.zeros((n, types), dtype=np.int64)

    for constrained in range(n):
        record = records[constrained]
        q = np.asarray(record["q"], dtype=np.float64)
        beta = np.asarray(record["beta"], dtype=np.float64)
        column = np.asarray(record["dual_column"], dtype=np.float64)
        if q.shape != (types, actions) or beta.shape != (types,) or column.shape != (actions,):
            raise ValueError("coupling record arrays have the wrong shape")
        own_slice = slice(constrained * actions, (constrained + 1) * actions)
        base_coefficients[constrained, own_slice] = column
        beta_matrix[
            constrained, constrained * types:(constrained + 1) * types
        ] = beta
        derivatives = {}
        for opponent in range(n):
            if opponent == constrained:
                continue
            derivative = utility_derivative(game, z, constrained, opponent)
            derivatives[opponent] = derivative
            played = np.einsum("ka,kam->km", q, derivative, optimize=True)
            opponent_slice = slice(opponent * actions, (opponent + 1) * actions)
            base_coefficients[constrained, opponent_slice] -= np.einsum(
                "k,km->m", beta, played, optimize=True
            )
        best = np.max(utilities[constrained], axis=1)
        active = utilities[constrained] >= best[:, None] - tie_tolerance
        for type_index in range(types):
            active_actions = np.flatnonzero(active[type_index])
            active_counts[constrained, type_index] = len(active_actions)
            epigraph_index = constrained * types + type_index
            for action in active_actions:
                row = np.zeros(move_size, dtype=np.float64)
                for opponent, derivative in derivatives.items():
                    opponent_slice = slice(opponent * actions, (opponent + 1) * actions)
                    row[opponent_slice] = derivative[type_index, action]
                active_derivative_rows.append(row)
                active_epigraph_indices.append(epigraph_index)
    return {
        "base_coefficients": base_coefficients,
        "beta_matrix": beta_matrix,
        "active_derivative_rows": np.asarray(active_derivative_rows, dtype=np.float64),
        "active_epigraph_indices": np.asarray(active_epigraph_indices, dtype=np.int64),
        "active_counts": active_counts,
        "move_size": move_size,
        "epigraph_size": epigraph_size,
    }


def center_simplex_blocks(array: np.ndarray) -> np.ndarray:
    """Remove action-wise constants, which vanish on simplex tangent moves."""
    array = np.asarray(array, dtype=np.float64)
    return array - np.mean(array, axis=-1, keepdims=True)


def initialize_entropy_score(z: np.ndarray, temperature: float, floor: float = 1e-15) -> np.ndarray:
    if temperature <= 0 or floor <= 0:
        raise ValueError("temperature and floor must be positive")
    score = temperature * np.log(np.maximum(np.asarray(z, dtype=np.float64), floor))
    return center_simplex_blocks(score)


def entropy_map(score: np.ndarray, temperature: float) -> np.ndarray:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    scaled = np.asarray(score, dtype=np.float64) / temperature
    scaled -= np.max(scaled, axis=-1, keepdims=True)
    weights = np.exp(scaled)
    return weights / np.sum(weights, axis=-1, keepdims=True)


def dual_guided_score(
    revenue_grad: np.ndarray, sensitivities: np.ndarray, multipliers: np.ndarray
) -> np.ndarray:
    """Return c_j = -C_j - sum_r lambda_r g_{r<-j}."""
    revenue_grad = center_simplex_blocks(revenue_grad)
    sensitivities = np.asarray(sensitivities, dtype=np.float64)
    multipliers = np.asarray(multipliers, dtype=np.float64)
    if sensitivities.shape[:2] != (len(multipliers), revenue_grad.shape[0]):
        raise ValueError("sensitivity or multiplier dimensions do not match")
    penalty = np.einsum("r,rja->ja", multipliers, sensitivities, optimize=True)
    return center_simplex_blocks(-revenue_grad - penalty)


def structured_trial(
    base: np.ndarray,
    accumulated_score: np.ndarray,
    score: np.ndarray,
    learning_rate: float,
    temperature: float,
    trust_fraction: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Take one entropy dual-averaging step and trust-region mixture."""
    if learning_rate <= 0 or not 0 < trust_fraction <= 1:
        raise ValueError("positive learning rate and trust fraction in (0,1] required")
    next_score = center_simplex_blocks(accumulated_score + learning_rate * score)
    target = entropy_map(next_score, temperature)
    trial = (1.0 - trust_fraction) * np.asarray(base, dtype=np.float64) + trust_fraction * target
    trial = np.maximum(trial, 0.0)
    trial /= np.sum(trial, axis=1, keepdims=True)
    return trial, next_score, target


def update_multipliers(
    multipliers: np.ndarray, residuals: np.ndarray, delta: float, step: float, cap: float
) -> np.ndarray:
    if step < 0 or cap <= 0:
        raise ValueError("multiplier step must be nonnegative and cap positive")
    updated = np.asarray(multipliers, dtype=np.float64) + step * (
        np.asarray(residuals, dtype=np.float64) - float(delta)
    )
    return np.clip(updated, 0.0, cap)


def linear_prediction(
    revenue_grad: np.ndarray, sensitivities: np.ndarray, trial: np.ndarray, base: np.ndarray
) -> tuple[float, np.ndarray]:
    move = np.asarray(trial, dtype=np.float64) - np.asarray(base, dtype=np.float64)
    revenue_change = float(np.sum(revenue_grad * move))
    residual_changes = np.einsum("rja,ja->r", sensitivities, move, optimize=True)
    return revenue_change, residual_changes


def constrained_trust_region_step(
    base: np.ndarray,
    revenue_grad: np.ndarray,
    sensitivities: np.ndarray,
    residuals: np.ndarray,
    delta: float,
    radius: float,
    quadratic_penalty: float,
    solver_tolerance: float = 1e-10,
    max_iterations: int = 500,
    envelope_model: dict | None = None,
) -> dict:
    """Solve the local feasible revenue-descent QP.

    The move is constrained to the product-simplex tangent space, the
    coordinatewise trust region, and every supplied linearized equilibrium
    constraint.  This function only constructs a proposal: the caller must
    re-solve the fixed-marginal LPs and independently verify the resulting
    policy before accepting it.
    """
    base = np.asarray(base, dtype=np.float64)
    revenue_grad = np.asarray(revenue_grad, dtype=np.float64)
    sensitivities = np.asarray(sensitivities, dtype=np.float64)
    residuals = np.asarray(residuals, dtype=np.float64)
    if base.ndim != 2 or revenue_grad.shape != base.shape:
        raise ValueError("base and revenue gradient must have shape [bidder, action]")
    if sensitivities.ndim != 3 or sensitivities.shape[1:] != base.shape:
        raise ValueError("sensitivities must have shape [constraint, bidder, action]")
    if residuals.shape != (sensitivities.shape[0],):
        raise ValueError("one current residual is required per constraint")
    if radius <= 0 or quadratic_penalty <= 0 or solver_tolerance <= 0:
        raise ValueError("radius, quadratic penalty, and tolerance must be positive")
    if np.any(base < -solver_tolerance) or not np.allclose(
        base.sum(axis=1), 1.0, atol=solver_tolerance, rtol=0.0
    ):
        raise ValueError("base must lie in the product of probability simplices")

    bidders, actions = base.shape
    move_size = base.size
    epigraph_size = 0 if envelope_model is None else int(envelope_model["epigraph_size"])
    size = move_size + epigraph_size
    gradient = center_simplex_blocks(revenue_grad).reshape(-1)
    linearized_slack = float(delta) - residuals
    # A feasible base makes the zero move feasible.  Tiny negative slack can
    # arise from independent verification/LP roundoff and is clipped only at
    # the solver tolerance, never at an economically material scale.
    if np.min(linearized_slack) < -solver_tolerance:
        raise ValueError("hard feasible-direction step requires a feasible base")
    linearized_slack = np.maximum(linearized_slack, 0.0)

    equality = np.zeros((bidders, size), dtype=np.float64)
    for bidder in range(bidders):
        equality[bidder, bidder * actions:(bidder + 1) * actions] = 1.0
    constraints = [LinearConstraint(equality, np.zeros(bidders), np.zeros(bidders))]
    if envelope_model is None and sensitivities.shape[0]:
        sensitivity_rows = np.zeros((sensitivities.shape[0], size), dtype=np.float64)
        sensitivity_rows[:, :move_size] = sensitivities.reshape(sensitivities.shape[0], -1)
        constraints.append(
            LinearConstraint(
                sensitivity_rows,
                np.full(sensitivities.shape[0], -np.inf),
                linearized_slack,
            )
        )
    elif envelope_model is not None:
        base_coefficients = np.asarray(envelope_model["base_coefficients"], dtype=np.float64)
        beta_matrix = np.asarray(envelope_model["beta_matrix"], dtype=np.float64)
        active_rows = np.asarray(envelope_model["active_derivative_rows"], dtype=np.float64)
        active_indices = np.asarray(envelope_model["active_epigraph_indices"], dtype=np.int64)
        if base_coefficients.shape != (sensitivities.shape[0], move_size):
            raise ValueError("envelope base coefficients have the wrong shape")
        if beta_matrix.shape != (sensitivities.shape[0], epigraph_size):
            raise ValueError("envelope beta coefficients have the wrong shape")
        envelope_rows = np.c_[base_coefficients, beta_matrix]
        constraints.append(
            LinearConstraint(
                envelope_rows, np.full(sensitivities.shape[0], -np.inf), linearized_slack
            )
        )
        tie_rows = np.zeros((len(active_indices), size), dtype=np.float64)
        tie_rows[:, :move_size] = active_rows
        tie_rows[np.arange(len(active_indices)), move_size + active_indices] = -1.0
        constraints.append(
            LinearConstraint(tie_rows, np.full(len(active_indices), -np.inf), np.zeros(len(active_indices)))
        )
    lower = np.r_[np.maximum(-float(radius), -base.reshape(-1)), np.full(epigraph_size, -np.inf)]
    upper = np.r_[np.full(move_size, float(radius), dtype=np.float64), np.full(epigraph_size, np.inf)]

    def objective(move: np.ndarray) -> float:
        primal_move = move[:move_size]
        return float(
            gradient @ primal_move + 0.5 * quadratic_penalty * (primal_move @ primal_move)
        )

    def jacobian(move: np.ndarray) -> np.ndarray:
        return np.r_[gradient + quadratic_penalty * move[:move_size], np.zeros(epigraph_size)]

    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message="Values in x were outside bounds during a minimize step, clipping to bounds",
            category=RuntimeWarning,
            module=r"scipy\.optimize\._slsqp_py",
        )
        result = minimize(
            objective,
            np.zeros(size, dtype=np.float64),
            jac=jacobian,
            method="SLSQP",
            bounds=Bounds(lower, upper),
            constraints=constraints,
            options={"ftol": solver_tolerance, "maxiter": int(max_iterations), "disp": False},
        )
    if not result.success:
        raise RuntimeError(f"trust-region QP failed: {result.message}")
    raw_solution = np.asarray(result.x, dtype=np.float64)
    move = raw_solution[:move_size].reshape(base.shape)
    trial = base + move
    # Repair only floating-point noise.  A material violation is a failed QP,
    # not a candidate that may be silently projected onto another point.
    tangent_error = float(np.max(np.abs(move.sum(axis=1))))
    nonnegative_error = float(max(0.0, -np.min(trial)))
    if envelope_model is None:
        linearized_changes = np.einsum("rja,ja->r", sensitivities, move, optimize=True)
    else:
        epigraph = raw_solution[move_size:]
        linearized_changes = (
            np.asarray(envelope_model["base_coefficients"]) @ move.reshape(-1)
            + np.asarray(envelope_model["beta_matrix"]) @ epigraph
        )
    constraint_error = float(
        max(0.0, np.max(residuals + linearized_changes - float(delta), initial=-np.inf))
    )
    validation_tolerance = max(20.0 * solver_tolerance, 1e-9)
    if max(tangent_error, nonnegative_error, constraint_error) > validation_tolerance:
        raise RuntimeError("trust-region QP returned a materially infeasible move")
    trial = np.maximum(trial, 0.0)
    trial /= trial.sum(axis=1, keepdims=True)
    move = trial - base
    predicted_revenue_change = float(np.sum(revenue_grad * move))
    if envelope_model is None:
        predicted_residual_changes = np.einsum(
            "rja,ja->r", sensitivities, move, optimize=True
        )
    else:
        active_rows = np.asarray(envelope_model["active_derivative_rows"])
        active_indices = np.asarray(envelope_model["active_epigraph_indices"])
        directional = active_rows @ move.reshape(-1)
        epigraph_exact = np.full(epigraph_size, -np.inf, dtype=np.float64)
        np.maximum.at(epigraph_exact, active_indices, directional)
        predicted_residual_changes = (
            np.asarray(envelope_model["base_coefficients"]) @ move.reshape(-1)
            + np.asarray(envelope_model["beta_matrix"]) @ epigraph_exact
        )
    return {
        "trial": trial,
        "move": move,
        "predicted_revenue_change": predicted_revenue_change,
        "predicted_residual_changes": predicted_residual_changes,
        "objective": float(result.fun),
        "iterations": int(result.nit),
        "radius": float(radius),
        "quadratic_penalty": float(quadratic_penalty),
        "linearized_constraint_max": float(
            np.max(residuals + predicted_residual_changes, initial=-np.inf)
        ),
        "move_linf": float(np.max(np.abs(move))),
        "move_l2": float(np.linalg.norm(move)),
        "tie_robust_envelope": bool(envelope_model is not None),
    }


def filter_dominates(left: tuple[float, float], right: tuple[float, float], tolerance: float = 0.0) -> bool:
    """Whether left weakly improves revenue and violation and improves one."""
    return (
        left[0] <= right[0] + tolerance
        and left[1] <= right[1] + tolerance
        and (left[0] < right[0] - tolerance or left[1] < right[1] - tolerance)
    )
