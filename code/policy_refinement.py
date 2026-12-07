"""Frozen RegretNet adapter and feasible policy-block refinement."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from auction_models import independent_verify, block_matrices
from coupling import marginal_revenue, marginal_utilities, solve_coupling_lp
from experiment_utils import load_game
from ecmd import independent_metrics


ROOT = Path(__file__).resolve().parents[1]


RAW = ROOT / "data/games"


class TensorAuction:
    def __init__(self):
        self.raw = load_game(RAW / "regretnet_seed00.npz")
        self.mechanism = "regretnet_seed00"
        for name in ("num_bidders", "num_types", "num_actions", "priors", "value_grids", "action_grid"):
            setattr(self, name, getattr(self.raw, name))

    def truthful_policy(self):
        return self.raw.truthful_policy()[0]

    def marginals(self, q):
        return np.sum(q * self.priors[:, :, None], axis=1)

    def utilities(self, z):
        return marginal_utilities(self.raw, z)

    def revenue(self, z):
        return marginal_revenue(self.raw, z)

    def recover(self, z, config):
        u = self.utilities(z)
        records = [solve_coupling_lp(self.priors[i], z[i], u[i], config)
                   for i in range(self.num_bidders)]
        q = np.asarray([r["q"] for r in records])
        return q, self.metrics(q), records

    def metrics(self, q):
        z = self.marginals(q)
        u = self.utilities(z)
        gaps = np.maximum(u.max(-1) - np.sum(q*u, axis=-1), 0.)
        return {"revenue": self.revenue(z), "gap": float(gaps.max()), "gaps": gaps}


def checked(game, q):
    independent = (independent_metrics(game.raw, q) if isinstance(game, TensorAuction)
                   else independent_verify(game, q))
    search = game.metrics(q)
    error = max(abs(search["revenue"]-independent["revenue"]),
                float(np.max(np.abs(search["gaps"]-independent["gaps"]))))
    if error > 1e-9:
        raise AssertionError("independent verifier disagrees with search")
    return independent, error


def scaled_block(game, q, bidder, config):
    delta = config["delta"] - config["margin"]
    c, matrix, rhs, eq = block_matrices(game, q, bidder, delta)
    scale = np.maximum(np.max(np.abs(matrix), axis=1), 1e-5)
    solved = linprog(c, A_ub=matrix/scale[:, None], b_ub=rhs/scale,
                    A_eq=eq, b_eq=np.ones(game.num_types), bounds=(0., 1.),
                    method="highs-ds", options={"primal_feasibility_tolerance": 1e-10,
                    "dual_feasibility_tolerance": 1e-10, "time_limit": 30.})
    if not solved.success:
        raise RuntimeError(f"block LP {solved.status}: {solved.message}")
    candidate = q.copy()
    candidate[bidder] = np.maximum(solved.x.reshape(q[bidder].shape), 0.)
    candidate[bidder] /= candidate[bidder].sum(-1, keepdims=True)
    diagnostic = {"bidder": int(bidder), "raw_lp_revenue_improvement": float(c@q[bidder].ravel()-solved.fun),
                  "raw_constraint_violation": float(np.max(matrix@candidate[bidder].ravel()-rhs)),
                  "lp_iterations": int(solved.nit), "repair_alpha": 1.}
    # The original unscaled constraints are affine along a one-bidder line.
    metric, _ = checked(game, candidate)
    if metric["gap"] > config["delta"]:
        current = q[bidder].ravel()
        direction = candidate[bidder].ravel()-current
        old = matrix@current
        change = matrix@direction
        positive = change > 0.
        alpha = min(1., float(np.min(np.maximum(rhs[positive]-old[positive], 0.)/change[positive]))) if positive.any() else 1.
        alpha = max(0., alpha-1e-8)
        candidate[bidder] = (current+alpha*direction).reshape(q[bidder].shape)
        diagnostic["repair_alpha"] = alpha
    return candidate, diagnostic


def polish(game, q, rng, config):
    metric, _ = checked(game, q)
    if metric["gap"] > config["delta"]:
        raise ValueError("polish requires a verified feasible start")
    trace = []
    stable = 0
    for sweep in range(config["max_sweeps"]):
        old = metric["revenue"]
        for bidder in rng.permutation(game.num_bidders):
            candidate, detail = scaled_block(game, q, int(bidder), config)
            other, _ = checked(game, candidate)
            accepted = (other["gap"] <= config["delta"]
                        and other["revenue"] < metric["revenue"]-1e-12)
            trace.append(dict(sweep=sweep, **detail, accepted=accepted,
                              candidate_revenue=other["revenue"], candidate_gap=other["gap"]))
            if accepted:
                q, metric = candidate, other
        stable = stable+1 if old-metric["revenue"] <= config["block_improvement_tolerance"] else 0
        if stable >= 2:
            break
    return q, trace, stable >= 2


def audit_blocks(game, q, config):
    initial, _ = checked(game, q)
    audits = []
    for i in range(game.num_bidders):
        candidate, detail = scaled_block(game, q, i, config)
        metric, _ = checked(game, candidate)
        audits.append(dict(**detail, verified_revenue_improvement=initial["revenue"]-metric["revenue"],
                           verified_gap=metric["gap"]))
    maximum = max(max(0., r["raw_lp_revenue_improvement"]) for r in audits)
    return {"maximum_raw_lp_improvement": maximum,
            "coordinatewise_stable": maximum <= config["audit_tolerance"], "bidders": audits}
