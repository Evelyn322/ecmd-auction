"""Compact classical-auction models and independent dynamic-programming evaluation."""
from __future__ import annotations
import numpy as np
from scipy.optimize import linprog
from coupling import solve_coupling_lp


class CompactAuction:
    def __init__(self, num_bidders, points=21, mechanism="myerson"):
        if num_bidders < 2 or points < 3 or points % 2 != 1:
            raise ValueError("n>=2 and an odd grid size >=3 required")
        if mechanism not in ("myerson", "second_price", "first_price"):
            raise ValueError(mechanism)
        self.num_bidders = int(num_bidders)
        self.num_types = self.num_actions = int(points)
        self.mechanism = mechanism
        self.reserve = .5 if mechanism == "myerson" else 0.
        self.action_grid = np.linspace(0., 1., points)
        self.value_grids = np.tile(self.action_grid, (num_bidders, 1))
        prior = np.ones(points)
        prior[[0, -1]] = .5
        prior /= prior.sum()
        self.priors = np.tile(prior, (num_bidders, 1))

    def truthful_policy(self):
        return np.tile(np.eye(self.num_actions), (self.num_bidders, 1, 1))

    def marginals(self, q):
        return np.sum(self.priors[:, :, None] * q, axis=1)

    def conditional_outcomes(self, z):
        """Integrate X/P using product polynomials for the number of ties."""
        n, a = self.num_bidders, self.num_actions
        cdf = np.cumsum(z, axis=1)
        lower = np.c_[np.zeros(n), cdf[:, :-1]]
        x, p = np.zeros((n, a)), np.zeros((n, a))
        for i in range(n):
            others = [j for j in range(n) if j != i]
            coefficients = np.ones((1, a))
            for j in others:
                nxt = np.zeros((len(coefficients) + 1, a))
                nxt[:-1] += coefficients * lower[j]
                nxt[1:] += coefficients * z[j]
                coefficients = nxt
            x[i] = np.sum(coefficients / np.arange(1, n + 1)[:, None], axis=0)
            if self.mechanism == "first_price":
                p[i] = self.action_grid * x[i]
            else:
                maximum_cdf = np.prod(cdf[others], axis=0)
                maximum_pmf = np.diff(np.r_[0., maximum_cdf])
                weighted = maximum_pmf * np.maximum(self.reserve, self.action_grid)
                unique_payment = np.r_[0., np.cumsum(weighted)[:-1]]
                tie_allocation = x[i] - np.prod(lower[others], axis=0)
                p[i] = unique_payment + self.action_grid * tie_allocation
        ineligible = self.action_grid < self.reserve
        x[:, ineligible] = p[:, ineligible] = 0.
        return x, p

    def utilities(self, z):
        x, p = self.conditional_outcomes(z)
        return self.value_grids[:, :, None] * x[:, None, :] - p[:, None, :]

    def revenue(self, z):
        return float(np.sum(z * self.conditional_outcomes(z)[1]))

    def metrics(self, q):
        z = self.marginals(q)
        u = self.utilities(z)
        gaps = np.maximum(u.max(-1) - np.sum(q * u, axis=-1), 0.)
        return {"revenue": self.revenue(z), "gap": float(gaps.max()), "gaps": gaps,
                "z": z, "utilities": u}

    def recover(self, z, config):
        utilities = self.utilities(z)
        records = [solve_coupling_lp(self.priors[i], z[i], utilities[i], config)
                   for i in range(self.num_bidders)]
        q = np.asarray([r["q"] for r in records])
        metrics = self.metrics(q)
        if np.max(np.abs(metrics["z"] - z)) > 1e-8:
            raise AssertionError("fixed marginal recovery changed the target")
        return q, metrics, records


def independent_verify(game, q):
    """Full finite-game gap verification, separate from search contractions."""
    q = np.asarray(q, dtype=float)
    n, a = game.num_bidders, game.num_actions
    if q.shape != (n, game.num_types, a) or not np.isfinite(q).all():
        raise ValueError("invalid policy shape or nonfinite probabilities")
    row_error = float(np.max(np.abs(q.sum(-1) - 1)))
    if q.min() < -1e-10 or row_error > 1e-9:
        raise ValueError("illegal conditional probabilities")
    # Deliberately form marginals independently of game.marginals.
    distributions = np.asarray([game.priors[i] @ q[i] for i in range(n)])
    utilities = np.zeros_like(q)
    for i in range(n):
        opponents = [j for j in range(n) if j != i]
        # state[m,t] = probability opponent maximum is report m, with t ties.
        state = np.zeros((a, n + 1))
        state[:, 1] = distributions[opponents[0]]
        for j in opponents[1:]:
            dist = distributions[j]
            lower = np.r_[0., np.cumsum(dist)[:-1]]
            mass = state.sum(axis=1)
            nxt = state * lower[:, None]
            nxt[:, 1:] += state[:, :-1] * dist[:, None]
            nxt[:, 1] += dist * np.r_[0., np.cumsum(mass)[:-1]]
            state = nxt
        for b, report in enumerate(game.action_grid):
            if report < game.reserve:
                continue
            tied_win = float(np.sum(state[b, 1:] / np.arange(2, n + 2)))
            below_mass = state[:b].sum(axis=1)
            allocation = float(below_mass.sum()) + tied_win
            if game.mechanism == "first_price":
                payment = report * allocation
            else:
                payment = float(below_mass @ np.maximum(game.reserve, game.action_grid[:b]))
                payment += report * tied_win
            utilities[i, :, b] = game.value_grids[i] * allocation - payment
    gaps = np.maximum(utilities.max(-1) - np.sum(q * utilities, axis=-1), 0.)
    # Separate revenue calculation: DP over the highest and second-highest
    # reports, starting after the first two bidders. A tie sets second=highest.
    top2 = np.zeros((a, a))
    for b in range(a):
        for c in range(a):
            top2[max(b, c), min(b, c)] += distributions[0, b] * distributions[1, c]
    for j in range(2, n):
        nxt = np.zeros_like(top2)
        for highest in range(a):
            for second in range(highest + 1):
                mass = top2[highest, second]
                nxt[highest, second] += mass * distributions[j, :second + 1].sum()
                for b in range(second + 1, highest):
                    nxt[highest, b] += mass * distributions[j, b]
                for b in range(highest, a):
                    # highest=second=0 is already counted by the first term.
                    if b > second:
                        nxt[b, highest] += mass * distributions[j, b]
        top2 = nxt
    prices = (np.broadcast_to(game.action_grid[:, None], (a, a))
              if game.mechanism == "first_price" else
              np.broadcast_to(np.maximum(game.reserve, game.action_grid)[None, :], (a, a)))
    prices = np.where(game.action_grid[:, None] >= game.reserve, prices, 0.)
    if abs(top2.sum() - 1.) > 1e-8:
        raise AssertionError("top-two dynamic program lost probability")
    return {"revenue": float(np.sum(top2 * prices)), "gap": float(gaps.max()),
            "gaps": gaps, "utilities": utilities, "row_sum_error": row_error,
            "min_probability": float(q.min()),
            "min_interim_utility": float(np.min(np.sum(q * utilities, axis=-1)))}


def block_matrices(game, q, bidder, delta):
    """Affine full-deviation block LP, identical constraints to the tensor LP.

    Conditioning the moving bidder on each pure report gives exact affine
    coefficients, without differentiating or approximating the auction rule.
    """
    n, k, a = q.shape
    z = game.marginals(q)
    utilities = game.utilities(z)
    costs = np.zeros(a)
    derivatives = np.zeros((n, k, a, a))
    for report in range(a):
        fixed = z.copy()
        fixed[bidder] = 0.
        fixed[bidder, report] = 1.
        costs[report] = game.revenue(fixed)
        derivatives[..., report] = game.utilities(fixed)
    own = np.zeros((k, a, k, a))
    for t in range(k):
        own[t, :, t, :] = -utilities[bidder, t]
    matrices = [own.reshape(k * a, k * a)]
    rhs = [(delta - utilities[bidder]).ravel()]
    for other in range(n):
        if other == bidder:
            continue
        played = np.einsum("ka,kam->km", q[other], derivatives[other])
        difference = derivatives[other] - played[:, None, :]
        rows = difference[:, :, None, :] * game.priors[bidder][None, None, :, None]
        matrices.append(rows.reshape(k * a, k * a))
        rhs.append(np.full(k * a, delta))
    equality = np.kron(np.eye(k), np.ones((1, a)))
    return (np.outer(game.priors[bidder], costs).ravel(), np.concatenate(matrices),
            np.concatenate(rhs), equality)


def block_update(game, q, bidder, delta, config):
    c, matrix, rhs, eq = block_matrices(game, q, bidder, delta)
    result = linprog(c, A_ub=matrix, b_ub=rhs, A_eq=eq,
                     b_eq=np.ones(game.num_types), bounds=(0., 1.), method="highs-ds",
                     options={"primal_feasibility_tolerance": 1e-10,
                              "dual_feasibility_tolerance": 1e-10,
                              "time_limit": config["lp_time_limit_seconds"]})
    if not result.success:
        raise RuntimeError(f"block LP status {result.status}: {result.message}")
    candidate = q.copy()
    candidate[bidder] = np.maximum(result.x.reshape(q[bidder].shape), 0.)
    candidate[bidder] /= candidate[bidder].sum(-1, keepdims=True)
    # HiGHS may omit tiny matrix coefficients. Restore feasibility against the
    # original, unrounded inequalities by moving along this affine block line
    # toward the already feasible incumbent, as in the established tensor LP.
    current = q[bidder].ravel()
    proposed = candidate[bidder].ravel()
    alpha = 1.
    if np.max(matrix @ proposed - rhs) > 0.:
        old_values = matrix @ current
        directional = matrix @ (proposed - current)
        positive = directional > 0.
        if np.any(positive):
            alpha = float(np.min(np.maximum(rhs[positive] - old_values[positive], 0.)
                                 / directional[positive]))
        alpha = max(0., min(1., alpha) - 1e-8)
        candidate[bidder] = (current + alpha * (proposed-current)).reshape(q[bidder].shape)
    return candidate, {"bidder": int(bidder), "solver_status": int(result.status),
                       "iterations": int(result.nit), "inequality_count": len(rhs),
                       "affine_feasibility_repair_alpha": alpha}
