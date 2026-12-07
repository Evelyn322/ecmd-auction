"""Independent finite-game revenue and full-report-domain deviation evaluation."""
from __future__ import annotations
from itertools import product
from typing import Any
import numpy as np


class NumpyFiniteGameVerifier:
    """Verify independent conditional strategies in an N-player finite game."""

    VERSION = "numpy-explicit-finite-game/1.2.0"
    NUMERICAL_GAP_TOLERANCE = 1e-10

    def __init__(
        self,
        value_grids: np.ndarray,
        priors: np.ndarray,
        action_grid: np.ndarray,
        allocation: np.ndarray,
        payments: np.ndarray,
    ) -> None:
        self.value_grids = np.asarray(value_grids, dtype=np.float64)
        self.priors = np.asarray(priors, dtype=np.float64)
        self.action_grid = np.asarray(action_grid, dtype=np.float64)
        self.allocation = np.asarray(allocation, dtype=np.float64)
        self.payments = np.asarray(payments, dtype=np.float64)
        if self.value_grids.ndim != 2 or self.value_grids.shape[0] < 2:
            raise ValueError("value_grids must have shape [N, K], with N >= 2")
        self.num_bidders, self.num_types = self.value_grids.shape
        if self.priors.shape != self.value_grids.shape:
            raise ValueError("priors must have shape [N, K]")
        if self.action_grid.ndim != 1 or self.action_grid.size < 2:
            raise ValueError("action_grid must be one-dimensional with A >= 2")
        self.num_actions = int(self.action_grid.size)
        outcome_shape = (self.num_actions,) * self.num_bidders + (self.num_bidders,)
        if self.allocation.shape != outcome_shape or self.payments.shape != outcome_shape:
            raise ValueError(f"allocation and payments must have shape {outcome_shape}")
        if not all(np.all(np.isfinite(x)) for x in (
            self.value_grids, self.priors, self.action_grid, self.allocation, self.payments
        )):
            raise ValueError("game arrays must be finite")
        if np.any(self.priors < 0.0):
            raise ValueError("priors must be nonnegative")
        if not np.array_equal(self.priors.sum(axis=1), np.ones(self.num_bidders)):
            if not np.allclose(self.priors.sum(axis=1), 1.0, atol=1e-14, rtol=0.0):
                raise ValueError("each prior must sum to one; priors are not normalized implicitly")
        if np.any(self.allocation < 0.0) or np.any(self.allocation > 1.0):
            raise ValueError("allocation probabilities must lie in [0, 1]")
        if np.any(self.allocation.sum(axis=-1) > 1.0 + 1e-12):
            raise ValueError("single-item allocations are infeasible")
        if np.any(self.payments < 0.0):
            raise ValueError("payments must be nonnegative")
        self._profiles = tuple(product(range(self.num_actions), repeat=self.num_bidders))
        self.truth_action_indices = self._nearest_lower_tie_indices()

    @classmethod
    def from_game(cls, game: Any) -> "NumpyFiniteGameVerifier":
        """Copy arrays from a game-like object without importing its implementation."""
        return cls(
            game.value_grids, game.priors, game.action_grid,
            game.allocation, game.payments,
        )

    def _nearest_lower_tie_indices(self) -> np.ndarray:
        result = np.empty((self.num_bidders, self.num_types), dtype=np.int64)
        for bidder in range(self.num_bidders):
            for type_index, value in enumerate(self.value_grids[bidder]):
                distances = np.abs(self.action_grid - value)
                best_distance = np.min(distances)
                tied = np.flatnonzero(distances == best_distance)
                tied_actions = self.action_grid[tied]
                result[bidder, type_index] = tied[np.argmin(tied_actions)]
        return result

    def truthful_policy(self, batch_size: int = 1) -> np.ndarray:
        policy = np.zeros(
            (batch_size, self.num_bidders, self.num_types, self.num_actions),
            dtype=np.float64,
        )
        for bidder in range(self.num_bidders):
            policy[:, bidder, np.arange(self.num_types), self.truth_action_indices[bidder]] = 1.0
        return policy

    def utility_tensor(self, bidder: int) -> np.ndarray:
        """Return u_i(v_i, a_1, ..., a_N) for mask construction/audits."""
        if not 0 <= bidder < self.num_bidders:
            raise ValueError("bidder index out of range")
        values = self.value_grids[bidder].reshape(
            (self.num_types,) + (1,) * self.num_bidders
        )
        return values * self.allocation[..., bidder][None] - self.payments[..., bidder][None]

    def _as_batched_policy(self, policy: np.ndarray) -> np.ndarray:
        policy = np.asarray(policy, dtype=np.float64)
        if policy.ndim == 3:
            policy = policy[None, ...]
        expected = (self.num_bidders, self.num_types, self.num_actions)
        if policy.ndim != 4 or policy.shape[1:] != expected:
            raise ValueError(f"policy must have shape [batch, {expected[0]}, {expected[1]}, {expected[2]}]")
        if policy.shape[0] == 0:
            raise ValueError("policy batch must contain at least one candidate")
        return policy

    def _positive_prior_max(self, values: np.ndarray) -> np.ndarray:
        """Max over bidder/type entries that have positive prior probability."""
        positive = self.priors > 0.0
        return np.max(np.where(positive[None], values, -np.inf), axis=(1, 2))

    def probability_certificate(
        self,
        policy: np.ndarray,
        *,
        joint_strategy: np.ndarray | None = None,
        action_mask: np.ndarray | None = None,
    ) -> dict[str, np.ndarray]:
        policy = self._as_batched_policy(policy)
        batch = policy.shape[0]
        finite = np.all(np.isfinite(policy), axis=(1, 2, 3))
        safe = np.where(np.isfinite(policy), policy, 0.0)
        row_sum_error = np.max(np.abs(safe.sum(axis=-1) - 1.0), axis=(1, 2))
        minimum_probability = np.min(safe, axis=(1, 2, 3))
        implied_joint = safe * self.priors[None, :, :, None]
        marginal_error = np.max(
            np.abs(implied_joint.sum(axis=-1) - self.priors[None, :, :]), axis=(1, 2)
        )
        joint_consistency_error = np.zeros(batch, dtype=np.float64)
        minimum_joint_probability = np.zeros(batch, dtype=np.float64)
        if joint_strategy is not None:
            supplied = self._as_batched_policy(joint_strategy)
            if supplied.shape[0] != batch:
                raise ValueError("joint_strategy batch size must match policy batch size")
            minimum_joint_probability = np.min(supplied, axis=(1, 2, 3))
            joint_consistency_error = np.max(np.abs(supplied - implied_joint), axis=(1, 2, 3))
            marginal_error = np.maximum(
                marginal_error,
                np.max(np.abs(supplied.sum(axis=-1) - self.priors[None]), axis=(1, 2)),
            )
            finite &= np.all(np.isfinite(supplied), axis=(1, 2, 3))
        masked_mass = np.zeros(batch, dtype=np.float64)
        if action_mask is not None:
            mask = np.asarray(action_mask, dtype=bool)
            if mask.ndim == 3:
                mask = np.broadcast_to(mask, policy.shape)
            if mask.shape != policy.shape:
                raise ValueError("action_mask must have shape [N,K,A] or [batch,N,K,A]")
            if np.any(mask.sum(axis=-1) == 0):
                raise ValueError("every action_mask row must allow at least one action")
            masked_mass = np.max(np.where(mask, 0.0, np.abs(safe)), axis=(1, 2, 3))
        return {
            "finite_policy": finite,
            "row_sum_error": row_sum_error,
            "minimum_probability": minimum_probability,
            "type_marginal_error": marginal_error,
            "joint_consistency_error": joint_consistency_error,
            "minimum_joint_probability": minimum_joint_probability,
            "masked_probability_mass": masked_mass,
            "implied_joint_strategy": implied_joint,
        }

    def bid_distributions(self, policy: np.ndarray) -> np.ndarray:
        policy = self._as_batched_policy(policy)
        return np.sum(policy * self.priors[None, :, :, None], axis=2)

    def conditional_action_utilities(self, policy: np.ndarray) -> np.ndarray:
        policy = self._as_batched_policy(policy)
        bid_dist = self.bid_distributions(policy)
        result = np.zeros_like(policy)
        for batch in range(policy.shape[0]):
            for bidder in range(self.num_bidders):
                opponents = [i for i in range(self.num_bidders) if i != bidder]
                for type_index, value in enumerate(self.value_grids[bidder]):
                    for own_action in range(self.num_actions):
                        total = 0.0
                        for opponent_actions in product(range(self.num_actions), repeat=len(opponents)):
                            profile = [0] * self.num_bidders
                            profile[bidder] = own_action
                            probability = 1.0
                            for opponent, action in zip(opponents, opponent_actions):
                                profile[opponent] = action
                                probability *= bid_dist[batch, opponent, action]
                            index = tuple(profile) + (bidder,)
                            utility = value * self.allocation[index] - self.payments[index]
                            total += probability * utility
                        result[batch, bidder, type_index, own_action] = total
        return result

    def _outcome_expectations(
        self, policy: np.ndarray, bid_dist: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        batch_size = policy.shape[0]
        revenue = np.zeros(batch_size, dtype=np.float64)
        welfare = np.zeros(batch_size, dtype=np.float64)
        for batch in range(batch_size):
            for profile in self._profiles:
                profile_probability = np.prod([
                    bid_dist[batch, bidder, action]
                    for bidder, action in enumerate(profile)
                ])
                revenue[batch] += profile_probability * np.sum(self.payments[profile])
                for bidder, action in enumerate(profile):
                    own_action_mass = self.priors[bidder] * policy[batch, bidder, :, action]
                    opponent_probability = np.prod([
                        bid_dist[batch, other, profile[other]]
                        for other in range(self.num_bidders) if other != bidder
                    ])
                    welfare[batch] += (
                        opponent_probability
                        * self.allocation[profile + (bidder,)]
                        * np.dot(own_action_mass, self.value_grids[bidder])
                    )
        return revenue, welfare

    def metrics(self, policy: np.ndarray, *, action_mask: np.ndarray | None = None) -> dict[str, np.ndarray]:
        policy = self._as_batched_policy(policy)
        action_utilities = self.conditional_action_utilities(policy)
        current = np.sum(policy * action_utilities, axis=-1)
        best = np.max(action_utilities, axis=-1)
        raw_gap_by_type = best - current
        negative_gap_error = self._positive_prior_max(np.maximum(-raw_gap_by_type, 0.0))
        gap_by_type = np.where(
            (raw_gap_by_type < 0.0)
            & (raw_gap_by_type >= -self.NUMERICAL_GAP_TOLERANCE),
            0.0,
            raw_gap_by_type,
        )
        gap_by_bidder = np.sum(gap_by_type * self.priors[None], axis=-1)
        truth_utilities = np.take_along_axis(
            action_utilities, self.truth_action_indices[None, :, :, None], axis=-1
        )[..., 0]
        truth_delta = current - truth_utilities
        truth_regret = best - truth_utilities
        bid_dist = self.bid_distributions(policy)
        expected_revenue, expected_welfare = self._outcome_expectations(policy, bid_dist)
        expected_utilities = np.sum(current * self.priors[None], axis=-1)

        truthful = self.truthful_policy(policy.shape[0])
        truthful_bid_dist = self.bid_distributions(truthful)
        truthful_revenue, truthful_welfare = self._outcome_expectations(truthful, truthful_bid_dist)
        probability = self.probability_certificate(policy, action_mask=action_mask)
        gap_ex_ante = np.max(gap_by_bidder, axis=1)
        gap_interim = self._positive_prior_max(gap_by_type)
        truth_advantage_ex_ante = np.max(np.maximum(
            np.sum(truth_delta * self.priors[None], axis=-1), 0.0
        ), axis=1)
        truth_advantage_interim = self._positive_prior_max(
            np.maximum(truth_delta, 0.0)
        )
        truth_regret_ex_ante = np.max(
            np.sum(truth_regret * self.priors[None], axis=-1), axis=1
        )
        truth_regret_interim = self._positive_prior_max(truth_regret)
        metrics = {
            "action_utilities": action_utilities,
            "current_utility_by_type": current,
            "best_utility_by_type": best,
            "best_response_action_index": np.argmax(action_utilities, axis=-1),
            "gap_by_type": gap_by_type,
            "gap_by_bidder": gap_by_bidder,
            "gap_ex_ante": gap_ex_ante,
            "gap_interim": gap_interim,
            "G_EA_full": gap_ex_ante,
            "G_INT_full": gap_interim,
            "negative_gap_error": negative_gap_error,
            "truth_delta_by_type": truth_delta,
            "truth_advantage_by_type": np.maximum(truth_delta, 0.0),
            "truthful_utility_by_type": truth_utilities,
            "truth_advantage_by_bidder": np.maximum(
                np.sum(truth_delta * self.priors[None], axis=-1), 0.0
            ),
            "truth_advantage_ex_ante": truth_advantage_ex_ante,
            "truth_advantage_interim": truth_advantage_interim,
            "A_truth_EA_grid": truth_advantage_ex_ante,
            "A_truth_INT_grid": truth_advantage_interim,
            "truth_regret_by_type": truth_regret,
            "truth_regret_by_bidder": np.sum(truth_regret * self.priors[None], axis=-1),
            "truth_regret_ex_ante": truth_regret_ex_ante,
            "truth_regret_interim": truth_regret_interim,
            "R_tau_EA_grid": truth_regret_ex_ante,
            "R_tau_INT_grid": truth_regret_interim,
            "expected_revenue": expected_revenue,
            "truthful_revenue": truthful_revenue,
            "revenue_delta": expected_revenue - truthful_revenue,
            "revenue_abs_change": np.abs(expected_revenue - truthful_revenue),
            "revenue_loss": np.maximum(truthful_revenue - expected_revenue, 0.0),
            "expected_welfare": expected_welfare,
            "truthful_welfare": truthful_welfare,
            "welfare_delta": expected_welfare - truthful_welfare,
            "welfare_abs_change": np.abs(expected_welfare - truthful_welfare),
            "welfare_loss": np.maximum(truthful_welfare - expected_welfare, 0.0),
            "expected_utilities": expected_utilities,
            "row_sum_error": probability["row_sum_error"],
            "minimum_probability": probability["minimum_probability"],
            "type_marginal_error": probability["type_marginal_error"],
            "masked_probability_mass": probability["masked_probability_mass"],
        }
        if action_mask is not None:
            mask = np.asarray(action_mask, dtype=bool)
            if mask.ndim == 3:
                mask = np.broadcast_to(mask, policy.shape)
            restricted_best = np.max(np.where(mask, action_utilities, -np.inf), axis=-1)
            raw_restricted_gap = restricted_best - current
            restricted_negative_gap_error = self._positive_prior_max(
                np.maximum(-raw_restricted_gap, 0.0)
            )
            restricted_gap = np.where(
                (raw_restricted_gap < 0.0)
                & (raw_restricted_gap >= -self.NUMERICAL_GAP_TOLERANCE),
                0.0,
                raw_restricted_gap,
            )
            metrics["restricted_gap_by_type"] = restricted_gap
            metrics["restricted_gap_ex_ante"] = np.max(
                np.sum(restricted_gap * self.priors[None], axis=-1), axis=1
            )
            metrics["restricted_gap_interim"] = self._positive_prior_max(restricted_gap)
            metrics["G_EA_restricted"] = metrics["restricted_gap_ex_ante"]
            metrics["G_INT_restricted"] = metrics["restricted_gap_interim"]
            metrics["restricted_negative_gap_error"] = restricted_negative_gap_error
        return metrics

    def verify(
        self,
        policy: np.ndarray,
        *,
        gap_tolerance: float = 0.005,
        probability_tolerance: float = 1e-10,
        joint_strategy: np.ndarray | None = None,
        action_mask: np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Return metrics plus the only valid finite-game acceptance decision."""
        if not np.isfinite(gap_tolerance) or not np.isfinite(probability_tolerance):
            raise ValueError("tolerances must be finite")
        if gap_tolerance < 0.0 or probability_tolerance < 0.0:
            raise ValueError("tolerances must be nonnegative")
        probability = self.probability_certificate(
            policy, joint_strategy=joint_strategy, action_mask=action_mask
        )
        metrics = self.metrics(policy, action_mask=action_mask)
        probability_ok = (
            probability["finite_policy"]
            & (probability["minimum_probability"] >= 0.0)
            & (probability["minimum_joint_probability"] >= 0.0)
            & (probability["row_sum_error"] <= probability_tolerance)
            & (probability["type_marginal_error"] <= probability_tolerance)
            & (probability["joint_consistency_error"] <= probability_tolerance)
            & (probability["masked_probability_mass"] <= probability_tolerance)
        )
        audit_ok = metrics["negative_gap_error"] <= self.NUMERICAL_GAP_TOLERANCE
        if action_mask is not None:
            audit_ok &= (
                metrics["restricted_negative_gap_error"]
                <= self.NUMERICAL_GAP_TOLERANCE
            )
        accepted = probability_ok & audit_ok & (metrics["G_INT_full"] <= gap_tolerance)
        return {
            "verifier_version": self.VERSION,
            "deviation_domain": "all_finite_actions",
            "gap_tolerance": float(gap_tolerance),
            "probability_tolerance": float(probability_tolerance),
            "probability": probability,
            "metrics": metrics,
            "probability_ok": probability_ok,
            "audit_ok": audit_ok,
            "accepted": accepted,
        }
