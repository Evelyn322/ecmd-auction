"""Global joint marginal proposals."""
from __future__ import annotations
import hashlib
import numpy as np


def verify_policy(game, q, delta, probability_tolerance=1e-10):
    cert = game.verify(q, gap_tolerance=float(delta), probability_tolerance=probability_tolerance,
                       joint_strategy=q*game.priors[:, :, None], action_mask=np.ones(q.shape, bool))
    if not np.all(cert["probability_ok"] & cert["audit_ok"]):
        raise AssertionError("independent probability/type/mask audit failed")
    return float(cert["metrics"]["expected_revenue"][0]), float(cert["metrics"]["G_INT_full"][0]), cert["metrics"]["gap_by_type"][0]


def ordinal_rng(seed, ordinal):
    raw = hashlib.sha256(f"joint-revenue-v1|proposal|{seed}|{ordinal}".encode()).digest()
    return np.random.Generator(np.random.PCG64(int.from_bytes(raw[:16], "little")))


def normalize_rows(z):
    z = np.maximum(np.asarray(z, float), 0)
    if np.any(z.sum(axis=1) == 0): raise ValueError("empty marginal row")
    return z/z.sum(axis=1, keepdims=True)


def joint_proposal(base, population, ordinal, config):
    """Joint jumps do not require a feasible single-bidder path."""
    rng = ordinal_rng(config["search_seed"], ordinal)
    N, A = base.shape
    step = float(rng.choice(config["joint_step_sizes"]))
    style = ordinal % 4
    if style == 0:
        target = np.zeros_like(base); target[:, 0] = 1
        weights = np.minimum(step*rng.uniform(.5, 1.5, size=N), 1)[:, None]
        z = (1-weights)*base+weights*target
    elif style == 1:
        z = base.copy()
        for i in range(N):
            source = int(rng.choice(A, p=base[i]/base[i].sum()))
            target = int(rng.choice([a for a in range(A) if a != source]))
            moved = min(float(base[i, source]), step)
            z[i, source] -= moved; z[i, target] += moved
    elif style == 2 and len(population) >= 2:
        selected = rng.choice(len(population), 2, replace=False)
        z = base+config["differential_weight"]*(population[selected[0]]-population[selected[1]])
        z += rng.normal(0, step, z.shape)
        z = normalize_rows(np.maximum(z, 0)+1e-15)
    else:
        z = (1-step)*base+step*rng.dirichlet(np.full(A, .5), size=N)
    # A tiny independent full-support injection avoids frozen zero coordinates.
    z = normalize_rows((1-1e-9)*z+1e-9*rng.dirichlet(np.ones(A), size=N))
    return z, {"style": style, "step": step, "changed_bidders": int(np.sum(np.sum(np.abs(z-base), axis=1)>1e-14))}


def marginal_key(z):
    return hashlib.sha256(np.ascontiguousarray(z, dtype="<f8").tobytes()).hexdigest()
