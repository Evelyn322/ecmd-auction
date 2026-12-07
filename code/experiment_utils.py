"""Shared experiment input and initialization helpers."""
from __future__ import annotations
import os
from pathlib import Path
import tempfile
import numpy as np
from marginal_proposals import marginal_key
from finite_game import NumpyFiniteGameVerifier


def atomic_arrays(path: Path, **arrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=".arrays-", suffix=".npz", dir=path.parent)
    os.close(fd)
    try:
        np.savez_compressed(temporary, **arrays)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def policy_from_indices(indices: np.ndarray, n: int, k: int, j: int) -> np.ndarray:
    indices = np.asarray(indices, dtype=np.int64)
    if indices.shape != (k,):
        raise ValueError("deterministic policy indices have the wrong shape")
    q = np.zeros((n, k, j), dtype=np.float64)
    q[:, np.arange(k), indices] = 1.0
    return q


def policy_marginals(q: np.ndarray, priors: np.ndarray) -> np.ndarray:
    return np.einsum("ik,ikj->ij", priors, q, optimize=True)


def initial_marginals(game: NumpyFiniteGameVerifier, config: dict) -> tuple[list[np.ndarray], list[str]]:
    init = config["initialization"]
    n, k, j = game.num_bidders, game.num_types, game.num_actions
    truth = game.truthful_policy()[0]
    truth_z = policy_marginals(truth, game.priors)
    candidates: list[tuple[str, np.ndarray]] = [("truth", truth_z)]
    if "constant_action_fractions" in init:
        constant_actions = sorted(set(int(np.argmin(np.abs(game.action_grid-float(fraction))))
                                      for fraction in init["constant_action_fractions"]))
    else:
        constant_actions = range(j)
    for action in constant_actions:
        z = np.zeros((n, j), dtype=np.float64)
        z[:, action] = 1.0
        candidates.append((f"constant_{action}", z))
        for weight in init["truth_constant_mix_weights"]:
            candidates.append((f"truth_constant_{action}_mix_{weight}", (1-float(weight))*truth_z+float(weight)*z))
    truth_indices = game.truth_action_indices[0].copy()
    if not np.all(game.truth_action_indices == truth_indices[None]):
        raise ValueError("shared initialization rules require common bidder grids")
    if "shift_values" in init:
        shift_specs = [(float(value), int(round(float(value)/(game.action_grid[1]-game.action_grid[0]))))
                       for value in init["shift_values"]]
    else:
        shift_specs = [(int(shift), int(shift)) for shift in init["shift_steps"]]
    for label, shift in shift_specs:
        indices = np.clip(truth_indices+shift, 0, j-1)
        candidates.append((f"shift_{label}", policy_marginals(policy_from_indices(indices, n, k, j), game.priors)))
    for factor in init["shade_factors"]:
        targets = float(factor)*game.value_grids[0]
        indices = np.searchsorted(game.action_grid, targets+1e-12, side="right")-1
        indices = np.clip(indices, 0, j-1)
        candidates.append((f"shade_{factor}", policy_marginals(policy_from_indices(indices, n, k, j), game.priors)))
    thresholds = ([int(round(float(fraction)*(k-1))) for fraction in init["pool_threshold_fractions"]]
                  if "pool_threshold_fractions" in init else init["pool_threshold_indices"])
    for threshold in thresholds:
        indices = truth_indices.copy()
        indices[:int(threshold)] = 0
        candidates.append((f"pool_below_{threshold}", policy_marginals(policy_from_indices(indices, n, k, j), game.priors)))
    rng = np.random.default_rng(int(config["search"]["search_seed"]))
    for index in range(int(init["random_marginals"])):
        candidates.append((f"random_{index}", rng.dirichlet(np.full(j, 0.5), size=n)))
    unique: list[np.ndarray] = []
    labels: list[str] = []
    seen: set[str] = set()
    for label, z in candidates:
        z = np.maximum(np.asarray(z, dtype=np.float64), 0.0)
        z /= z.sum(axis=1, keepdims=True)
        key = marginal_key(z)
        if key not in seen:
            seen.add(key)
            labels.append(label)
            unique.append(z)
    return unique, labels


import numpy as np
from finite_game import NumpyFiniteGameVerifier


def load_game(path):
    with np.load(path, allow_pickle=False) as arrays:
        return NumpyFiniteGameVerifier(*(arrays[k].copy() for k in (
            "value_grids", "priors", "action_grid", "allocation", "payments")))


def generate_classical_game(mechanism, num_bidders=3, points=21):
    """Construct the finite auction from its rules, without saved game inputs."""
    from auction_models import CompactAuction
    model = CompactAuction(num_bidders, points, mechanism)
    profiles = np.indices((points,) * num_bidders).reshape(num_bidders, -1).T
    reports = model.action_grid[profiles]
    highest = reports.max(axis=1)
    allocation = (reports == highest[:, None]).astype(float)
    allocation /= allocation.sum(axis=1, keepdims=True)
    allocation *= (highest >= model.reserve)[:, None]
    price = (highest if mechanism == "first_price" else
             np.maximum(model.reserve, np.partition(reports, -2, axis=1)[:, -2]))
    shape = (points,) * num_bidders + (num_bidders,)
    return NumpyFiniteGameVerifier(model.value_grids, model.priors, model.action_grid,
        allocation.reshape(shape), (allocation * price[:, None]).reshape(shape))


import numpy as np


def evaluate(game,q,derivatives=False):
    n,k,a=q.shape
    if n!=3:raise ValueError("three bidders required")
    z=np.einsum('ik,ika->ia',game.priors,q)
    utilities=np.empty_like(q); derivative={}
    for i in range(n):
        others=[j for j in range(n) if j!=i]
        x=np.moveaxis(game.allocation[...,i],i,0)
        p=np.moveaxis(game.payments[...,i],i,0)
        ex=np.einsum('abc,b,c->a',x,z[others[0]],z[others[1]],optimize=True)
        ep=np.einsum('abc,b,c->a',p,z[others[0]],z[others[1]],optimize=True)
        utilities[i]=game.value_grids[i,:,None]*ex-ep
        if derivatives:
            for ordinal,j in enumerate(others):
                expression='abc,c->ab' if ordinal==0 else 'abc,b->ac'
                weight=z[others[1-ordinal]]
                dx=np.einsum(expression,x,weight,optimize=True)
                dp=np.einsum(expression,p,weight,optimize=True)
                derivative[i,j]=game.value_grids[i,:,None,None]*dx[None]-dp[None]
    played=np.einsum('ika,ika->ik',q,utilities)
    deviations=utilities-played[...,None]
    payment=game.payments.sum(-1)
    revenue=float(np.einsum('abc,a,b,c',payment,*z,optimize=True))
    result={"revenue":revenue,"gap":float(max(0,deviations.max())),
            "deviations":deviations,"utilities":utilities,"z":z}
    if derivatives:
        m=q.size;jac=np.zeros((m,m));revgrad=np.empty_like(q)
        for i in range(n):
            row=slice(i*k*a,(i+1)*k*a)
            for h in range(k):
                r=slice((i*k+h)*a,(i*k+h+1)*a)
                jac[r,r]=-utilities[i,h][None,:]
            for j in range(n):
                if j==i:continue
                d=derivative[i,j]
                average=np.einsum('ka,kab->kb',q[i],d,optimize=True)
                block=(d-average[:,None,:])[:,:,None,:]*game.priors[j][None,None,:,None]
                jac[row,j*k*a:(j+1)*k*a]=block.reshape(k*a,k*a)
            others=[j for j in range(n) if j!=i]
            moved=np.moveaxis(payment,i,0)
            gradient=np.einsum('abc,b,c->a',moved,z[others[0]],z[others[1]],optimize=True)
            revgrad[i]=game.priors[i,:,None]*gradient
        result.update(jacobian=jac,revenue_gradient=revgrad)
    return result
