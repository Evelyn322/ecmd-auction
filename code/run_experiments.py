"""Run the main Table 1 search or the fixed-method ECMD comparison."""
from __future__ import annotations

import os
for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_name] = "1"
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import json
from pathlib import Path
import time
import numpy as np

from artifacts import atomic_write_json, file_hash
from auction_models import CompactAuction, independent_verify
from ecmd import METHODS, independent_metrics, make_initial_bank, run_method
from experiment_utils import atomic_arrays, load_game, generate_classical_game
import table1_search

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def reject_verifier_errors(records):
    for row in records:
        error = str(row.get("error", "")).lower()
        if "verifier" in error and "disagree" in error:
            raise AssertionError("Independent verification disagreed: " + error)


def run_table1(output, smoke, workers, selected_cases=None):
    config = table1_search.config(smoke)
    if selected_cases:
        config['cases'] = selected_cases
    config['initialization_source'] = 'generated'
    atomic_write_json(output / "config.json", config)
    cases = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(table1_search.run_case, str(output), mechanism, n, config)
                for mechanism, n in config["cases"]]
        for job in as_completed(jobs):
            case = job.result(); reject_verifier_errors(case["failures"]); cases.append(case)
            print(f"DONE {case['mechanism']} n={case['n']}", flush=True)
    rows = []
    for case in sorted(cases, key=lambda x: (x["mechanism"], x["n"])):
        for row in case["rows"]:
            if not row["found"]:
                continue
            rows.append({k: row[k] for k in ["mechanism", "n", "delta", "reference_revenue", "revenue", "gap", "downside_percent"]} | {"source_type": "search"})
    # This known zero-revenue SPA equilibrium is an analytic control, not a search result.
    for n in range(2, 7):
        game = CompactAuction(n, 21, "second_price")
        reference = independent_verify(game, game.truthful_policy())["revenue"]
        q = np.zeros((n, 21, 21)); q[:, :, 0] = 1.; q[0] = 0.; q[0, :, -1] = 1.
        metric = independent_verify(game, q)
        assert metric["revenue"] == 0. and metric["gap"] <= 1e-14
        for delta in config["deltas"]:
            rows.append(dict(mechanism="second_price", n=n, delta=delta,
                reference_revenue=reference, revenue=0., gap=metric["gap"], downside_percent=100., source_type="analytic"))
    write_csv(output / "curves.csv", rows)
    atomic_write_json(output / "summary.json", dict(cases=cases, rows=rows, smoke=smoke))


def run_fixed(output, smoke):
    config = read(ROOT / "configs/fixed_methods.json")
    if smoke:
        config["evaluation"]["deltas"] = [.001, .005, .025]
        config["search"].update(seeds=[0], attempts_per_delta=2)
        config["initialization"].update(random_marginals=0, truth_constant_mix_weights=[],
            constant_action_fractions=[0., 1.], shade_factors=[1.], shift_steps=[],
            pool_threshold_indices=[], asymmetric_mixes=[])
    atomic_write_json(output / "config.json", config)
    deltas = config["evaluation"]["deltas"]; repeat_rows = []
    for mechanism in config["mechanisms"]:
        if mechanism == 'regretnet_seed00':
            game_path = ROOT / 'data/games/regretnet_seed00.npz'
            game = load_game(game_path)
            reference_q = game.truthful_policy()[0]
            inputs = {game_path.relative_to(ROOT).as_posix(): file_hash(game_path)}
            reference_kind = 'grid_quantized_truthful'
        else:
            points = config['evaluation']['type_grid_points']
            n = config['evaluation']['num_bidders']
            if config['evaluation']['report_grid_points'] != points:
                raise ValueError('Classical experiments require matching type/report grids')
            game = generate_classical_game(mechanism, n, points)
            inputs = {}
            if mechanism == 'first_price':
                reference_q, _ = table1_search.symmetric_reference(CompactAuction(n, points, mechanism))
                reference_kind = 'generated_finite_symmetric_approximate_equilibrium'
            else:
                reference_q = game.truthful_policy()[0]
                reference_kind = 'finite_truthful'
        reference = independent_metrics(game, reference_q)
        bank, failures = make_initial_bank(game, config, reference_q)
        reject_verifier_errors(failures)
        for method in METHODS:
            for seed in config["search"]["seeds"]:
                folder = output / mechanism / method / f"seed_{seed}"
                candidates, summary = run_method(game, bank, method, "min",
                    seed + config["search"]["search_seed"], config)
                reject_verifier_errors(summary["attempts"])
                policies, selected_deltas, rows = [], [], []
                for delta, index in zip(deltas, summary["best_indices"]):
                    row = dict(mechanism=mechanism, method=method, seed=seed, delta=delta,
                        reference_revenue=reference["revenue"], reference_gap=reference["gap"],
                        found=index is not None, revenue=None, gap=None, normalized_change=None)
                    if index is not None:
                        q = candidates[index]["q"]; metric = independent_metrics(game, q)
                        other = game.metrics(q)
                        assert abs(metric["revenue"] - float(other["expected_revenue"][0])) < 1e-9
                        assert abs(metric["gap"] - float(other["gap_interim"][0])) < 1e-9
                        assert metric["gap"] <= delta
                        row.update(revenue=metric["revenue"], gap=metric["gap"],
                            normalized_change=max(0., reference["revenue"]-metric["revenue"])/reference["revenue"])
                        policies.append(q); selected_deltas.append(delta)
                    rows.append(row); repeat_rows.append(row)
                if policies:
                    qs = np.asarray(policies)
                    atomic_arrays(folder / "policies.npz", q=qs,
                        z=np.einsum("ik,sika->sia", game.priors, qs), deltas=np.asarray(selected_deltas),
                        values=game.value_grids, priors=game.priors, actions=game.action_grid)
                atomic_write_json(folder / "summary.json", dict(rows=rows, search=summary,
                    initialization_failures=failures, initialization_source='generated',
                    input_sha256=inputs, reference_kind=reference_kind))
                print(f"DONE {mechanism} {method} seed={seed}", flush=True)
    curves = []
    for mechanism in config["mechanisms"]:
        for method in METHODS:
            for delta in deltas:
                group = [r for r in repeat_rows if r["mechanism"] == mechanism and r["method"] == method and r["delta"] == delta]
                valid = [r for r in group if r["found"]]
                values = [r["normalized_change"] for r in valid]
                curves.append(dict(direction="min", mechanism=mechanism, method=method, delta=delta,
                    valid_repeats=len(valid), planned_repeats=len(group), reference_revenue=group[0]["reference_revenue"],
                    reference_gap=group[0]["reference_gap"], median=float(np.median(values)) if values else None,
                    q25=float(np.quantile(values, .25)) if values else None,
                    q75=float(np.quantile(values, .75)) if values else None,
                    revenue_median=float(np.median([r["revenue"] for r in valid])) if valid else None))
    write_csv(output / "curves.csv", curves)
    write_csv(output / "per_seed.csv", repeat_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=["table1", "fixed"])
    parser.add_argument("--smoke", action="store_true", help="Small diagnostic budget; not the full paper experiment.")
    parser.add_argument("--workers", type=int, default=1, help="Parallel cases for table1.")
    parser.add_argument('--case', action='append', metavar='MECHANISM:N',
        help='Run selected Table 1 search cases; repeat to select more. Example: first_price:2')
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    cases = None
    if args.case:
        if args.experiment != 'table1':
            parser.error('--case applies to table1 only')
        try:
            cases = [value.split(':') for value in args.case]
            cases = [[mechanism, int(n)] for mechanism, n in cases]
        except ValueError:
            parser.error('--case must have the form MECHANISM:N')
        allowed = table1_search.config(False)['cases']
        if any(case not in allowed for case in cases) or len({tuple(case) for case in cases}) != len(cases):
            parser.error('--case must select distinct cases from configs/table1.json')
    output = (args.output or ROOT / "results" / (args.experiment + ("_smoke" if args.smoke else "_full"))).resolve()
    if not output.is_relative_to(ROOT / "results"):
        parser.error("output must be inside results/")
    if output.exists():
        raise FileExistsError("Use a new --output directory: " + str(output))
    output.mkdir(parents=True)
    started = time.perf_counter()
    if args.experiment == "table1":
        run_table1(output, args.smoke, args.workers, cases)
    else:
        run_fixed(output, args.smoke)
    print(f"Saved {output.relative_to(ROOT)} ({time.perf_counter()-started:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
