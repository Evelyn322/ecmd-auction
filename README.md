# ECMD: Low-Revenue Equilibrium Search

Core algorithm, main experiments, and strategy/revenue plots for
**Searching for Low-Revenue Equilibria in Auctions: Equilibrium-Compatible Marginal Descent**.

## Install

Use Python 3.11. Run all commands from this repository's root directory:

```bash
python -m pip install -r requirements.txt
```

## Run a complete auction experiment

This runs the two-bidder first-price experiment with the full configured search
budget at all five tolerances, then plots its strategies and revenue downside:

```bash
python code/run_experiments.py table1 --case first_price:2 --output results/fpa2
python code/plot_strategies.py --input results/fpa2/first_price_n2/policies.npz --output results/fpa2/figures --heatmaps
python code/plot_revenue_curves.py --input results/fpa2/curves.csv --output results/fpa2/figures
```

The strategy plots show conditional mean reports, report marginals and full-policy
heatmaps. Figures are written as PDF and PNG. `summary.json` in the case directory
records revenue, independently checked deviation gaps and the stopping reason.

Select other cases with `--case first_price:3`, `--case myerson:4` or
`--case regretnet_seed00:3`. First-price and Myerson cases support 2–6 bidders;
the frozen RegretNet case has 3 bidders. Repeat `--case` to select several cases.
Second-price analytic controls are included in `curves.csv` and labelled `analytic`.

## Run all Table 1 experiments

This searches all 11 configured cases: first-price and Myerson auctions with 2–6
bidders, plus the frozen three-bidder RegretNet mechanism. Each case uses 21 grid
points and tolerances 0.001, 0.005, 0.01, 0.025 and 0.05. The output also includes
25 analytic second-price controls.

```bash
python code/run_experiments.py table1 --workers 4 --output results/table1
python code/plot_revenue_curves.py --input results/table1/curves.csv --output results/table1/figures
python code/plot_strategies.py --input results/table1/first_price_n3/policies.npz --output results/table1/figures/first_price_n3 --heatmaps
```

`--workers` sets the number of simultaneous Table 1 search cases. Use 1 for
sequential execution. A full campaign can take substantial computation time.

## Compare the three ECMD search methods

This runs global joint proposals, dual-guided search and trust-region search on
four three-bidder mechanisms. The full configuration uses 5 search seeds, 14
tolerances from 0.001 to 0.25, and 64 proposal attempts per tolerance.

```bash
python code/run_experiments.py fixed --output results/methods
python code/plot_revenue_curves.py --input results/methods/curves.csv --output results/methods/figures
python code/plot_strategies.py --input results/methods/second_price/global_joint/seed_0/policies.npz --output results/methods/figures/second_price_global --heatmaps
```

`per_seed.csv` records each method/seed/tolerance result and whether a feasible
witness was found. `curves.csv` reports the median and quartiles across valid
seeds, together with valid and planned repeat counts. Missing witnesses remain
missing. Per-run policy files contain the strategies that passed the gap gates.

## Configure a run


| Configuration                | Main settings                                                                                                                 |
| ------------------------------ | ------------------------------------------------------------------------------------------------------------------------------- |
| `configs/table1.json`        | Search cases, tolerances, restoration seeds and time budget, proposal counts, batch limits, local steps and refinement sweeps |
| `configs/fixed_methods.json` | Mechanisms, tolerances, generated initialization bank, search seeds, attempts per tolerance and method parameters             |

Edit the relevant JSON file before starting a run. The effective configuration
is saved as `config.json` in the output directory. Use a new `--output results/name`
for each run; the runner refuses to overwrite an existing directory. All experiment
outputs and plots belong under `results/`, which Git ignores.

## Code


| Files in `code/`                                             | Purpose                                                                            |
| -------------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| `ecmd.py`, `coupling.py`                                     | ECMD search, fixed-marginal coupling LP, strategy recovery                         |
| `marginal_proposals.py`, `local_search.py`                   | Global, dual-guided and trust-region marginal proposals                            |
| `table1_search.py`, `policy_refinement.py`, `zero_origin.py` | Main multi-tolerance search, feasible policy refinement, zero-income restoration   |
| `auction_models.py`, `finite_game.py`                        | Classical/frozen mechanisms and independent full-report-domain deviation checks    |
| `run_experiments.py`                                         | Main Table 1 search and fixed-method comparison                                    |
| `plot_strategies.py`                                         | Conditional mean-report curves, report marginals and optional full-policy heatmaps |
| `plot_revenue_curves.py`                                     | Table 1 downside curves or fixed-method medians and quartiles                      |
| `artifacts.py`, `experiment_utils.py`                        | Shared input/output and initialization helpers                                     |

The search kernels retain the research implementation. All starting policies and
classical auction inputs are generated by code. No test suite, historical policy
bank, saved experiment results or internal audit tools are distributed.
Independent deviation checks remain part of candidate acceptance in the algorithm.

## Data

The only bundled data file is `data/games/regretnet_seed00.npz`. It contains the
frozen learned mechanism's type grids, priors, report grid, allocations and
payments. It contains no saved strategies or search results. This repository
evaluates that fixed mechanism; it does not retrain RegretNet.

Classical games are constructed from their auction rules. First-price reference
policies are regenerated by symmetric averaged best response and independently
checked on the full report grid. Other references are generated truthful policies
(grid-quantized truthful evaluation for the frozen learned mechanism).

Table 1 starts are generated from zero marginals, shaded reports, mixtures with
the generated reference, seeded Dirichlet marginals and zero-income incentive
restoration. The fixed-method comparison also constructs its initialization bank
in code. No previous experiment output is read by either experiment.

Some published cases used historical warm starts. This release removes them and
regenerates the three-bidder first-price reference, so its fresh results can differ
from the manuscript. Matching a search budget alone does not guarantee identical
search witnesses. Seeds, inputs, failures and independent checks are recorded in
each new run.

Auction expectations are finite sums, not Monte Carlo estimates. Search uses fixed
pseudorandom seeds, so repeating a case in the same numerical environment can
produce identical policies and revenues. Different seeds, solvers or time-limited
search paths need not produce identical results.

To plot newly searched strategies, pass their `policies.npz` to
`plot_strategies.py --input`. Both experiment types produce compatible policy
files. To plot a new experiment, pass its `curves.csv` to
`plot_revenue_curves.py --input`. A reference policy in a strategy plot is labelled
`Reference`, including when it is a first-price equilibrium rather than truthful.

Conditional mean reports summarize mixed policies; the optional heatmaps display
the full conditional probabilities. Curve bands describe variation across search
seeds, not confidence intervals over mechanism samples. Missing witnesses remain
missing. The second-price 100% downside line is an analytic control.

Continuous truthful evaluation, grid-quantized truthful evaluation and finite
equilibrium evaluation are distinct. The first-price reference is an independently
verified finite symmetric approximate equilibrium. Feasible search witnesses and
search stagnation do not establish a global minimum or a continuous equilibrium.


## License

Project-authored contents are released under the [MIT License](LICENSE).
External dependencies retain their own licenses. Please cite the associated
manuscript and identify the code version used for research.
