# Seller Model Foundation

## Plan

- [x] Create project skeleton and record scope.
- [x] Implement seller archetypes with distinct utility forms.
- [x] Implement synthetic market generator for house/listing primitives.
- [x] Implement first-price sealed-bid auction with stochastic seller selection.
- [x] Add focused tests for seller utilities, market calibration, and auction stochasticity.
- [x] Run tests and a hand-crafted offer demo.

## Modeling Constraints For This Slice

- Seller selection must be stochastic via softmax, not deterministic.
- Highest-utility offer should win about 60-70% of the time in a five-offer auction at the calibrated default temperature.
- Seller archetypes must use qualitatively different utility functions.
- Distressed sellers must enforce a hard floor with impossible utility below it.
- Emotional sellers must retain unmodelable idiosyncratic preference noise.
- No buyer-agent strategy or signal shortcut is implemented in this slice.

## Review

- Added `sim/sellers.py`, `sim/market.py`, and `sim/auction.py`.
- Added focused unit tests in `tests/`.
- Added `.gitignore` for local virtualenv, pytest cache, bytecode, and package metadata.
- Installed dependencies into a local `.venv` after sandboxed network access failed.
- Verification: `.venv/bin/python -m pytest -q` passes with 11 tests.
- Calibration smoke check for 5,000 houses at seed 2026: median value/list 1.0295, multiple-offer rate 0.4562, mean competitors given multiple 4.1534.
- Hand-crafted auction demo confirms archetype-specific offer rankings, softmax stochasticity, and distressed hard-floor rejection.

# Seller Effect Visualization

## Plan

- [x] Record visualization scope.
- [x] Add reusable analysis functions for hand-crafted seller-choice scenarios.
- [x] Add plots for archetype choice probabilities and parameter sweeps.
- [x] Add a CLI script that writes charts and CSVs.
- [x] Add tests for generated probability tables.
- [x] Run tests and generate outputs.

## Visualization Questions

- How do the same offers rank differently across seller archetypes?
- Which knobs create meaningful behavioral changes: risk penalty, urgency, certainty beta, emotional weight, and price floor?
- Where do cliffs appear, especially the distressed seller hard floor?

## Review

- Added `sim/analysis.py` with seller-choice tables, parameter sweeps, and plotting helpers.
- Added `run_seller_visualization.py` to generate CSV and PNG artifacts.
- Added `tests/test_analysis.py` to verify probability tables and generated files.
- Generated outputs in `outputs/seller_effects/`.
- Verification: `.venv/bin/python -m pytest -q` passes with 15 tests.
- Notable effects: risk penalty flips price-max preference from risky high offer to safer lower offer; urgency flips speed seller from high price to fast close; certainty beta flips certainty seller toward safer close probability; emotional weight flips emotional seller toward personal offer; distressed floor creates hard rejection cliffs.

# Signal And Buyer Primitives

## Plan

- [x] Review current foundation and record scope.
- [x] Implement listing-agent signal model with configurable archetype confusion, noisy competitor estimates, and upward-biased floor estimates.
- [x] Implement Bayesian posterior update from noisy archetype signals.
- [x] Add house feature generation and buyer latent valuation primitives.
- [x] Add buyer population generation with noisy valuation estimates that improve as buyers see more houses.
- [x] Add focused tests for signals, buyers, and any market feature extension.
- [x] Generate a small signal-quality diagnostic artifact.

## Modeling Constraints For This Slice

- Signals must not expose ground-truth seller archetype, true competitor count, or true price floor on the returned observation.
- Archetype signal diagonal must equal `0.20 + 0.70 * skill`.
- Off-diagonal archetype confusion must be configurable and plausible, not uniform by default.
- Floor estimates should be noisy and upward-biased.
- Competitor estimates should be integer, noisy, and slightly upward-biased.
- Buyer latent valuation must be shared and strategy-independent; only noisy estimates should vary with information state.

## Review

- Added `sim/signals.py` with noisy archetype signals, configurable off-diagonal confusion, competitor estimates, floor estimates, and Bayesian posterior updates.
- Added `sim/buyers.py` with buyer preferences, shared latent valuations, reproducible buyer population generation, and noisy valuation estimates that improve as houses are seen.
- Extended `sim/market.py` with generated `HouseFeatures` for buyer valuations.
- Added `run_signal_diagnostics.py` plus outputs in `outputs/signal_diagnostics/`.
- Added `tests/test_signals.py` and `tests/test_buyers.py`.
- Verification: `.venv/bin/python -m pytest -q` passes with 27 tests.
- Signal diagnostic: skill `0.55` has diagonal `0.585`; skill `0.85` has diagonal `0.795`, matching `0.20 + 0.70 * skill`.

# Search And Strategy Layer

## Plan

- [x] Review current primitives and record strategy-layer scope.
- [x] Implement search and winnability helpers.
- [x] Implement four buyer-agent strategy classes: naive, experienced, bid-optimized, full-system.
- [x] Add a paired strategy diagnostic script for inspecting first-order behavior.
- [x] Add focused tests for search, offer construction, budget constraints, and anti-cheating boundaries.
- [x] Run verification and record results.

## Modeling Constraints For This Slice

- Strategies operate on the same `Buyer`, `House`, noisy `ListingAgentSignal`, and noisy buyer valuation estimate.
- Strategies may not call `seller.utility()` or auction evaluation during offer construction.
- Strategies may not use true seller archetype, true competitor count, or true price floor directly.
- FULL_SYSTEM may use posterior integration over noisy archetype signals; BID_OPTIMIZED may optimize bids but uses experienced search.
- Winnability search should use observable/noisy inputs and a calibrated probability proxy, not actual auction outcomes.

## Review

- Added `sim/search.py` with public `ListingView`, naive/experienced/winnability filters, and competitor-bid win-probability proxies.
- Added `sim/strategies.py` with NAIVE, EXPERIENCED, BID_OPTIMIZED, and FULL_SYSTEM strategy classes.
- FULL_SYSTEM integrates over Bayesian archetype posteriors and optimizes expected surplus across price/terms grids without seeing seller truth.
- Added `run_strategy_diagnostics.py` and generated outputs in `outputs/strategy_diagnostics/`.
- Added `tests/test_search.py` and `tests/test_strategies.py`.
- Verification: `.venv/bin/python -m pytest -q` passes with 38 tests.
- Diagnostic caveat: current strategy summary is a decision-model diagnostic on shared listings, not final auction-measured buyer surplus.

# Paired Simulation Run Layer

## Plan

- [x] Review current strategy and auction interfaces.
- [x] Implement competitor offer generation for realistic auctions.
- [x] Implement paired 90-day buyer simulations where strategies share market, buyer population, and valuation estimates.
- [x] Track per-buyer metrics: surplus, win flag, time to first win, offers made, win rate, overpayment, and emotional capital remaining.
- [x] Add result aggregation helpers and a small CLI diagnostic.
- [x] Add tests for reproducibility, paired fairness, metric ranges, and auction integration.
- [x] Run verification and record results.

## Modeling Constraints For This Slice

- Underlying market and buyer population must be shared across strategies.
- Buyer private valuations and noisy value estimates must be shared across strategies for paired comparison.
- Signals and auction luck may differ by strategy because skill and offer choices differ, but all streams must be seed-controlled.
- Competitor offers should be generated from the underlying market, not from strategy internals.
- Strategy metrics should be auction-measured outcomes, not just internal expected surplus.

## Review

- Added `sim/run.py` with `SimulationConfig`, competitor offer generation, paired strategy execution, per-buyer metric rows, auction event rows, and summary aggregation.
- Added `run_simulation_diagnostics.py` to write buyer metrics, auction events, strategy summary CSV, and a summary chart.
- Added `tests/test_run.py` covering competitor offers, reproducibility, paired buyer sets, shared valuation estimates, metric ranges, and summary aggregation.
- Verification: `.venv/bin/python -m pytest -q` passes with 46 tests.
- Diagnostic run: `50` buyers, `180` houses, seed `2026`; all strategies reached `100%` win rate very early, so this validates mechanics but also flags that the next calibration/experiment layer should make the search environment harder before interpreting headline effects.

# Experiment Analysis Layer

## Plan

- [x] Review run and analysis code.
- [x] Add calibrated harder-market experiment defaults.
- [x] Add bootstrap CIs and paired strategy comparison helpers.
- [x] Add FULL_SYSTEM ablation strategy variants.
- [x] Add sensitivity sweep support.
- [x] Create `run_experiment.py` with headline, ablation, sensitivity, distribution plots, and `results.md`.
- [x] Add tests for stats helpers and experiment artifacts.
- [x] Run verification and a modest experiment.

## Modeling Constraints For This Slice

- Headline comparisons must use paired buyer rows.
- Bootstrap CIs should be computed over buyers, not over offer events.
- Ablations must preserve the same underlying market and buyer population where possible.
- Sensitivity sweeps are exploratory and must be labeled as such unless run at full sample size.
- Results text must explicitly state falsification/partial-support caveats.

## Review

- Added experiment statistics helpers to `sim/analysis.py`: calibrated config, bootstrap CIs, paired differences, and sensitivity config helpers.
- Added FULL_SYSTEM ablation strategies in `sim/strategies.py`.
- Added `run_experiment.py` with headline, ablation, sensitivity, distribution plots, CSV outputs, and generated `outputs/experiment/results.md`.
- Added root `README.md` and `results.md`.
- Added `tests/test_experiment_analysis.py`.
- Verification: `.venv/bin/python -m pytest -q` passes with 53 tests.
- Modest experiment result (`80` buyers, `220` houses, seed `2026`): FULL_SYSTEM mean surplus `-5,376`; best baseline `bid_optimized` mean surplus `8,285`; paired improvement `-164.9%`. The current hypothesis is not supported under this calibration.
